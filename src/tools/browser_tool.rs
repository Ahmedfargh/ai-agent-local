use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use crate::tools::interface::{
    clamp_output, run_blocking_cmd, shared_http_client, AiTool, ToolFuture,
};

pub struct BrowserTool {
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct BrowserParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    selector: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    script: String,
    #[serde(default = "default_port")]
    port: u16,
}

fn default_action() -> String {
    "dom".to_string()
}

fn default_port() -> u16 {
    9222
}

static CDP_ID: AtomicU64 = AtomicU64::new(1);

impl BrowserTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

fn find_browser_binary() -> Option<String> {
    let candidates = [
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
        "/usr/bin/brave",
    ];
    for c in candidates {
        if PathBuf::from(c).exists() {
            return Some(c.to_string());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let local_chrome = format!("{home}/.local/bin/google-chrome");
        if PathBuf::from(&local_chrome).exists() {
            return Some(local_chrome);
        }
    }
    for name in ["chromium", "google-chrome", "chromium-browser", "brave"] {
        if Command::new("which")
            .arg(name)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(name.to_string());
        }
    }
    None
}

async fn get_cdp_ws_url(client: &reqwest::Client, port: u16) -> Result<String, String> {
    let list_url = format!("http://127.0.0.1:{port}/json/list");
    let targets: Vec<Value> = client
        .get(&list_url)
        .send()
        .await
        .map_err(|e| format!("CDP unreachable on port {port}: {e}"))?
        .json()
        .await
        .map_err(|e| format!("Invalid CDP /json/list JSON: {e}"))?;

    if let Some(ws) = targets.iter().find_map(|t| {
        if t.get("type").and_then(Value::as_str) == Some("page") {
            t.get("webSocketDebuggerUrl")
                .and_then(Value::as_str)
                .map(str::to_string)
        } else {
            None
        }
    }) {
        return Ok(ws);
    }

    let created: Value = client
        .put(format!("http://127.0.0.1:{port}/json/new?about:blank"))
        .send()
        .await
        .map_err(|e| format!("Failed creating CDP tab: {e}"))?
        .json()
        .await
        .map_err(|e| format!("Invalid /json/new JSON: {e}"))?;

    created
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| "CDP tab returned no webSocketDebuggerUrl".into())
}

async fn ensure_cdp_ws(port: u16) -> Result<String, String> {
    let client = shared_http_client();

    if let Ok(ws) = get_cdp_ws_url(client, port).await {
        return Ok(ws);
    }

    let bin = find_browser_binary()
        .ok_or("No Chrome/Chromium binary found (install chromium or google-chrome)")?;
    let user_data = format!("/tmp/rust-ai-cdp-{port}");

    Command::new(&bin)
        .args([
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--remote-allow-origins=*",
            &format!("--remote-debugging-port={port}"),
            &format!("--user-data-dir={user_data}"),
            "about:blank",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to launch headless browser '{bin}': {e}"))?;

    for _ in 0..20 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Ok(ws) = get_cdp_ws_url(client, port).await {
            return Ok(ws);
        }
    }

    Err(format!(
        "Launched '{bin}' but CDP port {port} did not become ready within 5s"
    ))
}

async fn cdp_call(ws_url: &str, method: &str, params: Value) -> Result<Value, String> {
    let (mut ws, _) = connect_async(ws_url)
        .await
        .map_err(|e| format!("WebSocket connect error: {e}"))?;

    let id = CDP_ID.fetch_add(1, Ordering::Relaxed);
    let msg = json!({ "id": id, "method": method, "params": params });
    ws.send(Message::Text(msg.to_string().into()))
        .await
        .map_err(|e| format!("CDP send error: {e}"))?;

    while let Some(frame) = ws.next().await {
        let frame = frame.map_err(|e| format!("CDP read error: {e}"))?;
        if let Message::Text(txt) = frame {
            let v: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("Invalid CDP response JSON: {e}"))?;
            if v.get("id").and_then(Value::as_u64) == Some(id) {
                if let Some(err) = v.get("error") {
                    return Err(format!("CDP error: {err}"));
                }
                return Ok(v.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }

    Err("CDP connection closed before response".into())
}

async fn eval_js(ws_url: &str, expression: &str) -> Result<String, String> {
    let res = cdp_call(
        ws_url,
        "Runtime.evaluate",
        json!({
            "expression": expression,
            "returnByValue": true,
            "awaitPromise": true
        }),
    )
    .await?;

    if let Some(exc) = res.get("exceptionDetails") {
        return Err(format!("JS exception: {exc}"));
    }
    let val = res.pointer("/result/value").cloned().unwrap_or(Value::Null);
    match val {
        Value::String(s) => Ok(s),
        Value::Null => Ok("(null)".into()),
        other => Ok(other.to_string()),
    }
}

impl AiTool for BrowserTool {
    fn name(&self) -> &str {
        "browser_tool"
    }

    fn schema(&self) -> String {
        "browser_tool(action?: \"dom\"|\"goto\"|\"snapshot\"|\"click\"|\"type\"|\"eval\", url?: string, selector?: string, text?: string, script?: string, port?: number) — headless Chrome DOM & CDP control".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<BrowserParams>(params).unwrap_or_else(|_| {
                BrowserParams {
                    action: "dom".into(),
                    url: params.trim().into(),
                    port: default_port(),
                    ..Default::default()
                }
            });

            let result = match p.action.as_str() {
                "dom" => {
                    let url = p.url.trim();
                    if url.is_empty() {
                        return Err("Missing 'url' for browser_tool action=dom".into());
                    }
                    let bin = find_browser_binary()
                        .ok_or("No Chrome/Chromium binary found for headless DOM dump")?;
                    let mut cmd = Command::new(&bin);
                    cmd.args(["--headless=new", "--disable-gpu", "--dump-dom", url]);
                    let out = run_blocking_cmd(cmd).await?;
                    if !out.status.success() {
                        let err = String::from_utf8_lossy(&out.stderr);
                        return Err(format!("Browser dump-dom failed: {}", err.trim()));
                    }
                    let rendered = html2text::from_read(&out.stdout[..], 100)
                        .map_err(|e| format!("Failed parsing rendered HTML: {e}"))?;
                    rendered.trim().to_string()
                }
                "goto" => {
                    let url = p.url.trim();
                    if url.is_empty() {
                        return Err("Missing 'url' for goto".into());
                    }
                    let ws = ensure_cdp_ws(p.port).await?;
                    cdp_call(&ws, "Page.enable", json!({})).await?;
                    let nav = cdp_call(&ws, "Page.navigate", json!({ "url": url })).await?;
                    tokio::time::sleep(Duration::from_millis(1200)).await;
                    let summary = eval_js(
                        &ws,
                        "JSON.stringify({url: location.href, title: document.title, text: document.body ? document.body.innerText.slice(0, 2000) : ''})",
                    )
                    .await?;
                    format!("nav: {nav}\n{summary}")
                }
                "snapshot" => {
                    let ws = ensure_cdp_ws(p.port).await?;
                    let js = r#"(() => {
                        const links = Array.from(document.querySelectorAll('a,button,input,select,textarea'))
                          .slice(0, 30)
                          .map((el, i) => `${i}: <${el.tagName.toLowerCase()}> id="${el.id}" name="${el.name||''}" text="${(el.innerText||el.value||el.placeholder||'').trim().slice(0,50)}"`);
                        return `URL: ${location.href}\nTITLE: ${document.title}\n\nINTERACTIVE:\n${links.join('\n')}\n\nTEXT:\n${(document.body?.innerText||'').slice(0, 2500)}`;
                    })()"#;
                    eval_js(&ws, js).await?
                }
                "click" => {
                    let sel = p.selector.trim();
                    if sel.is_empty() {
                        return Err("Missing 'selector' for click".into());
                    }
                    let ws = ensure_cdp_ws(p.port).await?;
                    let sel_json = serde_json::to_string(sel).unwrap();
                    let js = format!(
                        r#"(() => {{
                            const el = document.querySelector({sel_json});
                            if (!el) return 'NOT_FOUND: ' + {sel_json};
                            el.click();
                            return 'CLICKED: ' + el.tagName + ' ' + (el.innerText || '').trim().slice(0, 80);
                        }})()"#
                    );
                    eval_js(&ws, &js).await?
                }
                "type" => {
                    let sel = p.selector.trim();
                    if sel.is_empty() {
                        return Err("Missing 'selector' for type".into());
                    }
                    let ws = ensure_cdp_ws(p.port).await?;
                    let sel_json = serde_json::to_string(sel).unwrap();
                    let txt_json = serde_json::to_string(&p.text).unwrap();
                    let js = format!(
                        r#"(() => {{
                            const el = document.querySelector({sel_json});
                            if (!el) return 'NOT_FOUND: ' + {sel_json};
                            el.focus();
                            el.value = {txt_json};
                            el.dispatchEvent(new Event('input', {{bubbles: true}}));
                            el.dispatchEvent(new Event('change', {{bubbles: true}}));
                            return 'TYPED into ' + el.tagName;
                        }})()"#
                    );
                    eval_js(&ws, &js).await?
                }
                "eval" => {
                    if p.script.trim().is_empty() {
                        return Err("Missing 'script' for eval".into());
                    }
                    let ws = ensure_cdp_ws(p.port).await?;
                    eval_js(&ws, &p.script).await?
                }
                other => {
                    return Err(format!(
                        "Unknown browser_tool action '{other}'. Use: dom, goto, snapshot, click, type, eval"
                    ))
                }
            };

            Ok(clamp_output(&result, self.max_chars))
        })
    }
}
