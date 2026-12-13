use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use crate::tools::shared::{html_to_clean_text, run_blocking_cmd, shared_http_client};

static CDP_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn find_browser_binary() -> Option<String> {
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

pub(super) async fn ensure_cdp_ws(port: u16) -> Result<String, String> {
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

pub(super) async fn cdp_call(ws_url: &str, method: &str, params: Value) -> Result<Value, String> {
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

pub(super) async fn eval_js(ws_url: &str, expression: &str) -> Result<String, String> {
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

pub(super) async fn dump_dom_raw(url: &str) -> Result<String, String> {
    let bin = find_browser_binary()
        .ok_or("No Chrome/Chromium binary found for headless DOM dump")?;
    let mut cmd = Command::new(&bin);
    cmd.args([
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--user-data-dir=/tmp/rust-ai-chrome-dom",
        "--dump-dom",
        url,
    ]);
    let out = run_blocking_cmd(cmd).await?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Browser dump-dom failed: {}", err.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub(super) async fn dump_dom_clean(url: &str) -> Result<String, String> {
    let raw_html = dump_dom_raw(url).await?;
    Ok(html_to_clean_text(&raw_html))
}
