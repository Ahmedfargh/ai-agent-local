mod cdp;

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use crate::tools::interface::{AiTool, DomRenderer, ToolFuture};
use crate::tools::shared::clamp_output;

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

impl BrowserTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

impl DomRenderer for BrowserTool {
    fn render_dom<'a>(&'a self, url: &'a str) -> ToolFuture<'a> {
        Box::pin(async move { cdp::dump_dom_clean(url).await })
    }

    fn render_raw_html<'a>(&'a self, url: &'a str) -> ToolFuture<'a> {
        Box::pin(async move { cdp::dump_dom_raw(url).await })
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
                    cdp::dump_dom_clean(url).await?
                }
                "goto" => {
                    let url = p.url.trim();
                    if url.is_empty() {
                        return Err("Missing 'url' for goto".into());
                    }
                    let ws = cdp::ensure_cdp_ws(p.port).await?;
                    cdp::cdp_call(&ws, "Page.enable", json!({})).await?;
                    let nav = cdp::cdp_call(&ws, "Page.navigate", json!({ "url": url })).await?;
                    tokio::time::sleep(Duration::from_millis(1200)).await;
                    let summary = cdp::eval_js(
                        &ws,
                        "JSON.stringify({url: location.href, title: document.title, text: document.body ? document.body.innerText.slice(0, 2000) : ''})",
                    )
                    .await?;
                    format!("nav: {nav}\n{summary}")
                }
                "snapshot" => {
                    let ws = cdp::ensure_cdp_ws(p.port).await?;
                    let js = r#"(() => {
                        const links = Array.from(document.querySelectorAll('a,button,input,select,textarea'))
                          .slice(0, 30)
                          .map((el, i) => `${i}: <${el.tagName.toLowerCase()}> id="${el.id}" name="${el.name||''}" text="${(el.innerText||el.value||el.placeholder||'').trim().slice(0,50)}"`);
                        return `URL: ${location.href}\nTITLE: ${document.title}\n\nINTERACTIVE:\n${links.join('\n')}\n\nTEXT:\n${(document.body?.innerText||'').slice(0, 2500)}`;
                    })()"#;
                    cdp::eval_js(&ws, js).await?
                }
                "click" => {
                    let sel = p.selector.trim();
                    if sel.is_empty() {
                        return Err("Missing 'selector' for click".into());
                    }
                    let ws = cdp::ensure_cdp_ws(p.port).await?;
                    let sel_json = serde_json::to_string(sel).unwrap();
                    let js = format!(
                        r#"(() => {{
                            const el = document.querySelector({sel_json});
                            if (!el) return 'NOT_FOUND: ' + {sel_json};
                            el.click();
                            return 'CLICKED: ' + el.tagName + ' ' + (el.innerText || '').trim().slice(0, 80);
                        }})()"#
                    );
                    cdp::eval_js(&ws, &js).await?
                }
                "type" => {
                    let sel = p.selector.trim();
                    if sel.is_empty() {
                        return Err("Missing 'selector' for type".into());
                    }
                    let ws = cdp::ensure_cdp_ws(p.port).await?;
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
                    cdp::eval_js(&ws, &js).await?
                }
                "eval" => {
                    if p.script.trim().is_empty() {
                        return Err("Missing 'script' for eval".into());
                    }
                    let ws = cdp::ensure_cdp_ws(p.port).await?;
                    cdp::eval_js(&ws, &p.script).await?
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
