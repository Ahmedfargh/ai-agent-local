use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;

use crate::config::ScraperConfig;
use crate::tools::interface::{AiTool, DomRenderer, ToolFuture};
use crate::tools::shared::{clamp_output, html_to_clean_text};

pub struct ScraperTool {
    client: Client,
    max_response_bytes: usize,
    max_chars: usize,
    renderer: Option<Arc<dyn DomRenderer>>,
}

#[derive(Deserialize)]
struct ScraperParams {
    url: String,
}

impl ScraperTool {
    pub fn new(
        config: ScraperConfig,
        max_chars: usize,
        renderer: Option<Arc<dyn DomRenderer>>,
    ) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .user_agent(config.user_agent)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            max_response_bytes: config.max_response_bytes,
            max_chars,
            renderer,
        }
    }

    async fn render_fallback(&self, url: &str) -> Option<String> {
        let renderer = self.renderer.as_ref()?;
        renderer.render_dom(url).await.ok()
    }
}

impl AiTool for ScraperTool {
    fn name(&self) -> &str {
        "scraper"
    }

    fn schema(&self) -> String {
        "scraper(url: string) — fetch an http/https web page and return clean readable text"
            .to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let url = serde_json::from_str::<ScraperParams>(params)
                .map(|p| p.url)
                .unwrap_or_else(|_| params.trim().to_string());

            let url = url.trim();
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err("URL must start with http:// or https://".into());
            }

            let resp = self.client.get(url).send().await;
            match resp {
                Ok(resp) => {
                    let status = resp.status();
                    if matches!(status.as_u16(), 403 | 429 | 503) {
                        if let Some(rendered) = self.render_fallback(url).await {
                            if rendered.chars().count() >= 150 {
                                let out = format!(
                                    "URL: {url} (rendered via DomRenderer after HTTP {status})\n\n{}",
                                    rendered.trim()
                                );
                                return Ok(clamp_output(&out, self.max_chars));
                            }
                        }
                    }

                    let is_html = resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(|ct| ct.contains("html"))
                        .unwrap_or(true);

                    let bytes = resp
                        .bytes()
                        .await
                        .map_err(|e| format!("Failed reading body: {e}"))?;
                    let capped = &bytes[..bytes.len().min(self.max_response_bytes)];

                    let (source_note, text) = if is_html {
                        let raw_html = String::from_utf8_lossy(capped);
                        let cleaned = html_to_clean_text(&raw_html);
                        if looks_js_rendered(&raw_html, &cleaned) {
                            if let Some(rendered) = self.render_fallback(url).await {
                                if rendered.chars().count() > cleaned.chars().count() {
                                    (format!("status {status}, JS-rendered"), rendered)
                                } else {
                                    (
                                        format!("status {status}"),
                                        format!(
                                            "{cleaned}\n\n[NOTE: Page appears JavaScript-rendered with little extracted content.]"
                                        ),
                                    )
                                }
                            } else {
                                (
                                    format!("status {status}"),
                                    format!(
                                        "{cleaned}\n\n[NOTE: Page appears JavaScript-rendered; try another URL from web_search.]"
                                    ),
                                )
                            }
                        } else {
                            (format!("status {status}"), cleaned)
                        }
                    } else {
                        (
                            format!("status {status}"),
                            String::from_utf8_lossy(capped).into_owned(),
                        )
                    };

                    let out = format!("URL: {url} ({source_note})\n\n{}", text.trim());
                    Ok(clamp_output(&out, self.max_chars))
                }
                Err(e) => {
                    if let Some(rendered) = self.render_fallback(url).await {
                        if rendered.chars().count() >= 150 {
                            let out = format!(
                                "URL: {url} (rendered via DomRenderer)\n\n{}",
                                rendered.trim()
                            );
                            return Ok(clamp_output(&out, self.max_chars));
                        }
                    }
                    Err(format!("HTTP request failed: {e}"))
                }
            }
        })
    }
}

fn looks_js_rendered(raw_html: &str, cleaned_text: &str) -> bool {
    let lower = raw_html.to_ascii_lowercase();
    let has_spinner_or_shell = lower.contains("loading-items")
        || lower.contains("id=\"channel-container\"></div>")
        || lower.contains("id=\"root\"></div>")
        || lower.contains("id=\"app\"></div>")
        || lower.contains("please enable javascript");
    has_spinner_or_shell || cleaned_text.chars().count() < 300
}
