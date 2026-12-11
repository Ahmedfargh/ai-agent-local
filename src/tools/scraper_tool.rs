use std::time::Duration;

use reqwest::Client;
use scraper::{Html, Selector};
use serde::Deserialize;

use crate::config::ScraperConfig;
use crate::tools::interface::{clamp_output, AiTool, ToolFuture};

pub struct ScraperTool {
    client: Client,
    max_response_bytes: usize,
    max_chars: usize,
}

#[derive(Deserialize)]
struct ScraperParams {
    url: String,
}

impl ScraperTool {
    pub fn new(config: ScraperConfig, max_chars: usize) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .user_agent(config.user_agent)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            max_response_bytes: config.max_response_bytes,
            max_chars,
        }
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

            let resp = self
                .client
                .get(url)
                .send()
                .await
                .map_err(|e| format!("HTTP request failed: {e}"))?;

            let status = resp.status();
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

            let text = if is_html {
                let raw_html = String::from_utf8_lossy(capped);
                let focused_html = extract_main_html(&raw_html);
                html2text::from_read(focused_html.as_bytes(), 100)
                    .unwrap_or_else(|_| raw_html.into_owned())
            } else {
                String::from_utf8_lossy(capped).into_owned()
            };

            let out = format!("URL: {url} (status {status})\n\n{}", text.trim());
            Ok(clamp_output(&out, self.max_chars))
        })
    }
}

fn extract_main_html(html: &str) -> String {
    let doc = Html::parse_document(html);
    for css in ["main", "article", "[role='main']"] {
        if let Ok(sel) = Selector::parse(css) {
            if let Some(el) = doc.select(&sel).next() {
                let inner = el.inner_html();
                if inner.trim().len() > 120 {
                    return inner;
                }
            }
        }
    }
    html.to_string()
}
