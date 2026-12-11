use std::time::Duration;

use reqwest::Client;
use scraper::{Html, Selector};
use serde::Deserialize;

use crate::config::ScraperConfig;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct WebSearchTool {
    client: Client,
    max_chars: usize,
}

#[derive(Deserialize)]
struct SearchParams {
    query: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    5
}

impl WebSearchTool {
    pub fn new(config: &ScraperConfig, max_chars: usize) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .user_agent(config.user_agent.clone())
            .build()
            .unwrap_or_else(|_| Client::new());

        Self { client, max_chars }
    }
}

impl AiTool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn schema(&self) -> String {
        "web_search(query: string, limit?: number) — search the web via DuckDuckGo and return top titles, URLs, and snippets".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let (query, limit) = match serde_json::from_str::<SearchParams>(params) {
                Ok(p) => (p.query, p.limit.clamp(1, 10)),
                Err(_) => (params.trim().to_string(), 5),
            };
            if query.trim().is_empty() {
                return Err("Search query cannot be empty".into());
            }

            let url = format!(
                "https://html.duckduckgo.com/html/?q={}",
                encode_component(query.trim())
            );
            let html = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("Search request failed: {e}"))?
                .text()
                .await
                .map_err(|e| format!("Failed reading search response: {e}"))?;

            let doc = Html::parse_document(&html);
            let result_sel = Selector::parse(".result").unwrap();
            let title_sel = Selector::parse(".result__a").unwrap();
            let snippet_sel = Selector::parse(".result__snippet").unwrap();

            let mut out = Vec::new();
            for (idx, item) in doc.select(&result_sel).take(limit).enumerate() {
                let title = item
                    .select(&title_sel)
                    .next()
                    .map(|e| e.text().collect::<String>().trim().to_string())
                    .unwrap_or_default();
                let href = item
                    .select(&title_sel)
                    .next()
                    .and_then(|e| e.value().attr("href"))
                    .unwrap_or("");
                let snippet = item
                    .select(&snippet_sel)
                    .next()
                    .map(|e| e.text().collect::<String>().trim().to_string())
                    .unwrap_or_default();

                if !title.is_empty() {
                    out.push(format!("{}. {title}\n   URL: {href}\n   {snippet}", idx + 1));
                }
            }

            let joined = if out.is_empty() {
                "No search results found.".to_string()
            } else {
                out.join("\n\n")
            };
            Ok(joined.chars().take(self.max_chars).collect())
        })
    }
}

fn encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push('+'),
            b => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
