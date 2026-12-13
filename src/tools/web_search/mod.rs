mod parsers;

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;

use crate::config::ScraperConfig;
use crate::tools::interface::{AiTool, DomRenderer, ToolFuture};
use crate::tools::shared::clamp_output;
use parsers::{
    encode_component, merge_and_dedup, parse_bing_html, parse_google_cse_json, parse_rss_items,
    SearchHit,
};

pub struct WebSearchTool {
    client: Client,
    max_chars: usize,
    renderer: Option<Arc<dyn DomRenderer>>,
}

#[derive(Deserialize)]
struct SearchParams {
    query: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    6
}

impl WebSearchTool {
    pub fn new(
        config: &ScraperConfig,
        max_chars: usize,
        renderer: Option<Arc<dyn DomRenderer>>,
    ) -> Self {
        // Bind IPv4 so Google RSS does not fail on hosts with unreachable IPv6 routes.
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .user_agent(config.user_agent.clone())
            .local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            max_chars,
            renderer,
        }
    }
}

impl AiTool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn schema(&self) -> String {
        "web_search(query: string, limit?: number) — search Google and Bing concurrently; returns deduplicated titles, URLs, and snippets".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let (query, limit) = match serde_json::from_str::<SearchParams>(params) {
                Ok(p) => (p.query, p.limit.clamp(1, 15)),
                Err(_) => (params.trim().to_string(), 6),
            };
            let query = query.trim();
            if query.is_empty() {
                return Err("Search query cannot be empty".into());
            }

            let clean_query = query.replace('\'', "");
            let encoded = encode_component(&clean_query);
            let per_engine = limit.clamp(3, 6);

            let (bing_web, bing_rss, google_news, google_cse) = tokio::join!(
                self.fetch_bing_web(&encoded, per_engine),
                self.fetch_bing_rss(&encoded, per_engine),
                self.fetch_google_news(&encoded, per_engine),
                self.fetch_google_cse(&encoded, per_engine),
            );

            let all_batches = [bing_web, google_cse, google_news, bing_rss];
            let mut merged_inputs = Vec::new();
            let mut engine_counts = Vec::new();

            for (name, hits) in [
                ("Bing", &all_batches[0]),
                ("Google", &all_batches[1]),
                ("Google-News", &all_batches[2]),
                ("Bing-RSS", &all_batches[3]),
            ] {
                if !hits.is_empty() {
                    engine_counts.push(format!("{name}:{}", hits.len()));
                }
            }

            let max_len = all_batches.iter().map(|b| b.len()).max().unwrap_or(0);
            for i in 0..max_len {
                for batch in &all_batches {
                    if let Some(hit) = batch.get(i) {
                        merged_inputs.push(hit.clone());
                    }
                }
            }

            let merged = merge_and_dedup(merged_inputs, limit);
            if merged.is_empty() {
                return Err("Google and Bing returned 0 search results.".into());
            }

            let formatted: Vec<String> = merged
                .into_iter()
                .enumerate()
                .map(|(idx, (_engines, hit))| {
                    let snip = if hit.snippet.is_empty() {
                        String::new()
                    } else {
                        format!("\n   {}", hit.snippet)
                    };
                    format!("{}. {}\n   URL: {}{}", idx + 1, hit.title, hit.url, snip)
                })
                .collect();

            let header = format!("Engines: {}", engine_counts.join(" | "));
            let body = format!("{header}\n\n{}", formatted.join("\n\n"));
            Ok(clamp_output(&body, self.max_chars))
        })
    }
}

impl WebSearchTool {
    async fn fetch_bing_web(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url = format!("https://www.bing.com/search?q={encoded_query}");
        if let Some(renderer) = &self.renderer {
            if let Ok(html) = renderer.render_raw_html(&url).await {
                let hits = parse_bing_html(&html, limit);
                if !hits.is_empty() {
                    return hits;
                }
            }
        }
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(html) = resp.text().await else {
            return Vec::new();
        };
        parse_bing_html(&html, limit)
    }

    async fn fetch_bing_rss(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url = format!("https://www.bing.com/search?q={encoded_query}&format=rss");
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(xml) = resp.text().await else {
            return Vec::new();
        };
        parse_rss_items(&xml, "Bing", limit)
    }

    async fn fetch_google_news(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url = format!(
            "https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"
        );
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(xml) = resp.text().await else {
            return Vec::new();
        };
        parse_rss_items(&xml, "Google-News", limit)
    }

    async fn fetch_google_cse(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let (Ok(key), Ok(cx)) = (
            std::env::var("GOOGLE_API_KEY"),
            std::env::var("GOOGLE_CX"),
        ) else {
            return Vec::new();
        };
        if key.trim().is_empty() || cx.trim().is_empty() {
            return Vec::new();
        }
        let url = format!(
            "https://www.googleapis.com/customsearch/v1?key={}&cx={}&q={}&num={}",
            encode_component(key.trim()),
            encode_component(cx.trim()),
            encoded_query,
            limit.min(10)
        );
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(body) = resp.text().await else {
            return Vec::new();
        };
        parse_google_cse_json(&body, limit)
    }
}
