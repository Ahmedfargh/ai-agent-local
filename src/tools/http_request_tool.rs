use std::time::Duration;

use reqwest::{Client, Method};
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

pub struct HttpRequestTool {
    client: Client,
    max_chars: usize,
}

#[derive(Deserialize)]
struct HttpParams {
    #[serde(default = "default_method")]
    method: String,
    url: String,
    #[serde(default)]
    body: Option<serde_json::Value>,
}

fn default_method() -> String {
    "GET".to_string()
}

impl HttpRequestTool {
    pub fn new(timeout_secs: u64, max_chars: usize) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self { client, max_chars }
    }
}

impl AiTool for HttpRequestTool {
    fn name(&self) -> &str {
        "http_request"
    }

    fn schema(&self) -> String {
        "http_request(method?: \"GET\"|\"POST\"|\"PUT\"|\"DELETE\", url: string, body?: object) — send an HTTP/JSON request to an API"
            .to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p: HttpParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for http_request: {e}"))?;

            let url = p.url.trim();
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err("URL must start with http:// or https://".into());
            }

            let method = Method::from_bytes(p.method.trim().to_uppercase().as_bytes())
                .map_err(|e| format!("Invalid HTTP method: {e}"))?;

            let mut req = self.client.request(method, url);
            if let Some(body) = p.body {
                req = req.json(&body);
            }

            let resp = req
                .send()
                .await
                .map_err(|e| format!("HTTP request failed: {e}"))?;
            let status = resp.status();
            let text = resp
                .text()
                .await
                .map_err(|e| format!("Failed reading body: {e}"))?;

            let out = format!("HTTP {status}\n{text}");
            Ok(out.chars().take(self.max_chars).collect())
        })
    }
}
