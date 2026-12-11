use std::time::Duration;

use reqwest::Client;
use scraper::{Html, Selector};
use serde::Deserialize;

use crate::config::ScraperConfig;
use crate::tools::interface::{clamp_output, AiTool, ToolFuture};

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
        "web_search(query: string, limit?: number) — search the web and return top titles, real URLs, and snippets".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let (query, limit) = match serde_json::from_str::<SearchParams>(params) {
                Ok(p) => (p.query, p.limit.clamp(1, 10)),
                Err(_) => (params.trim().to_string(), 5),
            };
            let query = query.trim();
            if query.is_empty() {
                return Err("Search query cannot be empty".into());
            }

            let clean_query = query.replace('\'', "");
            let encoded = encode_component(&clean_query);

            // Primary: Bing RSS search feed (structured XML, clean direct URLs, no JS/captcha gate).
            let bing_url =
                format!("https://www.bing.com/search?q={encoded}&format=rss&mkt=en-US&setlang=en");
            if let Ok(resp) = self.client.get(&bing_url).send().await {
                if resp.status().is_success() {
                    if let Ok(xml) = resp.text().await {
                        let results = parse_rss_items(&xml, limit);
                        if !results.is_empty() {
                            return Ok(clamp_output(&results.join("\n\n"), self.max_chars));
                        }
                    }
                }
            }

            // Secondary fallback: Google News RSS (great for recent events, sports, news).
            let gnews_url = format!(
                "https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
            );
            if let Ok(resp) = self.client.get(&gnews_url).send().await {
                if resp.status().is_success() {
                    if let Ok(xml) = resp.text().await {
                        let results = parse_rss_items(&xml, limit);
                        if !results.is_empty() {
                            return Ok(clamp_output(&results.join("\n\n"), self.max_chars));
                        }
                    }
                }
            }

            // Tertiary fallback: DuckDuckGo HTML with real URL unwrapping.
            let ddg_url = format!("https://html.duckduckgo.com/html/?q={encoded}");
            let html = self
                .client
                .get(&ddg_url)
                .send()
                .await
                .map_err(|e| format!("Search request failed: {e}"))?
                .text()
                .await
                .map_err(|e| format!("Failed reading search response: {e}"))?;

            let results = parse_ddg_html(&html, limit);
            if results.is_empty() {
                if html.contains("anomaly") || html.contains("challenge") {
                    return Err(
                        "Search engines blocked automated HTML search; try scraper or browser_tool on a direct site URL.".into(),
                    );
                }
                return Ok("No search results found.".to_string());
            }

            Ok(clamp_output(&results.join("\n\n"), self.max_chars))
        })
    }
}

fn parse_rss_items(xml: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;

    while out.len() < limit {
        let Some(start) = rest.find("<item>") else {
            break;
        };
        let after_start = &rest[start + 6..];
        let Some(end) = after_start.find("</item>") else {
            break;
        };
        let item_xml = &after_start[..end];
        rest = &after_start[end + 7..];

        let title = extract_xml_tag(item_xml, "title");
        let link = extract_xml_tag(item_xml, "link");
        let desc = strip_tags(&extract_xml_tag(item_xml, "description"));

        if !title.is_empty() && !link.is_empty() {
            let idx = out.len() + 1;
            out.push(format!("{idx}. {title}\n   URL: {link}\n   {desc}"));
        }
    }

    out
}

fn extract_xml_tag(xml: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let Some(s) = xml.find(&open) else {
        return String::new();
    };
    let content = &xml[s + open.len()..];
    let Some(e) = content.find(&close) else {
        return String::new();
    };
    let raw = content[..e].trim();
    let unwrapped = raw
        .strip_prefix("<![CDATA[")
        .and_then(|v| v.strip_suffix("]]>"))
        .unwrap_or(raw);
    decode_xml_entities(unwrapped).trim().to_string()
}

fn strip_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<String> {
    let doc = Html::parse_document(html);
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
        let raw_href = item
            .select(&title_sel)
            .next()
            .and_then(|e| e.value().attr("href"))
            .unwrap_or("");
        let href = unwrap_ddg_href(raw_href);
        let snippet = item
            .select(&snippet_sel)
            .next()
            .map(|e| e.text().collect::<String>().trim().to_string())
            .unwrap_or_default();

        if !title.is_empty() && !href.is_empty() {
            out.push(format!("{}. {title}\n   URL: {href}\n   {snippet}", idx + 1));
        }
    }
    out
}

fn unwrap_ddg_href(raw: &str) -> String {
    if let Some(pos) = raw.find("uddg=") {
        let after = &raw[pos + 5..];
        let encoded = after.split('&').next().unwrap_or(after);
        return percent_decode(encoded);
    }
    if raw.starts_with("//") {
        return format!("https:{raw}");
    }
    raw.to_string()
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rss_items_cleanly() {
        let xml = r#"<rss><channel>
            <item><title>Match A &amp; B</title><link>https://example.com/a</link><description>&lt;b&gt;Live&lt;/b&gt; 2-1</description></item>
        </channel></rss>"#;
        let parsed = parse_rss_items(xml, 5);
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].contains("Match A & B"));
        assert!(parsed[0].contains("URL: https://example.com/a"));
        assert!(parsed[0].contains("Live 2-1"));
    }

    #[test]
    fn unwraps_ddg_uddg_urls() {
        let raw = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.bbc.com%2Fsport&rut=abc";
        assert_eq!(unwrap_ddg_href(raw), "https://www.bbc.com/sport");
    }
}
