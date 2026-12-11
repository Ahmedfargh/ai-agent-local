use std::collections::HashMap;
use std::time::Duration;

use reqwest::Client;
use scraper::{Html, Selector};
use serde::Deserialize;
use serde_json::Value;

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
    6
}

#[derive(Debug, Clone)]
struct SearchHit {
    engine: &'static str,
    title: String,
    url: String,
    snippet: String,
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
        "web_search(query: string, limit?: number) — meta-search across DuckDuckGo, Bing, Google News, and Wikipedia concurrently; returns deduplicated titles, URLs, and snippets".to_string()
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

            let (ddg, bing, gnews, wiki, ddg_ia) = tokio::join!(
                self.fetch_ddg_lite(&encoded, per_engine),
                self.fetch_bing_rss(&encoded, per_engine),
                self.fetch_gnews_rss(&encoded, per_engine),
                self.fetch_wikipedia(&encoded, 3),
                self.fetch_ddg_instant(&encoded),
            );
            let all_batches = [ddg, bing, gnews, wiki, ddg_ia];
            let mut merged_inputs = Vec::new();
            let mut engine_counts = Vec::new();

            for (name, hits) in [
                ("DDG", &all_batches[0]),
                ("Bing", &all_batches[1]),
                ("GNews", &all_batches[2]),
                ("Wiki", &all_batches[3]),
                ("DDG-IA", &all_batches[4]),
            ] {
                if !hits.is_empty() {
                    engine_counts.push(format!("{name}:{}", hits.len()));
                }
            }

            // Interleave round-robin across engines before deduplicating so all engines stay represented.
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
                return Err(
                    "All search engines returned 0 results or blocked automated requests.".into(),
                );
            }

            let formatted: Vec<String> = merged
                .into_iter()
                .enumerate()
                .map(|(idx, (engines, hit))| {
                    let snip = if hit.snippet.is_empty() {
                        String::new()
                    } else {
                        format!("\n   {}", hit.snippet)
                    };
                    format!(
                        "{}. [{}] {}\n   URL: {}{}",
                        idx + 1,
                        engines.join(", "),
                        hit.title,
                        hit.url,
                        snip
                    )
                })
                .collect();

            let header = format!("Engines: {}", engine_counts.join(" | "));
            let body = format!("{header}\n\n{}", formatted.join("\n\n"));
            Ok(clamp_output(&body, self.max_chars))
        })
    }
}

impl WebSearchTool {
    async fn fetch_ddg_lite(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url = format!("https://lite.duckduckgo.com/lite/?q={encoded_query}");
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(html) = resp.text().await else {
            return Vec::new();
        };
        parse_ddg_lite(&html, limit)
    }

    async fn fetch_bing_rss(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url =
            format!("https://www.bing.com/search?q={encoded_query}&format=rss&mkt=en-US&setlang=en");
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

    async fn fetch_gnews_rss(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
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
        parse_rss_items(&xml, "GNews", limit)
    }

    async fn fetch_wikipedia(&self, encoded_query: &str, limit: usize) -> Vec<SearchHit> {
        let url = format!(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded_query}&format=json&srlimit={limit}"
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
        parse_wikipedia_json(&body, limit)
    }

    async fn fetch_ddg_instant(&self, encoded_query: &str) -> Vec<SearchHit> {
        let url = format!(
            "https://api.duckduckgo.com/?q={encoded_query}&format=json&no_html=1&skip_disambig=1"
        );
        let Ok(resp) = self.client.get(&url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(v) = resp.json::<Value>().await else {
            return Vec::new();
        };
        let mut hits = Vec::new();
        let abs = v.get("AbstractText").and_then(Value::as_str).unwrap_or("").trim();
        let abs_url = v.get("AbstractURL").and_then(Value::as_str).unwrap_or("").trim();
        let heading = v.get("Heading").and_then(Value::as_str).unwrap_or("Instant Answer").trim();
        if !abs.is_empty() && !abs_url.is_empty() {
            hits.push(SearchHit {
                engine: "DDG-IA",
                title: heading.to_string(),
                url: abs_url.to_string(),
                snippet: abs.to_string(),
            });
        }
        hits
    }
}

fn parse_ddg_lite(html: &str, limit: usize) -> Vec<SearchHit> {
    let doc = Html::parse_document(html);
    let link_sel = Selector::parse("a.result-link").unwrap();
    let snippet_sel = Selector::parse("td.result-snippet").unwrap();

    let links: Vec<_> = doc.select(&link_sel).collect();
    let snippets: Vec<String> = doc
        .select(&snippet_sel)
        .map(|e| e.text().collect::<String>().split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();

    let mut out = Vec::new();
    for (idx, a) in links.into_iter().take(limit).enumerate() {
        let title = a.text().collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ");
        let raw_href = a.value().attr("href").unwrap_or("");
        let url = unwrap_ddg_href(raw_href);
        let snippet = snippets.get(idx).cloned().unwrap_or_default();
        if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            out.push(SearchHit {
                engine: "DDG",
                title,
                url,
                snippet,
            });
        }
    }
    out
}

fn parse_rss_items(xml: &str, engine: &'static str, limit: usize) -> Vec<SearchHit> {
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
        let url = extract_xml_tag(item_xml, "link");
        let snippet = strip_tags(&extract_xml_tag(item_xml, "description"));

        if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            out.push(SearchHit {
                engine,
                title,
                url,
                snippet,
            });
        }
    }

    out
}

fn parse_wikipedia_json(body: &str, limit: usize) -> Vec<SearchHit> {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return Vec::new();
    };
    let Some(arr) = v.pointer("/query/search").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .take(limit)
        .filter_map(|item| {
            let title = item.get("title")?.as_str()?.trim().to_string();
            if title.is_empty() {
                return None;
            }
            let snippet = strip_tags(
                &decode_xml_entities(item.get("snippet").and_then(Value::as_str).unwrap_or("")),
            );
            let slug = encode_component(&title.replace(' ', "_"));
            Some(SearchHit {
                engine: "Wiki",
                title: format!("{title} - Wikipedia"),
                url: format!("https://en.wikipedia.org/wiki/{slug}"),
                snippet,
            })
        })
        .collect()
}

fn merge_and_dedup(hits: Vec<SearchHit>, limit: usize) -> Vec<(Vec<&'static str>, SearchHit)> {
    let mut merged: Vec<(Vec<&'static str>, SearchHit)> = Vec::new();
    let mut index_by_url: HashMap<String, usize> = HashMap::new();

    for hit in hits {
        let key = hit.url.trim_end_matches('/').to_ascii_lowercase();
        if let Some(&idx) = index_by_url.get(&key) {
            if !merged[idx].0.contains(&hit.engine) {
                merged[idx].0.push(hit.engine);
            }
            if merged[idx].1.snippet.len() < hit.snippet.len() {
                merged[idx].1.snippet = hit.snippet;
            }
        } else {
            index_by_url.insert(key, merged.len());
            merged.push((vec![hit.engine], hit));
        }
    }

    // Prioritize URLs confirmed by multiple engines while preserving interleaved order on ties.
    merged.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    merged.truncate(limit);
    merged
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
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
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
        let parsed = parse_rss_items(xml, "Bing", 5);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].title, "Match A & B");
        assert_eq!(parsed[0].url, "https://example.com/a");
        assert_eq!(parsed[0].snippet, "Live 2-1");
    }

    #[test]
    fn parses_ddg_lite_and_dedups_across_engines() {
        let html = r#"<table><tr><td><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.bbc.com%2Fsport" class='result-link'>BBC Sport</a></td></tr><tr><td class='result-snippet'>Scores and fixtures</td></tr></table>"#;
        let ddg = parse_ddg_lite(html, 5);
        assert_eq!(ddg.len(), 1);
        assert_eq!(ddg[0].url, "https://www.bbc.com/sport");

        let bing = SearchHit {
            engine: "Bing",
            title: "BBC Sport".into(),
            url: "https://www.bbc.com/sport/".into(),
            snippet: "Latest football scores and fixtures from BBC Sport".into(),
        };
        let merged = merge_and_dedup(vec![ddg[0].clone(), bing], 5);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].0, vec!["DDG", "Bing"]);
    }

    #[test]
    fn parses_wikipedia_search_json() {
        let json = r#"{"query":{"search":[{"title":"UEFA Champions League","snippet":"Annual <span class=\"searchmatch\">football</span> competition"}]}}"#;
        let wiki = parse_wikipedia_json(json, 3);
        assert_eq!(wiki.len(), 1);
        assert!(wiki[0].url.contains("UEFA_Champions_League"));
        assert_eq!(wiki[0].snippet, "Annual football competition");
    }
}
