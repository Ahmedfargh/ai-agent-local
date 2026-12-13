use std::collections::HashMap;

use scraper::{Html, Selector};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub engine: &'static str,
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub fn parse_bing_html(html: &str, limit: usize) -> Vec<SearchHit> {
    let doc = Html::parse_document(html);
    let item_sel = Selector::parse("li.b_algo").unwrap();
    let link_sel = Selector::parse("h2 a").unwrap();
    let snip_sel = Selector::parse(".b_caption p, p").unwrap();

    let mut out = Vec::new();
    for item in doc.select(&item_sel) {
        if out.len() >= limit {
            break;
        }
        let Some(a) = item.select(&link_sel).next() else {
            continue;
        };
        let title = a
            .text()
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let raw_href = a.value().attr("href").unwrap_or("").trim();
        let url = decode_bing_href(raw_href);
        let snippet = item
            .select(&snip_sel)
            .next()
            .map(|p| {
                p.text()
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();

        if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            out.push(SearchHit {
                engine: "Bing",
                title,
                url,
                snippet,
            });
        }
    }
    out
}

pub fn parse_rss_items(xml: &str, engine: &'static str, limit: usize) -> Vec<SearchHit> {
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

pub fn parse_google_cse_json(body: &str, limit: usize) -> Vec<SearchHit> {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return Vec::new();
    };
    let Some(items) = v.get("items").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .take(limit)
        .filter_map(|item| {
            let title = item.get("title")?.as_str()?.trim().to_string();
            let url = item.get("link")?.as_str()?.trim().to_string();
            let snippet = item
                .get("snippet")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
                Some(SearchHit {
                    engine: "Google",
                    title,
                    url,
                    snippet,
                })
            } else {
                None
            }
        })
        .collect()
}

pub fn merge_and_dedup(hits: Vec<SearchHit>, limit: usize) -> Vec<(Vec<&'static str>, SearchHit)> {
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

    merged.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    merged.truncate(limit);
    merged
}

pub fn encode_component(input: &str) -> String {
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

pub fn decode_bing_href(raw: &str) -> String {
    let decoded_amp = decode_xml_entities(raw);
    if let Some(pos) = decoded_amp.find("u=a1") {
        let after = &decoded_amp[pos + 4..];
        let b64 = after.split('&').next().unwrap_or(after);
        if let Some(url) = decode_base64_url(b64) {
            if url.starts_with("http://") || url.starts_with("https://") {
                return url;
            }
        }
    }
    decoded_amp
}

fn decode_base64_url(input: &str) -> Option<String> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'-' | b'+' => Some(62),
            b'_' | b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input
        .bytes()
        .take_while(|&b| b != b'=')
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        let mut vals = [0u8; 4];
        for (i, &b) in chunk.iter().enumerate() {
            vals[i] = val(b)?;
        }
        if chunk.len() >= 2 {
            out.push((vals[0] << 2) | (vals[1] >> 4));
        }
        if chunk.len() >= 3 {
            out.push((vals[1] << 4) | (vals[2] >> 2));
        }
        if chunk.len() == 4 {
            out.push((vals[2] << 6) | vals[3]);
        }
    }
    String::from_utf8(out).ok()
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
    fn parses_bing_html_and_decodes_base64_urls() {
        // "https://elcinema.com/tvguide/1142/" -> aHR0cHM6Ly9lbGNpbmVtYS5jb20vdHZndWlkZS8xMTQyLw
        let html = r#"<ul><li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;u=a1aHR0cHM6Ly9lbGNpbmVtYS5jb20vdHZndWlkZS8xMTQyLw&amp;ntb=1">MBC 2 Guide</a></h2><div class="b_caption"><p>Movie times tonight</p></div></li></ul>"#;
        let bing = parse_bing_html(html, 5);
        assert_eq!(bing.len(), 1);
        assert_eq!(bing[0].title, "MBC 2 Guide");
        assert_eq!(bing[0].url, "https://elcinema.com/tvguide/1142/");
        assert_eq!(bing[0].snippet, "Movie times tonight");
    }

    #[test]
    fn parses_google_cse_json_and_dedups() {
        let json = r#"{"items":[{"title":"MBC2","link":"https://elcinema.com/tvguide/1142","snippet":"Schedule"}]}"#;
        let g = parse_google_cse_json(json, 3);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].engine, "Google");

        let b = SearchHit {
            engine: "Bing",
            title: "MBC2".into(),
            url: "https://elcinema.com/tvguide/1142/".into(),
            snippet: "Full TV schedule".into(),
        };
        let merged = merge_and_dedup(vec![g[0].clone(), b], 5);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].0, vec!["Google", "Bing"]);
    }
}
