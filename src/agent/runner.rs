use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::future::join_all;

use crate::agent::interface::PlanStep;
use crate::tools::factory::ToolFactory;
use crate::tools::shared::log_tool_execution;

pub struct StepRunResult {
    pub observation: String,
    pub used_web_search: bool,
    pub has_scraped_page: bool,
}

/// Executes `PlanStep` batches concurrently with timeouts, URL-guess protection, and debug logs.
pub async fn execute_tool_steps(
    tools: &ToolFactory,
    steps: &[PlanStep],
    allowed_urls: Option<&[String]>,
    timeout_secs: u64,
    history_dir: &str,
) -> StepRunResult {
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let log_dir = tool_log_dir(history_dir);

    let futures = steps.iter().map(|step| {
        let tool_opt = tools.init_tool(&step.tool);
        let tool_name = step.tool.clone();
        let params = match &step.params {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Null => String::new(),
            other => other.to_string(),
        };
        let unverified_url = check_unverified_url(&tool_name, &step.params, allowed_urls);
        let step_log_dir = log_dir.clone();

        async move {
            let started = Instant::now();
            if let Some(bad_url) = unverified_url {
                let msg = format!(
                    "[{tool_name} skipped] URL '{bad_url}' was not returned by web_search or provided by the user. Wait for web_search results and use an exact returned URL."
                );
                log_tool_execution(
                    step_log_dir,
                    tool_name.clone(),
                    "SKIPPED",
                    started.elapsed().as_millis(),
                    params,
                    msg.clone(),
                )
                .await;
                return (tool_name, false, msg);
            }

            match tool_opt {
                Some(tool) => {
                    let schema = tool.schema();
                    let canonical = tool.name().to_string();
                    let (status, raw_log, obs_line, succeeded) =
                        match tokio::time::timeout(timeout, tool.execute(&params)).await {
                            Ok(Ok(res)) => ("OK", res.clone(), format!("[{tool_name}] {res}"), true),
                            Ok(Err(err)) => (
                                "ERROR",
                                err.clone(),
                                format!("[{tool_name} error] {err}\nExpected schema: {schema}"),
                                false,
                            ),
                            Err(_) => {
                                let msg = format!("timed out after {}s", timeout.as_secs());
                                ("TIMEOUT", msg.clone(), format!("[{tool_name} error] {msg}"), false)
                            }
                        };
                    log_tool_execution(
                        step_log_dir,
                        canonical.clone(),
                        status,
                        started.elapsed().as_millis(),
                        params,
                        raw_log,
                    )
                    .await;
                    (canonical, succeeded, obs_line)
                }
                None => {
                    let msg = format!("[{tool_name} error] unknown tool");
                    log_tool_execution(
                        step_log_dir,
                        tool_name.clone(),
                        "UNKNOWN",
                        started.elapsed().as_millis(),
                        params,
                        msg.clone(),
                    )
                    .await;
                    (tool_name, false, msg)
                }
            }
        }
    });

    let outcomes = join_all(futures).await;
    let used_web_search = outcomes
        .iter()
        .any(|(name, ok, _)| *ok && name.eq_ignore_ascii_case("web_search"));
    let has_scraped_page = outcomes.iter().any(|(name, ok, _)| {
        *ok && matches!(name.as_str(), "scraper" | "browser_tool")
    });
    let observation = outcomes
        .into_iter()
        .map(|(_, _, line)| line)
        .collect::<Vec<_>>()
        .join("\n");

    StepRunResult {
        observation,
        used_web_search,
        has_scraped_page,
    }
}

pub fn extract_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for token in text.split_whitespace() {
        let start = token.find("https://").or_else(|| token.find("http://"));
        let Some(idx) = start else {
            continue;
        };
        let raw = &token[idx..];
        let clean = raw
            .trim_end_matches(|c: char| {
                matches!(c, '.' | ',' | ';' | ':' | ')' | ']' | '}' | '"' | '\'' | '>')
            })
            .to_string();
        if (clean.starts_with("https://") || clean.starts_with("http://"))
            && clean.len() > 10
            && !urls.contains(&clean)
        {
            urls.push(clean);
        }
    }
    urls
}

pub fn push_unique_urls(dest: &mut Vec<String>, urls: &[String], max_len: Option<usize>) {
    for u in urls {
        if !dest.contains(u) {
            dest.push(u.clone());
        }
    }
    if let Some(cap) = max_len {
        if dest.len() > cap {
            let drop_n = dest.len() - cap;
            dest.drain(..drop_n);
        }
    }
}

pub fn references_prior_urls(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    [
        "scan", "them", "those", "these", "scrape", "open", "link", "url", "website", "site", "page",
    ]
    .iter()
    .any(|w| lower.contains(w))
}

pub fn check_unverified_url(
    tool_name: &str,
    params: &serde_json::Value,
    allowed_urls: Option<&[String]>,
) -> Option<String> {
    let Some(allowed) = allowed_urls else {
        return None;
    };
    let normalized = tool_name.trim().to_ascii_lowercase();
    let is_web_fetch = matches!(
        normalized.as_str(),
        "scraper" | "web_scraper" | "scrape" | "browser_tool" | "browser"
    );
    if !is_web_fetch {
        return None;
    }

    let url = match params {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Object(map) => map
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        _ => return None,
    };

    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return None;
    }

    let norm_url = url.trim_end_matches('/');
    let matched = allowed
        .iter()
        .any(|u| u.trim_end_matches('/').eq_ignore_ascii_case(norm_url));

    if matched { None } else { Some(url) }
}

fn tool_log_dir(history_dir: &str) -> PathBuf {
    let p = Path::new(history_dir);
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("logs"),
        _ => PathBuf::from("./data/logs"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_urls_and_blocks_guessed_scraper_urls() {
        let text = "1. MBC2\n   URL: https://tv24.co.uk/channel/mbc/2026-12-13)\n2. BBC\n   URL: https://www.bbc.com/sport";
        let urls = extract_urls(text);
        assert_eq!(
            urls,
            vec![
                "https://tv24.co.uk/channel/mbc/2026-12-13",
                "https://www.bbc.com/sport"
            ]
        );

        let good = serde_json::json!({"url": "https://tv24.co.uk/channel/mbc/2026-12-13/"});
        let guessed = serde_json::json!({"url": "https://www.ddg.com/fake-url"});
        assert!(check_unverified_url("scraper", &good, Some(&urls)).is_none());
        assert_eq!(
            check_unverified_url("scraper", &guessed, Some(&urls)).as_deref(),
            Some("https://www.ddg.com/fake-url")
        );
    }
}
