use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;
use std::time::Duration;

pub fn clamp_output(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let clipped: String = text.chars().take(max_chars).collect();
    format!("{clipped}\n... [truncated]")
}

pub fn shared_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

pub async fn run_blocking_cmd(mut cmd: Command) -> Result<Output, String> {
    tokio::task::spawn_blocking(move || cmd.output())
        .await
        .map_err(|e| format!("Task join error: {e}"))?
        .map_err(|e| format!("Command execution failed: {e}"))
}

pub fn html_to_clean_text(raw_html: &str) -> String {
    static STRIP_CHROME_RE: OnceLock<regex::Regex> = OnceLock::new();
    let strip_re = STRIP_CHROME_RE.get_or_init(|| {
        regex::Regex::new(
            r"(?is)<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>|<noscript\b[^>]*>.*?</noscript>|<nav\b[^>]*>.*?</nav>|<footer\b[^>]*>.*?</footer>|<aside\b[^>]*>.*?</aside>",
        )
        .expect("valid chrome regex")
    });
    let cleaned = strip_re.replace_all(raw_html, " ");

    let doc = scraper::Html::parse_document(&cleaned);
    for css in ["main", "article", "[role='main']"] {
        if let Ok(sel) = scraper::Selector::parse(css) {
            if let Some(el) = doc.select(&sel).next() {
                let inner = el.inner_html();
                if let Ok(text) = html2text::from_read(inner.as_bytes(), 100) {
                    let compact = collapse_blank_lines(&text);
                    if compact.chars().count() >= 200 {
                        return compact;
                    }
                }
            }
        }
    }

    let full = html2text::from_read(cleaned.as_bytes(), 100)
        .unwrap_or_else(|_| cleaned.into_owned());
    collapse_blank_lines(&full)
}

fn collapse_blank_lines(text: &str) -> String {
    let mut out = Vec::new();
    let mut blanks = 0usize;
    for line in text.lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            blanks += 1;
            if blanks <= 1 && !out.is_empty() {
                out.push("");
            }
        } else {
            blanks = 0;
            out.push(trimmed);
        }
    }
    out.join("\n").trim().to_string()
}

pub fn format_tool_log_entry(
    timestamp: &str,
    tool_name: &str,
    status: &str,
    elapsed_ms: u128,
    params: &str,
    output: &str,
) -> String {
    format!(
        "=== [{timestamp}] tool={tool_name} status={status} elapsed={elapsed_ms}ms ===\nparams: {params}\noutput:\n{output}\n\n"
    )
}

pub async fn log_tool_execution(
    log_dir: PathBuf,
    tool_name: String,
    status: &'static str,
    elapsed_ms: u128,
    params: String,
    output: String,
) {
    let timestamp = chrono::Local::now().to_rfc3339();
    let entry = format_tool_log_entry(&timestamp, &tool_name, status, elapsed_ms, &params, &output);
    let safe_name: String = tool_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let file_stem = if safe_name.is_empty() { "unknown".to_string() } else { safe_name };

    let _ = tokio::task::spawn_blocking(move || {
        let _ = write_log_files(&log_dir, &file_stem, &entry);
    })
    .await;
}

fn write_log_files(log_dir: &Path, tool_stem: &str, entry: &str) -> std::io::Result<()> {
    fs::create_dir_all(log_dir)?;
    for path in [log_dir.join("tools.log"), log_dir.join(format!("{tool_stem}.log"))] {
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        f.write_all(entry.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{html_to_clean_text, write_log_files, format_tool_log_entry};

    #[test]
    fn strips_chrome_and_extracts_clean_text() {
        let html = "<html><head><style>body{}</style><script>alert(1)</script></head><body><nav>Menu</nav><main><p>5:30am Movie One</p><p>7:00am Movie Two</p></main><footer>Copyright</footer></body></html>";
        let txt = html_to_clean_text(html);
        assert!(txt.contains("5:30am Movie One"));
        assert!(!txt.contains("alert(1)"));
        assert!(!txt.contains("Menu"));
        assert!(!txt.contains("Copyright"));
    }

    #[test]
    fn writes_tool_debug_log_files() {
        let dir = std::env::temp_dir().join(format!("rust_ai_log_test_{}", std::process::id()));
        let entry = format_tool_log_entry(
            "2026-12-13T16:12:00+02:00",
            "scraper",
            "OK",
            42,
            r#"{"url":"https://example.com"}"#,
            "hello world",
        );
        write_log_files(&dir, "scraper", &entry).expect("write logs");
        let combined = std::fs::read_to_string(dir.join("tools.log")).expect("read tools.log");
        let per_tool = std::fs::read_to_string(dir.join("scraper.log")).expect("read scraper.log");
        assert!(combined.contains("tool=scraper status=OK elapsed=42ms"));
        assert!(per_tool.contains("hello world"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
