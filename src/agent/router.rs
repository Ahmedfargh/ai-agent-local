use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;

pub const SEMANTIC_ROUTING_THRESHOLD: usize = 8;
pub const TOP_TOOLS_K: usize = 6;
#[derive(Clone)]
pub struct ToolEmbedding {
    pub name: String,
    pub schema: String,
    pub keywords: &'static str,
    pub vector: Vec<f32>,
}

/// Semantic + keyword hybrid router that narrows large toolsets down to the top-K relevant schemas.
#[derive(Default, Clone)]
pub struct ToolRouter {
    entries: Vec<ToolEmbedding>,
}

impl ToolRouter {
    pub fn build<E: EmbeddingTrait>(embedder: &E, tool_entries: &[(String, String)]) -> Result<Self, String> {
        let mut embedded = Vec::with_capacity(tool_entries.len());
        for (name, schema) in tool_entries {
            let keywords = tool_keywords(name);
            let doc = if keywords.is_empty() {
                format!("{name}: {schema}")
            } else {
                format!("{name}: {schema} | keywords: {keywords}")
            };
            let vector = embedder.embed_document(&doc)?;
            embedded.push(ToolEmbedding {
                name: name.clone(),
                schema: schema.clone(),
                keywords,
                vector,
            });
        }
        Ok(Self { entries: embedded })
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn select(&self, prompt: &str, query_vec: &[f32], k: usize) -> Vec<String> {
        select_top_tools(&self.entries, prompt, query_vec, k)
    }
}

pub fn select_top_tools(
    entries: &[ToolEmbedding],
    prompt: &str,
    query_vec: &[f32],
    k: usize,
) -> Vec<String> {
    let prompt_lower = prompt.to_ascii_lowercase();
    let prompt_words: Vec<&str> = prompt_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 2)
        .collect();

    let mut scored: Vec<(f32, &str)> = entries
        .iter()
        .map(|e| {
            let explicit = if prompt_lower.contains(&e.name.to_ascii_lowercase()) {
                2.0f32
            } else {
                0.0f32
            };
            let kw_hits = e
                .keywords
                .split_whitespace()
                .filter(|kw| prompt_words.contains(kw))
                .count()
                .min(4) as f32;
            let sim = cosine_sim(query_vec, &e.vector);
            (explicit + kw_hits * 0.12 + sim, e.schema.as_str())
        })
        .collect();

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut selected: Vec<String> = scored
        .into_iter()
        .take(k)
        .map(|(_, s)| s.to_string())
        .collect();

    let pairs = [
        ("web_search(", "scraper", "scraper("),
        ("web_search(", "browser_tool", "browser_tool("),
        ("file_editor(", "code_search", "code_search("),
    ];
    for (trigger, partner_name, partner_prefix) in pairs {
        if selected.iter().any(|s| s.starts_with(trigger))
            && !selected.iter().any(|s| s.starts_with(partner_prefix))
        {
            if let Some(partner) = entries.iter().find(|e| e.name == partner_name) {
                selected.push(partner.schema.clone());
            }
        }
    }

    selected
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

pub fn tool_keywords(name: &str) -> &'static str {
    match name {
        "web_search" => "search google bing online internet news scores fixtures results latest live weather price match game",
        "scraper" => "fetch scrape webpage html url link website read article page",
        "browser_tool" => "browser chrome chromium javascript dom click type render interactive page",
        "http_request" => "http https api rest json endpoint post put delete get",
        "datetime_calc" => "date time clock today utc local calculate math arithmetic equation sqrt add multiply percentage days diff",
        "pdf_reader" => "pdf document ebook paper extract pages text metadata",
        "package_tool" => "pacman apt dpkg package installed orphans aur cache update",
        "cargo_tool" => "rust cargo build check test clippy fmt compile lint",
        "process_tool" => "process pid ps memory rss systemd service unit journalctl logs",
        "archive_tool" => "zip unzip tar gzip extract compress archive unpack bundle",
        "todo_tool" => "todo task reminder checklist sqlite key value note store",
        "notify_tool" => "notify notification alert popup desktop message",
        "net_diag" => "network wifi dns port ping latency ip address connection internet",
        "device_info" => "system os laptop hardware cpu ram memory disk gpu temperature sensors",
        "device_diagnose" => "diagnose health slow full space storage battery failed services error logs open ports",
        "device_explorer" => "file directory folder ls stat read cat find path",
        "file_editor" => "edit write patch create modify save code file",
        "code_search" => "search code grep rg regex find symbol function",
        "git_tool" => "git status diff log commit branch repo",
        "clipboard_tool" => "clipboard copy paste text",
        "command_tools" => "shell command run terminal cli",
        "rag_ingest" => "rag index embed ingest qdrant knowledge document",
        "memory_note" => "memory remember recall save note fact preference",
        "conversation_loader" => "history previous conversation past session chat log",
        "run_camera_tool" => "camera webcam photo picture snapshot capture image frame selfie",
        "capture_video_camera" => "video record webcam clip mp4 movie keyframes frames capture",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_tool_selection_prioritizes_explicit_and_similar_tools() {
        let entries = vec![
            ToolEmbedding {
                name: "git_tool".into(),
                schema: "git_tool(...)".into(),
                keywords: "git status diff",
                vector: vec![1.0, 0.0, 0.0],
            },
            ToolEmbedding {
                name: "net_diag".into(),
                schema: "net_diag(...)".into(),
                keywords: "wifi ping dns",
                vector: vec![0.0, 1.0, 0.0],
            },
            ToolEmbedding {
                name: "pdf_reader".into(),
                schema: "pdf_reader(...)".into(),
                keywords: "pdf document",
                vector: vec![0.0, 0.0, 1.0],
            },
        ];
        let selected = select_top_tools(&entries, "please run pdf_reader on this", &[1.0, 0.0, 0.0], 2);
        assert_eq!(selected, vec!["pdf_reader(...)", "git_tool(...)"]);
    }
}
