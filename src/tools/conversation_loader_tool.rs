use std::fs;
use std::path::PathBuf;

use serde::Deserialize;

use crate::config::ConversationLoaderConfig;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct ConversationLoaderTool {
    history_dir: PathBuf,
    config: ConversationLoaderConfig,
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct LoaderParams {
    #[serde(default)]
    session_id: String,
}

impl ConversationLoaderTool {
    pub fn new(
        history_dir: impl Into<PathBuf>,
        config: ConversationLoaderConfig,
        max_chars: usize,
    ) -> Self {
        Self {
            history_dir: history_dir.into(),
            config,
            max_chars,
        }
    }
}

impl AiTool for ConversationLoaderTool {
    fn name(&self) -> &str {
        "conversation_loader"
    }

    fn schema(&self) -> String {
        "conversation_loader(session_id?: string) — list saved sessions or load a past conversation by session_id".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let session_id = serde_json::from_str::<LoaderParams>(params)
                .map(|p| p.session_id)
                .unwrap_or_else(|_| params.trim().to_string());
            let session_id = session_id.trim();

            if session_id.is_empty() || session_id == "list" {
                let Ok(entries) = fs::read_dir(&self.history_dir) else {
                    return Ok(format!(
                        "No saved sessions in '{}'.",
                        self.history_dir.display()
                    ));
                };
                let mut names: Vec<String> = entries
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        if p.extension()?.to_str()? == "json" {
                            Some(p.file_stem()?.to_string_lossy().into_owned())
                        } else {
                            None
                        }
                    })
                    .collect();
                names.sort();
                return Ok(format!("Saved sessions: {}", names.join(", ")));
            }

            if session_id.contains('/') || session_id.contains("..") {
                return Err("Invalid session_id".into());
            }

            let path = self.history_dir.join(format!("{session_id}.json"));
            let raw = fs::read_to_string(&path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            let parsed: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("Invalid session JSON: {e}"))?;

            let summary = parsed.get("summary").and_then(|v| v.as_str()).unwrap_or("");
            let turns = parsed
                .get("turns")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let start = arr.len().saturating_sub(self.config.max_loaded_messages);
                    arr[start..]
                        .iter()
                        .filter_map(|t| {
                            Some(format!(
                                "{}: {}",
                                t.get("role")?.as_str()?,
                                t.get("content")?.as_str()?
                            ))
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();

            let out = format!("Summary: {summary}\n\nTurns:\n{turns}");
            Ok(out.chars().take(self.max_chars).collect())
        })
    }
}
