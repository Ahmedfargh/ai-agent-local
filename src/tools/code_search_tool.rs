use std::fs;
use std::path::{Path, PathBuf};

use regex::RegexBuilder;
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

pub struct CodeSearchTool {
    working_dir: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize)]
struct SearchParams {
    pattern: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default)]
    case_insensitive: bool,
    #[serde(default = "default_max_results")]
    max_results: usize,
}

fn default_path() -> String {
    ".".to_string()
}

fn default_max_results() -> usize {
    40
}

impl CodeSearchTool {
    pub fn new(working_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        Self {
            working_dir: working_dir.into(),
            max_chars,
        }
    }
}

impl AiTool for CodeSearchTool {
    fn name(&self) -> &str {
        "code_search"
    }

    fn schema(&self) -> String {
        "code_search(pattern: string, path?: string, case_insensitive?: bool, max_results?: number) — regex search across project files".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p: SearchParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for code_search: {e}"))?;

            let re = RegexBuilder::new(&p.pattern)
                .case_insensitive(p.case_insensitive)
                .build()
                .map_err(|e| format!("Invalid regex '{}': {e}", p.pattern))?;

            let root = self.working_dir.join(p.path.trim());
            let mut hits = Vec::new();
            search_dir(&root, &re, p.max_results.clamp(1, 100), &mut hits);

            let out = if hits.is_empty() {
                format!("No matches for '{}'.", p.pattern)
            } else {
                hits.join("\n")
            };
            Ok(out.chars().take(self.max_chars).collect())
        })
    }
}

fn search_dir(dir: &Path, re: &regex::Regex, max_results: usize, hits: &mut Vec<String>) {
    if hits.len() >= max_results {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if hits.len() >= max_results {
            break;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if !name.starts_with('.') && name != "target" && name != "qdrant_storage" {
                search_dir(&path, re, max_results, hits);
            }
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if re.is_match(line) {
                hits.push(format!("{}:{}: {}", path.display(), idx + 1, line.trim()));
                if hits.len() >= max_results {
                    break;
                }
            }
        }
    }
}
