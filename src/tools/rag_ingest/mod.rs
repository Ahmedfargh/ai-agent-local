use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;

use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct RagIngestTool<E, V> {
    rag: Arc<RagPipeline<E, V>>,
}

#[derive(Deserialize)]
struct IngestParams {
    #[serde(default)]
    path: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    source: String,
}

impl<E, V> RagIngestTool<E, V> {
    pub fn new(rag: Arc<RagPipeline<E, V>>) -> Self {
        Self { rag }
    }
}

impl<E, V> AiTool for RagIngestTool<E, V>
where
    E: EmbeddingTrait + Send + Sync,
    V: VectorStore + Send + Sync,
{
    fn name(&self) -> &str {
        "rag_ingest"
    }

    fn schema(&self) -> String {
        "rag_ingest(path?: string, text?: string, source?: string) — index a local file/directory (.md/.txt/.rs/.toml/.json) or raw text into Qdrant RAG memory".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: IngestParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for rag_ingest: {e}"))?;

            if !parsed.text.trim().is_empty() {
                let source = if parsed.source.trim().is_empty() {
                    "manual_input"
                } else {
                    parsed.source.trim()
                };
                let count = self
                    .rag
                    .ingest_document(&parsed.text, source, HashMap::new())
                    .await?;
                return Ok(format!("Indexed {count} chunks from '{source}' into Qdrant."));
            }

            let target = Path::new(parsed.path.trim());
            if parsed.path.trim().is_empty() || !target.exists() {
                return Err(format!("Path does not exist: '{}'", parsed.path));
            }

            let mut files = Vec::new();
            collect_indexable_files(target, 0, 4, &mut files);
            if files.is_empty() {
                return Err("No readable text/code files found to ingest.".into());
            }

            let mut total_chunks = 0;
            for file in &files {
                if let Ok(content) = fs::read_to_string(file) {
                    let src = file.display().to_string();
                    total_chunks += self
                        .rag
                        .ingest_document(&content, &src, HashMap::new())
                        .await?;
                }
            }

            Ok(format!(
                "Indexed {total_chunks} chunks across {} file(s) into Qdrant.",
                files.len()
            ))
        })
    }
}

fn collect_indexable_files(path: &Path, depth: usize, max_depth: usize, out: &mut Vec<std::path::PathBuf>) {
    if depth > max_depth || out.len() >= 50 {
        return;
    }
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= 50 {
            break;
        }
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if !name.starts_with('.') && name != "target" {
                collect_indexable_files(&p, depth + 1, max_depth, out);
            }
        } else if matches!(
            p.extension().and_then(|e| e.to_str()),
            Some("md" | "txt" | "rs" | "toml" | "json")
        ) {
            out.push(p);
        }
    }
}
