use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct MemoryNoteTool<E, V> {
    rag: Arc<RagPipeline<E, V>>,
    max_tokens: usize,
}

#[derive(Deserialize)]
struct NoteParams {
    action: String,
    #[serde(default)]
    note: String,
    #[serde(default)]
    query: String,
    #[serde(default = "default_tag")]
    tag: String,
}

fn default_tag() -> String {
    "general".to_string()
}

impl<E, V> MemoryNoteTool<E, V> {
    pub fn new(rag: Arc<RagPipeline<E, V>>, max_tokens: usize) -> Self {
        Self { rag, max_tokens }
    }
}

impl<E, V> AiTool for MemoryNoteTool<E, V>
where
    E: EmbeddingTrait + Send + Sync,
    V: VectorStore + Send + Sync,
{
    fn name(&self) -> &str {
        "memory_note"
    }

    fn schema(&self) -> String {
        "memory_note(action: \"save\"|\"recall\", note?: string, query?: string, tag?: string) — save or recall long-term facts/preferences in Qdrant".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: NoteParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for memory_note: {e}"))?;

            match parsed.action.as_str() {
                "save" => {
                    if parsed.note.trim().is_empty() {
                        return Err("Note cannot be empty".into());
                    }
                    let mut meta = HashMap::new();
                    meta.insert("kind".to_string(), "memory_note".to_string());
                    meta.insert("tag".to_string(), parsed.tag.clone());
                    let source = format!("memory_note:{}", parsed.tag);
                    let count = self.rag.ingest_document(&parsed.note, &source, meta).await?;
                    Ok(format!("Saved note under '{source}' ({count} chunk)."))
                }
                "recall" => {
                    let q = if parsed.query.trim().is_empty() {
                        &parsed.note
                    } else {
                        &parsed.query
                    };
                    let ctx = self.rag.retrieve_context(q, self.max_tokens).await?;
                    if ctx.is_empty() {
                        Ok("No matching memories found.".into())
                    } else {
                        Ok(ctx)
                    }
                }
                other => Err(format!("Unknown action '{other}'. Use: save, recall")),
            }
        })
    }
}
