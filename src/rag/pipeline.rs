use std::collections::HashMap;

use crate::config::{AgentSettings, MemoryConfig};
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::embedding::onnex_embedding::onnex_embedding::NomicOnnxEmbedder;
use crate::rag::vector_store::interface::{RetrievedChunk, VectorChunk, VectorStore};
use crate::rag::vector_store::qdrant_db::vector_store::QdrantStore;

pub struct RagPipeline<E, V> {
    embedder: E,
    vector_store: V,
    config: MemoryConfig,
}

impl RagPipeline<NomicOnnxEmbedder, QdrantStore> {
    pub fn from_settings(settings: &AgentSettings) -> Result<Self, String> {
        let embedder = NomicOnnxEmbedder::new(settings);
        let vector_store = QdrantStore::from_config(&settings.memory)?;
        Ok(Self::new(embedder, vector_store, settings.memory.clone()))
    }
}

impl<E, V> RagPipeline<E, V>
where
    E: EmbeddingTrait,
    V: VectorStore,
{
    pub fn new(embedder: E, vector_store: V, config: MemoryConfig) -> Self {
        Self {
            embedder,
            vector_store,
            config,
        }
    }

    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    pub async fn init(&self) -> Result<(), String> {
        if !self.config.rag_enabled {
            return Ok(());
        }
        self.vector_store
            .ensure_collection(self.config.vector_size)
            .await
    }

    /// Pipeline A: Chunk text -> embed each chunk as document -> upsert into vector store.
    pub async fn ingest_document(
        &self,
        text: &str,
        source: &str,
        metadata: HashMap<String, String>,
    ) -> Result<usize, String> {
        if !self.config.rag_enabled {
            return Ok(0);
        }

        let chunks_text = chunk_text(
            text,
            self.config.chunk_size_chars,
            self.config.chunk_overlap_chars,
        );
        if chunks_text.is_empty() {
            return Ok(0);
        }

        let mut vector_chunks = Vec::with_capacity(chunks_text.len());
        for (idx, chunk_str) in chunks_text.into_iter().enumerate() {
            let vector = self.embedder.embed_document(&chunk_str)?;
            let mut chunk_meta = metadata.clone();
            chunk_meta.insert("chunk_index".to_string(), idx.to_string());

            vector_chunks.push(VectorChunk {
                id: stable_chunk_id(source, idx, &chunk_str),
                vector,
                text: chunk_str,
                source: source.to_string(),
                metadata: chunk_meta,
            });
        }

        let count = vector_chunks.len();
        self.vector_store.upsert(vector_chunks).await?;
        Ok(count)
    }

    /// Pipeline B (Steps 1-4): Embed query (E_Q) -> search vector store.
    pub async fn retrieve(&self, query: &str) -> Result<Vec<RetrievedChunk>, String> {
        if !self.config.rag_enabled || query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let query_vec = self.embedder.embed_query(query)?;
        self.vector_store
            .search(query_vec, self.config.top_k, self.config.score_threshold)
            .await
    }

    /// Pipeline B (Step 5): Retrieve chunks and pack them within the configured rag_context token budget.
    pub async fn retrieve_context(&self, query: &str, max_tokens: usize) -> Result<String, String> {
        let hits = self.retrieve(query).await?;
        Ok(pack_context(&hits, max_tokens))
    }

    /// Reuse an already-computed query vector to avoid duplicate embedding inference.
    pub async fn retrieve_context_with_vec(
        &self,
        query_vec: Vec<f32>,
        max_tokens: usize,
    ) -> Result<String, String> {
        if !self.config.rag_enabled {
            return Ok(String::new());
        }
        let hits = self
            .vector_store
            .search(query_vec, self.config.top_k, self.config.score_threshold)
            .await?;
        Ok(pack_context(&hits, max_tokens))
    }

    pub async fn delete_source(&self, source: &str) -> Result<(), String> {
        self.vector_store.delete_by_source(source).await
    }
}

/// Split `text` into overlapping character-bounded chunks, preferring word boundaries.
pub fn chunk_text(text: &str, chunk_size_chars: usize, overlap_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || chunk_size_chars == 0 {
        return Vec::new();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= chunk_size_chars {
        return vec![trimmed.to_string()];
    }

    let step_floor = chunk_size_chars.saturating_sub(overlap_chars).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let mut end = (start + chunk_size_chars).min(chars.len());
        if end < chars.len() {
            // Try to snap back to the last whitespace inside the second half of the window.
            let min_break = start + (chunk_size_chars / 2);
            if let Some(ws) = (min_break..end).rev().find(|&i| chars[i].is_whitespace()) {
                end = ws;
            }
        }

        let piece: String = chars[start..end].iter().collect();
        let piece = piece.trim().to_string();
        if !piece.is_empty() {
            chunks.push(piece);
        }

        if end >= chars.len() {
            break;
        }

        let next_start = end.saturating_sub(overlap_chars);
        start = if next_start <= start {
            start + step_floor
        } else {
            next_start
        };
    }

    chunks
}

/// Pack retrieved chunks into a prompt-ready context string within `max_tokens` (~4 chars/token).
pub fn pack_context(chunks: &[RetrievedChunk], max_tokens: usize) -> String {
    if chunks.is_empty() || max_tokens == 0 {
        return String::new();
    }

    let max_chars = max_tokens * 4;
    let mut out = String::new();

    for (idx, chunk) in chunks.iter().enumerate() {
        let entry = format!(
            "[{} | source: {} | score: {:.2}]\n{}\n",
            idx + 1,
            chunk.source,
            chunk.score,
            chunk.text.trim()
        );

        if out.chars().count() + entry.chars().count() > max_chars {
            if out.is_empty() {
                let truncated: String = entry.chars().take(max_chars).collect();
                out.push_str(&truncated);
            }
            break;
        }

        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&entry);
    }

    out
}

/// Deterministic FNV-1a 64-bit point ID from source, chunk index, and content.
fn stable_chunk_id(source: &str, chunk_index: usize, text: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in source
        .as_bytes()
        .iter()
        .chain(&chunk_index.to_le_bytes())
        .chain(text.as_bytes())
    {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct MockEmbedder;
    impl EmbeddingTrait for MockEmbedder {
        fn embed_query(&self, _query: &str) -> Result<Vec<f32>, String> {
            Ok(vec![1.0, 0.0, 0.0])
        }

        fn embed_document(&self, _doc: &str) -> Result<Vec<f32>, String> {
            Ok(vec![0.9, 0.1, 0.0])
        }
    }

    struct MockStore {
        stored: Mutex<Vec<VectorChunk>>,
    }

    impl MockStore {
        fn new() -> Self {
            Self {
                stored: Mutex::new(Vec::new()),
            }
        }
    }

    impl VectorStore for MockStore {
        async fn ensure_collection(&self, _vector_size: u64) -> Result<(), String> {
            Ok(())
        }

        async fn upsert(&self, chunks: Vec<VectorChunk>) -> Result<(), String> {
            self.stored.lock().unwrap().extend(chunks);
            Ok(())
        }

        async fn search(
            &self,
            _vector: Vec<f32>,
            top_k: usize,
            score_threshold: f32,
        ) -> Result<Vec<RetrievedChunk>, String> {
            let stored = self.stored.lock().unwrap();
            Ok(stored
                .iter()
                .take(top_k)
                .map(|c| RetrievedChunk {
                    id: c.id,
                    score: score_threshold.max(0.88),
                    text: c.text.clone(),
                    source: c.source.clone(),
                    metadata: c.metadata.clone(),
                })
                .collect())
        }

        async fn delete_by_source(&self, source: &str) -> Result<(), String> {
            self.stored.lock().unwrap().retain(|c| c.source != source);
            Ok(())
        }
    }

    fn test_memory_config() -> MemoryConfig {
        MemoryConfig {
            rag_enabled: true,
            qdrant_url: "http://localhost:6334".into(),
            collection_name: "agent_knowledge".into(),
            vector_size: 3,
            top_k: 5,
            score_threshold: 0.65,
            chunk_size_chars: 40,
            chunk_overlap_chars: 10,
            persist_conversations: true,
            history_dir: "./data/conversations".into(),
            recent_turns_window: 4,
            summarize_after_turns: 6,
        }
    }

    #[test]
    fn chunk_text_splits_with_overlap() {
        let text = "Rust ownership guarantees memory safety without needing a garbage collector at runtime.";
        let chunks = chunk_text(text, 40, 10);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(c.chars().count() <= 40);
        }
    }

    #[tokio::test]
    async fn ingest_retrieve_pack_and_delete_flow() {
        let pipeline = RagPipeline::new(MockEmbedder, MockStore::new(), test_memory_config());
        pipeline.init().await.expect("init");

        let count = pipeline
            .ingest_document(
                "Rust uses ownership and borrowing rules to ensure compile-time memory safety.",
                "rust_guide.md",
                HashMap::new(),
            )
            .await
            .expect("ingest");
        assert!(count >= 2);

        let ctx = pipeline
            .retrieve_context("What is Rust ownership?", 1024)
            .await
            .expect("retrieve_context");
        assert!(ctx.contains("rust_guide.md"));
        assert!(ctx.contains("ownership"));

        pipeline
            .delete_source("rust_guide.md")
            .await
            .expect("delete_source");
        let after_delete = pipeline.retrieve("ownership").await.expect("retrieve");
        assert!(after_delete.is_empty());
    }
}
