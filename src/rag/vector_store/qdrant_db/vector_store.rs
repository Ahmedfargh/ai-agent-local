use std::collections::HashMap;

use qdrant_client::qdrant::{
    point_id::PointIdOptions, Condition, CreateCollectionBuilder, DeletePointsBuilder, Distance,
    Filter, PointStruct, QueryPointsBuilder, ScoredPoint, UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::{Payload, Qdrant};

use crate::config::MemoryConfig;
use crate::rag::vector_store::interface::{RetrievedChunk, VectorChunk, VectorStore};

pub struct QdrantStore {
    client: Qdrant,
    collection: String,
    vector_size: u64,
}

impl QdrantStore {
    pub fn from_config(cfg: &MemoryConfig) -> Result<Self, String> {
        let client = Qdrant::from_url(&cfg.qdrant_url)
            .skip_compatibility_check()
            .build()
            .map_err(|e| format!("Failed to create Qdrant client '{}': {e}", cfg.qdrant_url))?;

        Ok(Self {
            client,
            collection: cfg.collection_name.clone(),
            vector_size: cfg.vector_size,
        })
    }

    pub fn collection(&self) -> &str {
        &self.collection
    }

    pub fn vector_size(&self) -> u64 {
        self.vector_size
    }
}

impl VectorStore for QdrantStore {
    async fn ensure_collection(&self, vector_size: u64) -> Result<(), String> {
        let exists = self
            .client
            .collection_exists(&self.collection)
            .await
            .map_err(|e| format!("Failed to check Qdrant collection '{}': {e}", self.collection))?;

        if !exists {
            self.client
                .create_collection(
                    CreateCollectionBuilder::new(&self.collection)
                        .vectors_config(VectorParamsBuilder::new(vector_size, Distance::Cosine)),
                )
                .await
                .map_err(|e| {
                    format!("Failed to create Qdrant collection '{}': {e}", self.collection)
                })?;
        }

        Ok(())
    }

    async fn upsert(&self, chunks: Vec<VectorChunk>) -> Result<(), String> {
        if chunks.is_empty() {
            return Ok(());
        }

        self.ensure_collection(self.vector_size).await?;

        let points: Vec<PointStruct> = chunks.into_iter().map(chunk_to_point).collect();

        self.client
            .upsert_points(UpsertPointsBuilder::new(&self.collection, points).wait(true))
            .await
            .map_err(|e| format!("Failed to upsert points into '{}': {e}", self.collection))?;

        Ok(())
    }

    async fn search(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        score_threshold: f32,
    ) -> Result<Vec<RetrievedChunk>, String> {
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let response = self
            .client
            .query(
                QueryPointsBuilder::new(&self.collection)
                    .query(vector)
                    .limit(top_k as u64)
                    .score_threshold(score_threshold)
                    .with_payload(true),
            )
            .await
            .map_err(|e| format!("Failed to query Qdrant collection '{}': {e}", self.collection))?;

        Ok(response.result.into_iter().map(point_to_chunk).collect())
    }

    async fn delete_by_source(&self, source: &str) -> Result<(), String> {
        self.client
            .delete_points(
                DeletePointsBuilder::new(&self.collection)
                    .points(Filter::must([Condition::matches(
                        "source",
                        source.to_string(),
                    )]))
                    .wait(true),
            )
            .await
            .map_err(|e| {
                format!(
                    "Failed to delete source '{source}' from '{}': {e}",
                    self.collection
                )
            })?;

        Ok(())
    }
}

fn chunk_to_point(chunk: VectorChunk) -> PointStruct {
    let mut payload = Payload::new();
    for (k, v) in chunk.metadata {
        payload.insert(k, v);
    }
    payload.insert("text", chunk.text);
    payload.insert("source", chunk.source);

    PointStruct::new(chunk.id, chunk.vector, payload)
}

fn point_to_chunk(point: ScoredPoint) -> RetrievedChunk {
    let id = match &point.id {
        Some(pid) => match &pid.point_id_options {
            Some(PointIdOptions::Num(n)) => *n,
            Some(PointIdOptions::Uuid(s)) => s.parse::<u64>().unwrap_or(0),
            None => 0,
        },
        None => 0,
    };

    let text = point
        .get("text")
        .as_str()
        .cloned()
        .unwrap_or_default();
    let source = point
        .get("source")
        .as_str()
        .cloned()
        .unwrap_or_default();

    let mut metadata = HashMap::new();
    for (k, v) in point.payload {
        if k == "text" || k == "source" {
            continue;
        }
        if let Some(s) = v.as_str() {
            metadata.insert(k, s.clone());
        }
    }

    RetrievedChunk {
        id,
        score: point.score,
        text,
        source,
        metadata,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_vector_chunk_and_scored_point_roundtrip() {
        let mut meta = HashMap::new();
        meta.insert("conv_id".to_string(), "session-1".to_string());

        let chunk = VectorChunk {
            id: 42,
            vector: vec![0.1, 0.2, 0.3],
            text: "Rust ownership guarantees memory safety.".to_string(),
            source: "notes.md".to_string(),
            metadata: meta,
        };

        let point = chunk_to_point(chunk);
        assert_eq!(point.payload.get("text").and_then(|v| v.as_str()).map(String::as_str), Some("Rust ownership guarantees memory safety."));
        assert_eq!(point.payload.get("source").and_then(|v| v.as_str()).map(String::as_str), Some("notes.md"));
        assert_eq!(point.payload.get("conv_id").and_then(|v| v.as_str()).map(String::as_str), Some("session-1"));

        let scored = ScoredPoint {
            id: point.id,
            payload: point.payload,
            score: 0.91,
            ..Default::default()
        };

        let retrieved = point_to_chunk(scored);
        assert_eq!(retrieved.id, 42);
        assert!((retrieved.score - 0.91).abs() < 1e-6);
        assert_eq!(retrieved.text, "Rust ownership guarantees memory safety.");
        assert_eq!(retrieved.source, "notes.md");
        assert_eq!(retrieved.metadata.get("conv_id").map(String::as_str), Some("session-1"));
    }
}
