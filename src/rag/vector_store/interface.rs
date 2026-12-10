use std::collections::HashMap;
use std::future::Future;

#[derive(Debug, Clone)]
pub struct VectorChunk {
    pub id: u64,
    pub vector: Vec<f32>,
    pub text: String,
    pub source: String,
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct RetrievedChunk {
    pub id: u64,
    pub score: f32,
    pub text: String,
    pub source: String,
    pub metadata: HashMap<String, String>,
}

pub trait VectorStore {
    fn ensure_collection(&self, vector_size: u64) -> impl Future<Output = Result<(), String>> + Send;

    fn upsert(&self, chunks: Vec<VectorChunk>) -> impl Future<Output = Result<(), String>> + Send;

    fn search(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        score_threshold: f32,
    ) -> impl Future<Output = Result<Vec<RetrievedChunk>, String>> + Send;

    fn delete_by_source(&self, source: &str) -> impl Future<Output = Result<(), String>> + Send;
}
