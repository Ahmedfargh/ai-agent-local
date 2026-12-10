pub trait EmbeddingTrait {
    fn embed_query(&self, query: &str) -> Result<Vec<f32>, String>;
    fn embed_document(&self, doc: &str) -> Result<Vec<f32>, String>;
}
