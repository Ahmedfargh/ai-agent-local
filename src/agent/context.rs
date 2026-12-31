use crate::agent::router::ToolRouter;
use crate::config::AgentSettings;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;

pub(super) fn embed_query_once<E, V>(
    rag: Option<&RagPipeline<E, V>>,
    rag_ready: bool,
    router: &ToolRouter,
    prompt: &str,
) -> Option<Vec<f32>>
where
    E: EmbeddingTrait + Sync + Send + 'static,
    V: VectorStore + Sync + Send + 'static,
{
    let rag = rag?;
    if rag_ready || !router.is_empty() {
        rag.embedder().embed_query(prompt).ok()
    } else {
        None
    }
}

#[allow(dead_code)]
pub(super) async fn retrieve_rag_context<E, V>(
    rag: Option<&RagPipeline<E, V>>,
    rag_ready: bool,
    settings: &AgentSettings,
    prompt: &str,
    query_vec: Option<&[f32]>,
) -> String
where
    E: EmbeddingTrait + Sync + Send + 'static,
    V: VectorStore + Sync + Send + 'static,
{
    let Some(rag) = rag else {
        return String::new();
    };
    if !rag_ready {
        return String::new();
    }
    let budget = settings.prompt.token_budget.rag_context;
    match query_vec {
        Some(vec) => rag
            .retrieve_context_with_vec(vec.to_vec(), budget)
            .await
            .unwrap_or_default(),
        None => rag.retrieve_context(prompt, budget).await.unwrap_or_default(),
    }
}

#[allow(dead_code)]
pub(super) fn select_active_tools(
    router: &ToolRouter,
    settings: &AgentSettings,
    prompt: &str,
    query_vec: Option<&[f32]>,
    top_k: usize,
) -> Vec<String> {
    match (query_vec, router.is_empty()) {
        (Some(vec), false) if settings.prompt.include_tool_schemas => {
            router.select(prompt, vec, top_k)
        }
        _ => Vec::new(),
    }
}
