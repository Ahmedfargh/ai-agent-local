use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use futures_util::StreamExt;
use mistralrs::{ChatCompletionChunkResponse, ChunkChoice, Delta, Response, TextMessageRole};
use serde::Deserialize;

use crate::agent::interface::{AgentInterface, AgentOutput, PlanStep};
use crate::config::AgentSettings;
use crate::interference_engines::interfernce_interface::InterfenceEngine;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::factory::ToolFactory;

const SEMANTIC_ROUTING_THRESHOLD: usize = 8;
const TOP_TOOLS_K: usize = 6;

struct ToolEmbedding {
    name: String,
    schema: String,
    vector: Vec<f32>,
}

pub struct AgentCore<I, E, V> {
    engine: I,
    rag: Option<Arc<RagPipeline<E, V>>>,
    tools: ToolFactory,
    settings: AgentSettings,
    /// Precomputed, immutable across turns so `mistralrs` KV prefix caching hits every time.
    static_system_prompt: String,
    tool_embeddings: Vec<ToolEmbedding>,
    history: Vec<(TextMessageRole, String)>,
    initialized: bool,
    rag_ready: bool,
}

impl<I, E, V> AgentCore<I, E, V>
where
    I: InterfenceEngine<Error = String>,
    E: EmbeddingTrait,
    V: VectorStore,
{
    pub fn new(
        engine: I,
        rag: Option<Arc<RagPipeline<E, V>>>,
        tools: ToolFactory,
        settings: AgentSettings,
    ) -> Self {
        let compact_sys = rag.is_some() && tools.tool_entries().len() > SEMANTIC_ROUTING_THRESHOLD;
        let static_system_prompt = if compact_sys {
            build_compact_system_prompt(&settings, &tools)
        } else {
            build_static_system_prompt(&settings, &tools)
        };
        Self {
            engine,
            rag,
            tools,
            settings,
            static_system_prompt,
            tool_embeddings: Vec::new(),
            history: Vec::new(),
            initialized: false,
            rag_ready: false,
        }
    }

    pub async fn init(&mut self) -> Result<(), String> {
        if self.initialized {
            return Ok(());
        }

        self.engine.load_model().await?;
        self.rag_ready = match &self.rag {
            Some(rag) if self.settings.memory.rag_enabled => rag.init().await.is_ok(),
            _ => false,
        };

        // Precompute local tool embeddings once so every turn only injects top-K schemas.
        let entries = self.tools.tool_entries();
        if let Some(rag) = &self.rag {
            if entries.len() > SEMANTIC_ROUTING_THRESHOLD && self.tool_embeddings.is_empty() {
                let mut embedded = Vec::with_capacity(entries.len());
                let mut ok = true;
                for (name, schema) in &entries {
                    match rag.embedder().embed_document(&format!("{name}: {schema}")) {
                        Ok(vector) => embedded.push(ToolEmbedding {
                            name: name.clone(),
                            schema: schema.clone(),
                            vector,
                        }),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    self.tool_embeddings = embedded;
                } else {
                    self.static_system_prompt =
                        build_static_system_prompt(&self.settings, &self.tools);
                }
            }
        }

        // Pre-warm KV prefix cache for the static system prompt (1 token only).
        if self.settings.model.prefix_cache_n.is_some() {
            let warmup_req = self
                .settings
                .build_chat_request(
                    &self.static_system_prompt,
                    &[(TextMessageRole::User, ".".to_string())],
                )
                .set_sampler_max_len(1);
            if let Ok(mut stream) = self.engine.infer(warmup_req).await {
                while stream.next().await.is_some() {}
            }
        }

        self.initialized = true;
        Ok(())
    }

    pub async fn run_streaming<F>(&mut self, prompt: &str, mut on_token: F) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.init().await?;

        // Single ONNX embedding pass per prompt, reused for both tool routing and Qdrant RAG.
        let query_vec = if let Some(rag) = &self.rag {
            if self.rag_ready || !self.tool_embeddings.is_empty() {
                rag.embedder().embed_query(prompt).ok()
            } else {
                None
            }
        } else {
            None
        };

        let rag_ctx = match (&self.rag, &query_vec) {
            (Some(rag), Some(vec)) if self.rag_ready => rag
                .retrieve_context_with_vec(vec.clone(), self.settings.prompt.token_budget.rag_context)
                .await
                .unwrap_or_default(),
            (Some(rag), None) if self.rag_ready => rag
                .retrieve_context(prompt, self.settings.prompt.token_budget.rag_context)
                .await
                .unwrap_or_default(),
            _ => String::new(),
        };

        let active_tools_block = match (&query_vec, self.tool_embeddings.is_empty()) {
            (Some(vec), false) if self.settings.prompt.include_tool_schemas => {
                let selected = select_top_tools(&self.tool_embeddings, prompt, vec, TOP_TOOLS_K);
                if selected.is_empty() {
                    String::new()
                } else {
                    format!("Relevant tools:\n{}\n\n", selected.join("\n"))
                }
            }
            _ => String::new(),
        };

        let today = chrono::Local::now().format("%Y-%m-%d (%A)").to_string();
        let user_turn = match (active_tools_block.is_empty(), rag_ctx.trim().is_empty()) {
            (true, true) => format!("Today: {today}\n{prompt}"),
            (false, true) => format!("Today: {today}\n{active_tools_block}{prompt}"),
            (true, false) => format!("Today: {today}\nContext:\n{rag_ctx}\n\nQuestion: {prompt}"),
            (false, false) => format!("Today: {today}\n{active_tools_block}Context:\n{rag_ctx}\n\nQuestion: {prompt}"),
        };

        let max_obs_chars = self.settings.prompt.token_budget.user_and_observations * 4;
        let mut messages = trim_history_to_budget(&self.history, max_obs_chars);
        messages.push((TextMessageRole::User, user_turn));

        let mut answer = String::new();
        let mut last_plan_key = String::new();

        for step_idx in 0..self.settings.operations.max_plan_steps {
            let req = self
                .settings
                .build_chat_request(&self.static_system_prompt, &messages);
            let raw = self.stream_reply(req, &mut on_token).await?;

            match parse_output(&raw) {
                AgentOutput::Final(text) => {
                    answer = text;
                    break;
                }
                AgentOutput::Plan(steps) => {
                    let plan_key = format!("{steps:?}");
                    if plan_key == last_plan_key
                        || step_idx + 1 == self.settings.operations.max_plan_steps
                    {
                        answer = if raw.trim().is_empty() {
                            "Stopped tool loop: no final answer produced.".to_string()
                        } else {
                            raw.trim().to_string()
                        };
                        break;
                    }
                    last_plan_key = plan_key;

                    let names: Vec<&str> = steps.iter().map(|s| s.tool.as_str()).collect();
                    eprintln!("\n[calling tool: {}]", names.join(", "));

                    let obs = truncate_chars(&self.run_steps(&steps).await, max_obs_chars);
                    let followup_prompt = if step_idx + 2 < self.settings.operations.max_plan_steps {
                        format!(
                            "Tool output:\n{obs}\n\nIf you already have the exact facts/results asked by the user, reply concisely in plain text. If you only got URLs or need details from a page (e.g. call scraper or browser_tool on a returned URL), reply ONLY with the next JSON tool plan."
                        )
                    } else {
                        format!(
                            "Tool output:\n{obs}\n\nAnswer the user concisely in plain text using ONLY the facts above."
                        )
                    };
                    messages.push((TextMessageRole::Assistant, raw));
                    messages.push((TextMessageRole::User, followup_prompt));
                }
            }
        }

        if answer.trim().is_empty() {
            answer = "(Model produced no final answer within max_output_tokens. Try increasing max_output_tokens.)".to_string();
            on_token(&answer);
        }

        // Store the clean user prompt (not the expanded RAG context) in rolling history.
        self.history.push((TextMessageRole::User, prompt.to_string()));
        self.history.push((TextMessageRole::Assistant, answer.clone()));
        let max_msgs = self.settings.memory.recent_turns_window * 2;
        if max_msgs > 0 && self.history.len() > max_msgs {
            let drop_n = self.history.len() - max_msgs;
            self.history.drain(..drop_n);
        }

        Ok(answer)
    }

    async fn stream_reply<F>(
        &self,
        req: mistralrs::RequestBuilder,
        on_token: &mut F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        let mut stream = self.engine.infer(req).await?;
        let mut full = String::new();

        while let Some(chunk) = stream.next().await {
            match chunk {
                Response::Chunk(ChatCompletionChunkResponse { choices, .. }) => {
                    if let Some(ChunkChoice {
                        delta:
                            Delta {
                                content,
                                reasoning_content,
                                ..
                            },
                        ..
                    }) = choices.first()
                    {
                        if self.settings.thinking.stream_reasoning {
                            if let Some(r) = reasoning_content.as_deref().filter(|s| !s.is_empty())
                            {
                                on_token(r);
                            }
                        }
                        if let Some(c) = content.as_deref().filter(|s| !s.is_empty()) {
                            full.push_str(c);
                            on_token(c);
                        }
                    }
                }
                Response::InternalError(e) => return Err(format!("Internal error: {e}")),
                Response::ValidationError(e) => return Err(format!("Validation error: {e}")),
                Response::ModelError(m, _) => return Err(format!("Model error: {m}")),
                _ => {}
            }
        }

        Ok(full)
    }

    async fn run_steps(&self, steps: &[PlanStep]) -> String {
        let timeout = Duration::from_secs(self.settings.operations.tool_timeout_secs.max(1));
        let futures = steps.iter().map(|step| {
            let tool_opt = self.tools.init_tool(&step.tool);
            let tool_name = step.tool.clone();
            let params = match &step.params {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null => String::new(),
                other => other.to_string(),
            };
            async move {
                match tool_opt {
                    Some(tool) => match tokio::time::timeout(timeout, tool.execute(&params)).await {
                        Ok(Ok(res)) => format!("[{tool_name}] {res}"),
                        Ok(Err(err)) => format!("[{tool_name} error] {err}"),
                        Err(_) => format!(
                            "[{tool_name} error] timed out after {}s",
                            timeout.as_secs()
                        ),
                    },
                    None => format!("[{tool_name} error] unknown tool"),
                }
            }
        });
        join_all(futures).await.join("\n")
    }
}

impl<I, E, V> AgentInterface for AgentCore<I, E, V>
where
    I: InterfenceEngine<Error = String> + Send + Sync,
    E: EmbeddingTrait + Send + Sync,
    V: VectorStore + Send + Sync,
{
    async fn process_input(&mut self, prompt: &str) -> Result<String, String> {
        self.run_streaming(prompt, |_| {}).await
    }

    async fn execute_plans(&self, steps: &[PlanStep]) -> String {
        self.run_steps(steps).await
    }
}

fn build_static_system_prompt(settings: &AgentSettings, tools: &ToolFactory) -> String {
    let mut out = settings.resolve_system_prompt();
    let schemas = tools.schemas();
    if settings.prompt.include_tool_schemas && !schemas.is_empty() {
        out.push_str("\n\n## Available Tools\n");
        out.push_str(&schemas.join("\n"));
        out.push_str("\n\n");
        out.push_str(&settings.prompt.plan_format_instructions);
    }
    let max_chars = settings.prompt.token_budget.system_and_tools * 4;
    truncate_chars(&out, max_chars)
}

fn build_compact_system_prompt(settings: &AgentSettings, tools: &ToolFactory) -> String {
    let mut out = settings.resolve_system_prompt();
    let names: Vec<String> = tools.tool_entries().into_iter().map(|(n, _)| n).collect();
    if settings.prompt.include_tool_schemas && !names.is_empty() {
        out.push_str("\n\n## Available Tools\n");
        out.push_str(&names.join(", "));
        out.push_str("\n\n");
        out.push_str(&settings.prompt.plan_format_instructions);
    }
    let max_chars = settings.prompt.token_budget.system_and_tools * 4;
    truncate_chars(&out, max_chars)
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

fn select_top_tools(
    entries: &[ToolEmbedding],
    prompt: &str,
    query_vec: &[f32],
    k: usize,
) -> Vec<String> {
    let prompt_lower = prompt.to_ascii_lowercase();
    let mut scored: Vec<(bool, f32, &str)> = entries
        .iter()
        .map(|e| {
            let explicit = prompt_lower.contains(&e.name.to_ascii_lowercase());
            let sim = cosine_sim(query_vec, &e.vector);
            (explicit, sim, e.schema.as_str())
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut selected: Vec<String> = scored
        .into_iter()
        .take(k)
        .map(|(_, _, s)| s.to_string())
        .collect();

    // Always pair `web_search` with `scraper` so the model can follow returned URLs.
    if selected.iter().any(|s| s.starts_with("web_search("))
        && !selected.iter().any(|s| s.starts_with("scraper("))
    {
        if let Some(scraper) = entries.iter().find(|e| e.name == "scraper") {
            selected.push(scraper.schema.clone());
        }
    }

    selected
}

fn trim_history_to_budget(
    history: &[(TextMessageRole, String)],
    max_chars: usize,
) -> Vec<(TextMessageRole, String)> {
    let mut kept = Vec::new();
    let mut used = 0;

    for (role, text) in history.iter().rev() {
        let len = text.chars().count();
        if used + len > max_chars {
            break;
        }
        used += len;
        kept.push((role.clone(), text.clone()));
    }

    kept.reverse();
    kept
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    text.chars().take(max_chars).collect()
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum RawJson {
    Plan { steps: Vec<PlanStep> },
    Final { answer: String },
}

fn parse_output(raw: &str) -> AgentOutput {
    let trimmed = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let candidate = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end > start => &trimmed[start..=end],
        _ => trimmed,
    };

    match serde_json::from_str::<RawJson>(candidate) {
        Ok(RawJson::Plan { steps }) if !steps.is_empty() => AgentOutput::Plan(steps),
        Ok(RawJson::Final { answer }) => AgentOutput::Final(answer),
        _ => AgentOutput::Final(raw.trim().to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_system_prompt_respects_budget() {
        let settings = AgentSettings::load_default().expect("load settings");
        let tools = ToolFactory::from_settings::<
            crate::rag::embedding::onnex_embedding::onnex_embedding::NomicOnnxEmbedder,
            crate::rag::vector_store::qdrant_db::vector_store::QdrantStore,
        >(&settings, None);
        let sys = build_static_system_prompt(&settings, &tools);
        assert!(sys.chars().count() <= settings.prompt.token_budget.system_and_tools * 4);
        assert!(sys.contains("device_info"));
    }

    #[test]
    fn trims_oldest_history_beyond_char_budget() {
        let history = vec![
            (TextMessageRole::User, "a".repeat(20)),
            (TextMessageRole::Assistant, "b".repeat(20)),
            (TextMessageRole::User, "c".repeat(10)),
        ];
        let trimmed = trim_history_to_budget(&history, 30);
        assert_eq!(trimmed.len(), 2);
        assert_eq!(trimmed[0].1, "b".repeat(20));
        assert_eq!(trimmed[1].1, "c".repeat(10));
    }

    #[test]
    fn semantic_tool_selection_prioritizes_explicit_and_similar_tools() {
        let entries = vec![
            ToolEmbedding {
                name: "git_tool".into(),
                schema: "git_tool(...)".into(),
                vector: vec![1.0, 0.0, 0.0],
            },
            ToolEmbedding {
                name: "net_diag".into(),
                schema: "net_diag(...)".into(),
                vector: vec![0.0, 1.0, 0.0],
            },
            ToolEmbedding {
                name: "pdf_reader".into(),
                schema: "pdf_reader(...)".into(),
                vector: vec![0.0, 0.0, 1.0],
            },
        ];
        let selected = select_top_tools(&entries, "please run pdf_reader on this", &[1.0, 0.0, 0.0], 2);
        assert_eq!(selected, vec!["pdf_reader(...)", "git_tool(...)"]);
    }
}
