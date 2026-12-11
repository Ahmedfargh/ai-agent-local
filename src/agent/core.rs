use std::sync::Arc;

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

pub struct AgentCore<I, E, V> {
    engine: I,
    rag: Option<Arc<RagPipeline<E, V>>>,
    tools: ToolFactory,
    settings: AgentSettings,
    history: Vec<(TextMessageRole, String)>,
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
        Self {
            engine,
            rag,
            tools,
            settings,
            history: Vec::new(),
        }
    }

    pub async fn init(&mut self) -> Result<(), String> {
        self.engine.load_model().await?;
        if let Some(rag) = &self.rag {
            let _ = rag.init().await;
        }
        Ok(())
    }

    pub async fn run_streaming<F>(&mut self, prompt: &str, mut on_token: F) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.engine.load_model().await?;

        let rag_ctx = match &self.rag {
            Some(rag) if self.settings.memory.rag_enabled => rag
                .retrieve_context(prompt, self.settings.prompt.token_budget.rag_context)
                .await
                .unwrap_or_default(),
            _ => String::new(),
        };

        let system = self.build_system_prompt(&rag_ctx);
        let mut messages = self.history.clone();
        messages.push((TextMessageRole::User, prompt.to_string()));

        let mut answer = String::new();
        let mut last_plan_key = String::new();

        for step_idx in 0..self.settings.operations.max_plan_steps {
            let req = self.settings.build_chat_request(&system, &messages);
            let raw = self.stream_reply(req, &mut on_token).await?;

            match parse_output(&raw) {
                AgentOutput::Final(text) => {
                    answer = text;
                    break;
                }
                AgentOutput::Plan(steps) => {
                    let plan_key = format!("{steps:?}");
                    if plan_key == last_plan_key || step_idx + 1 == self.settings.operations.max_plan_steps {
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

                    let obs = self.run_steps(&steps).await;
                    messages.push((TextMessageRole::Assistant, raw));
                    messages.push((
                        TextMessageRole::User,
                        format!(
                            "Tool output:\n{obs}\nNow answer the user's question directly in plain text."
                        ),
                    ));
                }
            }
        }

        if answer.trim().is_empty() {
            answer = "(Model produced no final answer within max_output_tokens. Try increasing max_output_tokens or keeping thinking disabled.)".to_string();
            on_token(&answer);
        }

        self.history.push((TextMessageRole::User, prompt.to_string()));
        self.history.push((TextMessageRole::Assistant, answer.clone()));
        let max_msgs = self.settings.memory.recent_turns_window * 2;
        if max_msgs > 0 && self.history.len() > max_msgs {
            let drop_n = self.history.len() - max_msgs;
            self.history.drain(..drop_n);
        }

        Ok(answer)
    }

    fn build_system_prompt(&self, rag_ctx: &str) -> String {
        let mut out = self.settings.prompt.initial_prompt.clone();
        let schemas = self.tools.schemas();
        if self.settings.prompt.include_tool_schemas && !schemas.is_empty() {
            out.push_str("\n\nTools:\n");
            out.push_str(&schemas.join("\n"));
            out.push_str("\n\n");
            out.push_str(&self.settings.prompt.plan_format_instructions);
        }
        if !rag_ctx.is_empty() {
            out.push_str("\n\nContext:\n");
            out.push_str(rag_ctx);
        }
        out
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
                            if let Some(r) = reasoning_content.as_deref().filter(|s| !s.is_empty()) {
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
        let mut results = Vec::with_capacity(steps.len());
        for step in steps {
            let line = match self.tools.init_tool(&step.tool) {
                Some(tool) => {
                    let params = match &step.params {
                        serde_json::Value::String(s) => s.clone(),
                        serde_json::Value::Null => String::new(),
                        other => other.to_string(),
                    };
                    match tool.execute(&params).await {
                        Ok(res) => format!("[{}] {}", step.tool, res),
                        Err(err) => format!("[{} error] {}", step.tool, err),
                    }
                }
                None => format!("[{} error] unknown tool", step.tool),
            };
            results.push(line);
        }
        results.join("\n")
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
