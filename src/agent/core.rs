use std::ops::Deref;
use std::sync::Arc;

use futures_util::StreamExt;

use crate::agent::interface::{AgentInterface, AgentOutput, PlanStep};
use crate::agent::parser::{
    looks_like_failed_tool_call, looks_like_unexecuted_tool_intent, parse_output,
};
use crate::agent::prompt::{
    build_compact_system_prompt, build_followup_prompt, build_static_system_prompt,
    build_user_turn, trim_history_to_budget, truncate_chars,
};
use crate::agent::router::{ToolRouter, SEMANTIC_ROUTING_THRESHOLD, TOP_TOOLS_K};
use crate::agent::runner::{
    execute_tool_steps, extract_urls, push_unique_urls, references_prior_urls,
};
use crate::agent::thinking::{strip_think, ThinkFilter};
use crate::config::AgentSettings;
use crate::interference_engines::interfernce_interface::{
    ChatRole, InferenceRequest, InterfenceEngine, StreamDelta,
};
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::factory::ToolFactory;

pub struct AgentCore<I, E, V> {
    engine: I,
    rag: Option<Arc<RagPipeline<E, V>>>,
    tools: ToolFactory,
    router: ToolRouter,
    settings: AgentSettings,
    /// Precomputed, immutable across turns so KV prefix caching hits every time.
    static_system_prompt: String,
    history: Vec<(ChatRole, String)>,
    recent_urls: Vec<String>,
    initialized: bool,
    rag_ready: bool,
}

impl<I, E, V> AgentCore<I, E, V>
where
    I: InterfenceEngine<Error = String>,
    E: EmbeddingTrait+ std::marker::Sync+std::marker::Send + 'static,
    V: VectorStore+std::marker::Sync+std::marker::Send + 'static,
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
            router: ToolRouter::default(),
            settings,
            static_system_prompt,
            history: Vec::new(),
            recent_urls: Vec::new(),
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

        let entries = self.tools.tool_entries();
        if let Some(rag) = &self.rag {
            if entries.len() > SEMANTIC_ROUTING_THRESHOLD && self.router.is_empty() {
                match ToolRouter::build(rag.embedder(), &entries) {
                    Ok(router) => self.router = router,
                    Err(_) => {
                        self.static_system_prompt =
                            build_static_system_prompt(&self.settings, &self.tools);
                    }
                }
            }
        }

        // Pre-warm KV prefix cache for the static system prompt (1 token only).
        if self.settings.model.prefix_cache_n.is_some() {
            let mut warmup_req = self.settings.build_inference_request(
                &self.static_system_prompt,
                &[(ChatRole::User, ".".to_string())],
                self.settings.thinking.enabled,
            );
            warmup_req.max_output_tokens = 1;
            if let Ok(mut stream) = self.engine.infer(warmup_req).await {
                while stream.next().await.is_some() {}
            }
        }

        self.initialized = true;
        Ok(())
    }

    pub async fn run_streaming<F>(&mut self, prompt: &str, on_token: F) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.run_streaming_with_images(prompt, Vec::new(), on_token)
            .await
    }

    pub async fn run_streaming_with_images<F>(
        &mut self,
        prompt: &str,
        images: Vec<String>,
        mut on_token: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.init().await?;

        let query_vec = self.embed_query_once(prompt);
        let rag=self.rag.clone();
        let rag_read_clone=self.rag_ready.clone();
        let settings_clone=self.settings.clone();
        let query_vec_own=query_vec.clone();
        let prompt_own=prompt.to_string();
        let rag_future = tokio::spawn(async move {
            let Some(rag) = rag else {
                return String::new();
            };
            if !rag_read_clone {
                return String::new();
            }
            let rag_budget = settings_clone.prompt.token_budget.rag_context;
            match query_vec_own {
                Some(vec) => rag
                    .retrieve_context_with_vec(vec, rag_budget)
                    .await
                    .unwrap_or_default(),
                None => rag
                    .retrieve_context(&prompt_own, rag_budget)
                    .await
                    .unwrap_or_default(),
            }
        });
        
        let query_vec_own=query_vec.clone();
        let prompt_own=prompt.to_string();
        let router_clone=self.router.clone();
        let settings_clone: AgentSettings=self.settings.clone();
        let active_tools_features= tokio::spawn(async move{
             match (query_vec_own, router_clone.is_empty()) {
                (Some(query_vec_own), false) if settings_clone.prompt.include_tool_schemas => {
                    router_clone.select(prompt_own.as_str(), query_vec_own.deref(), TOP_TOOLS_K)
                }
                _ => Vec::new(),
            }
        });
        // let rag_ctx = rag_future.await.unwrap().await;

        let mut allowed_urls = self.recent_urls.clone();
        let prompt_urls = extract_urls(prompt);
        push_unique_urls(&mut allowed_urls, &prompt_urls, None);
        push_unique_urls(&mut self.recent_urls, &prompt_urls, Some(15));

        let visible_urls = if !self.recent_urls.is_empty() && references_prior_urls(prompt) {
            self.recent_urls.clone()
        } else {
            Vec::new()
        };

        let today = chrono::Local::now().format("%Y-%m-%d (%A)").to_string();
        let rag_ctx = rag_future.await.unwrap_or_default();
        let active_tools = active_tools_features.await.unwrap_or_default();
        let user_turn = build_user_turn(&today, &active_tools, &visible_urls, &rag_ctx, prompt);

        let max_obs_chars = self.settings.prompt.token_budget.user_and_observations * 4;
        let mut messages = trim_history_to_budget(&self.history, max_obs_chars);
        messages.push((ChatRole::User, user_turn));

        let mut answer = String::new();
        let mut last_plan_key = String::new();
        let mut parse_retries = 0usize;
        let max_retries = self.settings.prompt.parse_error_max_retries;
        let mut step_thinking =
            self.settings.thinking.enabled && self.tools.tool_entries().is_empty();

        for step_idx in 0..self.settings.operations.max_plan_steps {
            let sys_prompt = if step_idx == 0 && !images.is_empty() {
                "You are a helpful vision assistant. Answer the user's request directly based on the attached image(s)."
            } else if step_idx == 0 && is_conversational_question(prompt) {
                "You are rust-ai, a local Rust AI assistant with system diagnostics, web search/scraping, Qdrant RAG memory, file/git/code tools, and webcam/vision capabilities. Answer the user's question directly and concisely in plain text. Do NOT output JSON or call tools."
            } else {
                self.static_system_prompt.as_str()
            };
            let mut req = self.settings.build_inference_request(
                sys_prompt,
                &messages,
                step_thinking,
            );
            if step_idx == 0 && !images.is_empty() {
                req.images = images.clone();
            }
            let raw = self.stream_reply(req, &mut on_token).await?;
            step_thinking = self.settings.thinking.enabled;

            match parse_output(&raw) {
                AgentOutput::Final(text) => {
                    let clean_text = strip_think(&text);
                    let needs_retry = parse_retries < max_retries
                        && step_idx + 1 < self.settings.operations.max_plan_steps
                        && (looks_like_failed_tool_call(&raw)
                            || looks_like_unexecuted_tool_intent(&clean_text));
                    if needs_retry {
                        parse_retries += 1;
                        step_thinking = false;
                        messages.push((ChatRole::Assistant, raw));
                        messages.push((
                            ChatRole::User,
                            "Do NOT describe your plan in text or output broken JSON. If calling a tool, reply ONLY with valid JSON: {\"type\":\"plan\",\"steps\":[{\"tool\":\"<name>\",\"params\":{...}}]}. Otherwise give the direct final answer.".to_string(),
                        ));
                        continue;
                    }
                    answer = clean_text;
                    break;
                }
                AgentOutput::Plan(steps) => {
                    let plan_key = format!("{steps:?}");
                    if plan_key == last_plan_key
                        && step_idx + 1 < self.settings.operations.max_plan_steps
                    {
                        step_thinking = false;
                        messages.push((ChatRole::Assistant, raw));
                        messages.push((
                            ChatRole::User,
                            "Do NOT repeat the exact same tool call. If the page needs JavaScript, call browser_tool(action=\"dom\", url=...) instead, try a different URL from web_search, or answer in plain text summarizing what you already found and why anything is missing.".to_string(),
                        ));
                        continue;
                    }
                    if step_idx + 1 == self.settings.operations.max_plan_steps {
                        messages.push((ChatRole::Assistant, raw));
                        messages.push((
                            ChatRole::User,
                            "No more tool calls allowed. Summarize what the previous tool outputs actually contained and explain clearly if any details were unavailable. Reply ONLY in plain text (no JSON).".to_string(),
                        ));
                        let final_req = self.settings.build_inference_request(
                            &self.static_system_prompt,
                            &messages,
                            false,
                        );
                        answer = strip_think(&self.stream_reply(final_req, &mut on_token).await?);
                        break;
                    }
                    last_plan_key = plan_key;

                    let names: Vec<&str> = steps.iter().map(|s| s.tool.as_str()).collect();
                    eprintln!("\n[calling tool: {}]", names.join(", "));

                    let step_res = execute_tool_steps(
                        &self.tools,
                        &steps,
                        Some(&allowed_urls),
                        self.settings.operations.tool_timeout_secs,
                        &self.settings.memory.history_dir,
                    )
                    .await;

                    let found_urls = extract_urls(&step_res.observation);
                    push_unique_urls(&mut allowed_urls, &found_urls, None);
                    push_unique_urls(&mut self.recent_urls, &found_urls, Some(15));

                    let obs = truncate_chars(&step_res.observation, max_obs_chars);
                    let has_more_steps = step_idx + 2 < self.settings.operations.max_plan_steps;
                    if !has_more_steps {
                        step_thinking = false;
                    }
                    let followup = build_followup_prompt(
                        &obs,
                        step_res.used_web_search,
                        step_res.has_scraped_page,
                        has_more_steps,
                    );
                    messages.push((ChatRole::Assistant, raw));
                    messages.push((ChatRole::User, followup));
                }
            }
        }

        if answer.trim().is_empty() && self.settings.thinking.enabled {
            messages.push((
                ChatRole::User,
                "Reply immediately with your concise final answer or JSON tool plan without thinking.".to_string(),
            ));
            let recovery_req = self.settings.build_inference_request(
                &self.static_system_prompt,
                &messages,
                false,
            );
            let recovered = self.stream_reply(recovery_req, &mut on_token).await?;
            answer = match parse_output(&recovered) {
                AgentOutput::Final(t) => strip_think(&t),
                AgentOutput::Plan(_) => strip_think(&recovered),
            };
        }

        if answer.trim().is_empty() {
            answer = "(Model produced no final answer within max_output_tokens. Try increasing max_output_tokens.)".to_string();
            on_token(&answer);
        }

        self.push_history(prompt, &answer);
        Ok(answer)
    }

    fn embed_query_once(&self, prompt: &str) -> Option<Vec<f32>> {
        let rag = self.rag.as_ref()?;
        if self.rag_ready || !self.router.is_empty() {
            rag.embedder().embed_query(prompt).ok()
        } else {
            None
        }
    }

    async fn retrieve_rag_context(&self, prompt: &str, query_vec: Option<&[f32]>) -> String {
        let Some(rag) = &self.rag else {
            return String::new();
        };
        if !self.rag_ready {
            return String::new();
        }
        let budget = self.settings.prompt.token_budget.rag_context;
        match query_vec {
            Some(vec) => rag
                .retrieve_context_with_vec(vec.to_vec(), budget)
                .await
                .unwrap_or_default(),
            None => rag.retrieve_context(prompt, budget).await.unwrap_or_default(),
        }
    }

    fn select_active_tools(&self, prompt: &str, query_vec: Option<&[f32]>) -> Vec<String> {
        match (query_vec, self.router.is_empty()) {
            (Some(vec), false) if self.settings.prompt.include_tool_schemas => {
                self.router.select(prompt, vec, TOP_TOOLS_K)
            }
            _ => Vec::new(),
        }
    }

    fn push_history(&mut self, prompt: &str, answer: &str) {
        self.history.push((ChatRole::User, prompt.to_string()));
        self.history.push((ChatRole::Assistant, answer.to_string()));
        let max_msgs = self.settings.memory.recent_turns_window * 2;
        if max_msgs > 0 && self.history.len() > max_msgs {
            let drop_n = self.history.len() - max_msgs;
            self.history.drain(..drop_n);
        }
    }

    async fn stream_reply<F>(
        &self,
        req: InferenceRequest,
        on_token: &mut F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        let mut stream = self.engine.infer(req).await?;
        let mut full = String::new();
        let mut think_filter = ThinkFilter::default();
        let mut announced_think = false;
        let stream_reasoning = self.settings.thinking.stream_reasoning;

        while let Some(item) = stream.next().await {
            let StreamDelta {
                content,
                reasoning_content,
            } = item?;

            if let Some(r) = reasoning_content.as_deref().filter(|s| !s.is_empty()) {
                if stream_reasoning {
                    on_token(r);
                } else if !announced_think {
                    announced_think = true;
                    eprintln!("[thinking...]");
                }
            }
            if let Some(c) = content.as_deref().filter(|s| !s.is_empty()) {
                full.push_str(c);
                if stream_reasoning {
                    on_token(c);
                } else {
                    let (visible, entered_think) = think_filter.push(c);
                    if entered_think && !announced_think {
                        announced_think = true;
                        eprintln!("[thinking...]");
                    }
                    if !visible.is_empty() {
                        on_token(&visible);
                    }
                }
            }
        }

        if !stream_reasoning {
            let tail = think_filter.flush();
            if !tail.is_empty() {
                on_token(&tail);
            }
        }

        Ok(full)
    }
}

impl<I, E, V> AgentInterface for AgentCore<I, E, V>
where
    I: InterfenceEngine<Error = String> + Send + Sync +'static,
    E: EmbeddingTrait + Send + Sync+'static,
    V: VectorStore + Send + Sync+'static,
{
    async fn process_input(&mut self, prompt: &str) -> Result<String, String> {
        self.run_streaming(prompt, |_| {}).await
    }

    async fn execute_plans(&self, steps: &[PlanStep]) -> String {
        execute_tool_steps(
            &self.tools,
            steps,
            None,
            self.settings.operations.tool_timeout_secs,
            &self.settings.memory.history_dir,
        )
        .await
        .observation
    }
}

fn is_conversational_question(prompt: &str) -> bool {
    let lower = prompt.trim().to_ascii_lowercase();
    let short_greetings = ["hi", "hello", "hey", "yo", "salam", "marhaba"];
    if short_greetings.contains(&lower.trim_end_matches(&['!', '?', '.'][..])) {
        return true;
    }
    let meta_phrases = [
        "how can you help",
        "what can you do",
        "who are you",
        "what are you",
        "help me",
    ];
    lower.split_whitespace().count() <= 10
        && meta_phrases.iter().any(|p| lower.contains(p))
}
