use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
use crate::tools::shared::log_tool_execution;

const SEMANTIC_ROUTING_THRESHOLD: usize = 8;
const TOP_TOOLS_K: usize = 6;

struct ToolEmbedding {
    name: String,
    schema: String,
    keywords: &'static str,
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
    recent_urls: Vec<String>,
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

        // Precompute local tool embeddings once so every turn only injects top-K schemas.
        let entries = self.tools.tool_entries();
        if let Some(rag) = &self.rag {
            if entries.len() > SEMANTIC_ROUTING_THRESHOLD && self.tool_embeddings.is_empty() {
                let mut embedded = Vec::with_capacity(entries.len());
                let mut ok = true;
                for (name, schema) in &entries {
                    let keywords = tool_keywords(name);
                    let doc = if keywords.is_empty() {
                        format!("{name}: {schema}")
                    } else {
                        format!("{name}: {schema} | keywords: {keywords}")
                    };
                    match rag.embedder().embed_document(&doc) {
                        Ok(vector) => embedded.push(ToolEmbedding {
                            name: name.clone(),
                            schema: schema.clone(),
                            keywords,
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

        let mut allowed_urls = self.recent_urls.clone();
        for u in extract_urls(prompt) {
            if !allowed_urls.contains(&u) {
                allowed_urls.push(u.clone());
            }
            if !self.recent_urls.contains(&u) {
                self.recent_urls.push(u);
            }
        }
        let recent_urls_block = if !self.recent_urls.is_empty() && references_prior_urls(prompt) {
            let list: Vec<String> = self
                .recent_urls
                .iter()
                .take(8)
                .map(|u| format!("- {u}"))
                .collect();
            format!("Recent URLs from previous search:\n{}\n\n", list.join("\n"))
        } else {
            String::new()
        };

        let today = chrono::Local::now().format("%Y-%m-%d (%A)").to_string();
        let user_turn = match (active_tools_block.is_empty(), rag_ctx.trim().is_empty()) {
            (true, true) => format!("Today: {today}\n{recent_urls_block}{prompt}"),
            (false, true) => format!("Today: {today}\n{active_tools_block}{recent_urls_block}{prompt}"),
            (true, false) => format!("Today: {today}\n{recent_urls_block}Context:\n{rag_ctx}\n\nQuestion: {prompt}"),
            (false, false) => format!("Today: {today}\n{active_tools_block}{recent_urls_block}Context:\n{rag_ctx}\n\nQuestion: {prompt}"),
        };

        let max_obs_chars = self.settings.prompt.token_budget.user_and_observations * 4;
        let mut messages = trim_history_to_budget(&self.history, max_obs_chars);
        messages.push((TextMessageRole::User, user_turn));

        let mut answer = String::new();
        let mut last_plan_key = String::new();
        let mut parse_retries = 0usize;
        let max_retries = self.settings.prompt.parse_error_max_retries;
        // Keep step-0 tool selection fast on CPU; engage full thinking after tool outputs arrive.
        let mut step_thinking =
            self.settings.thinking.enabled && self.tools.tool_entries().is_empty();

        for step_idx in 0..self.settings.operations.max_plan_steps {
            let req = self
                .settings
                .build_chat_request(&self.static_system_prompt, &messages)
                .enable_thinking(step_thinking);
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
                        messages.push((TextMessageRole::Assistant, raw));
                        messages.push((
                            TextMessageRole::User,
                            "Do NOT describe your plan in text or output broken JSON. If calling a tool, reply ONLY with valid JSON: {\"type\":\"plan\",\"steps\":[{\"tool\":\"<name>\",\"params\":{...}}]}. Otherwise give the direct final answer.".to_string(),
                        ));
                        continue;
                    }
                    answer = clean_text;
                    break;
                }
                AgentOutput::Plan(steps) => {
                    let plan_key = format!("{steps:?}");
                    if plan_key == last_plan_key && step_idx + 1 < self.settings.operations.max_plan_steps
                    {
                        step_thinking = false;
                        messages.push((TextMessageRole::Assistant, raw));
                        messages.push((
                            TextMessageRole::User,
                            "Do NOT repeat the exact same tool call. If the page needs JavaScript, call browser_tool(action=\"dom\", url=...) instead, try a different URL from web_search, or answer in plain text summarizing what you already found and why anything is missing.".to_string(),
                        ));
                        continue;
                    }
                    if step_idx + 1 == self.settings.operations.max_plan_steps {
                        messages.push((TextMessageRole::Assistant, raw));
                        messages.push((
                            TextMessageRole::User,
                            "No more tool calls allowed. Summarize what the previous tool outputs actually contained and explain clearly if any details were unavailable. Reply ONLY in plain text (no JSON).".to_string(),
                        ));
                        let final_req = self
                            .settings
                            .build_chat_request(&self.static_system_prompt, &messages)
                            .enable_thinking(false);
                        let synth = self.stream_reply(final_req, &mut on_token).await?;
                        answer = strip_think(&synth);
                        break;
                    }
                    last_plan_key = plan_key;

                    let names: Vec<&str> = steps.iter().map(|s| s.tool.as_str()).collect();
                    eprintln!("\n[calling tool: {}]", names.join(", "));

                    let raw_obs = self.run_steps_checked(&steps, Some(&allowed_urls)).await;
                    for u in extract_urls(&raw_obs) {
                        if !allowed_urls.contains(&u) {
                            allowed_urls.push(u.clone());
                        }
                        if !self.recent_urls.contains(&u) {
                            self.recent_urls.push(u);
                        }
                    }
                    if self.recent_urls.len() > 15 {
                        let drop_n = self.recent_urls.len() - 15;
                        self.recent_urls.drain(..drop_n);
                    }

                    let obs = truncate_chars(&raw_obs, max_obs_chars);
                    let used_web_search = steps
                        .iter()
                        .any(|s| s.tool.eq_ignore_ascii_case("web_search"));
                    let has_scraped_page = steps.iter().any(|s| {
                        let n = s.tool.to_ascii_lowercase();
                        (n == "scraper" || n == "web_scraper" || n == "browser_tool")
                            && !raw_obs.contains("skipped]")
                            && !raw_obs.contains("error]")
                    });

                    let followup_prompt = if step_idx + 2 < self.settings.operations.max_plan_steps {
                        if used_web_search && !has_scraped_page {
                            format!(
                                "Tool output:\n{obs}\n\nweb_search returned URLs and snippets. Do NOT stop or summarize search links yet — pick 1-2 exact URLs from above and call scraper on them now with JSON: {{\"type\":\"plan\",\"steps\":[{{\"tool\":\"scraper\",\"params\":{{\"url\":\"<exact URL>\"}}}}]}}"
                            )
                        } else {
                            format!(
                                "Tool output:\n{obs}\n\nInspect the output carefully. If it contains real content/items/facts answering the user, summarize what is inside clearly in plain text (do NOT say content is missing if items are listed above). Only output another JSON tool plan if you need details from another URL."
                            )
                        }
                    } else {
                        step_thinking = false;
                        format!(
                            "Tool output:\n{obs}\n\nSummarize what is inside the tool output above in plain text, reasoning strictly from the actual retrieved content. If details were unavailable or failed, state the exact reason without guessing."
                        )
                    };
                    messages.push((TextMessageRole::Assistant, raw));
                    messages.push((TextMessageRole::User, followup_prompt));
                }
            }
        }

        // If thinking consumed all output tokens before producing a visible answer, recover fast without thinking.
        if answer.trim().is_empty() && self.settings.thinking.enabled {
            messages.push((
                TextMessageRole::User,
                "Reply immediately with your concise final answer or JSON tool plan without thinking.".to_string(),
            ));
            let recovery_req = self
                .settings
                .build_chat_request(&self.static_system_prompt, &messages)
                .enable_thinking(false);
            let recovered = self.stream_reply(recovery_req, &mut on_token).await?;
            match parse_output(&recovered) {
                AgentOutput::Final(t) => answer = strip_think(&t),
                AgentOutput::Plan(_) => answer = strip_think(&recovered),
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
        let mut think_filter = ThinkFilter::default();
        let mut announced_think = false;
        let stream_reasoning = self.settings.thinking.stream_reasoning;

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
                }
                Response::InternalError(e) => return Err(format!("Internal error: {e}")),
                Response::ValidationError(e) => return Err(format!("Validation error: {e}")),
                Response::ModelError(m, _) => return Err(format!("Model error: {m}")),
                _ => {}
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

    async fn run_steps(&self, steps: &[PlanStep]) -> String {
        self.run_steps_checked(steps, None).await
    }

    async fn run_steps_checked(&self, steps: &[PlanStep], allowed_urls: Option<&[String]>) -> String {
        let timeout = Duration::from_secs(self.settings.operations.tool_timeout_secs.max(1));
        let log_dir = tool_log_dir(&self.settings.memory.history_dir);
        let futures = steps.iter().map(|step| {
            let tool_opt = self.tools.init_tool(&step.tool);
            let tool_name = step.tool.clone();
            let params = match &step.params {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null => String::new(),
                other => other.to_string(),
            };
            let unverified_url = check_unverified_url(&tool_name, &step.params, allowed_urls);
            let step_log_dir = log_dir.clone();
            async move {
                let started = Instant::now();
                if let Some(bad_url) = unverified_url {
                    let msg = format!(
                        "[{tool_name} skipped] URL '{bad_url}' was not returned by web_search or provided by the user. Wait for web_search results and use an exact returned URL."
                    );
                    log_tool_execution(
                        step_log_dir,
                        tool_name,
                        "SKIPPED",
                        started.elapsed().as_millis(),
                        params,
                        msg.clone(),
                    )
                    .await;
                    return msg;
                }
                match tool_opt {
                    Some(tool) => {
                        let schema = tool.schema();
                        let (status, raw_log, obs_line) =
                            match tokio::time::timeout(timeout, tool.execute(&params)).await {
                                Ok(Ok(res)) => ("OK", res.clone(), format!("[{tool_name}] {res}")),
                                Ok(Err(err)) => (
                                    "ERROR",
                                    err.clone(),
                                    format!("[{tool_name} error] {err}\nExpected schema: {schema}"),
                                ),
                                Err(_) => {
                                    let msg = format!("timed out after {}s", timeout.as_secs());
                                    ("TIMEOUT", msg.clone(), format!("[{tool_name} error] {msg}"))
                                }
                            };
                        log_tool_execution(
                            step_log_dir,
                            tool.name().to_string(),
                            status,
                            started.elapsed().as_millis(),
                            params,
                            raw_log,
                        )
                        .await;
                        obs_line
                    }
                    None => {
                        let msg = format!("[{tool_name} error] unknown tool");
                        log_tool_execution(
                            step_log_dir,
                            tool_name,
                            "UNKNOWN",
                            started.elapsed().as_millis(),
                            params,
                            msg.clone(),
                        )
                        .await;
                        msg
                    }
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

fn tool_keywords(name: &str) -> &'static str {
    match name {
        "web_search" => "search google bing duckduckgo online internet news scores fixtures results latest live weather price match game",
        "scraper" => "fetch scrape webpage html url link website read article page",
        "browser_tool" => "browser chrome chromium javascript dom click type render interactive page",
        "http_request" => "http https api rest json endpoint post put delete get",
        "datetime_calc" => "date time clock today utc local calculate math arithmetic equation sqrt add multiply percentage days diff",
        "pdf_reader" => "pdf document ebook paper extract pages text metadata",
        "package_tool" => "pacman apt dpkg package installed orphans aur cache update",
        "cargo_tool" => "rust cargo build check test clippy fmt compile lint",
        "process_tool" => "process pid ps memory rss systemd service unit journalctl logs",
        "archive_tool" => "zip unzip tar gzip extract compress archive unpack bundle",
        "todo_tool" => "todo task reminder checklist sqlite key value note store",
        "notify_tool" => "notify notification alert popup desktop message",
        "net_diag" => "network wifi dns port ping latency ip address connection internet",
        "device_info" => "system os laptop hardware cpu ram memory disk gpu temperature sensors",
        "device_diagnose" => "diagnose health slow full space storage battery failed services error logs open ports",
        "device_explorer" => "file directory folder ls stat read cat find path",
        "file_editor" => "edit write patch create modify save code file",
        "code_search" => "search code grep rg regex find symbol function",
        "git_tool" => "git status diff log commit branch repo",
        "clipboard_tool" => "clipboard copy paste text",
        "command_tools" => "shell command run terminal cli",
        "rag_ingest" => "rag index embed ingest qdrant knowledge document",
        "memory_note" => "memory remember recall save note fact preference",
        "conversation_loader" => "history previous conversation past session chat log",
        _ => "",
    }
}

fn select_top_tools(
    entries: &[ToolEmbedding],
    prompt: &str,
    query_vec: &[f32],
    k: usize,
) -> Vec<String> {
    let prompt_lower = prompt.to_ascii_lowercase();
    let prompt_words: Vec<&str> = prompt_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 2)
        .collect();

    let mut scored: Vec<(f32, &str)> = entries
        .iter()
        .map(|e| {
            let explicit = if prompt_lower.contains(&e.name.to_ascii_lowercase()) {
                2.0f32
            } else {
                0.0f32
            };
            let kw_hits = e
                .keywords
                .split_whitespace()
                .filter(|kw| prompt_words.contains(kw))
                .count()
                .min(4) as f32;
            let sim = cosine_sim(query_vec, &e.vector);
            (explicit + kw_hits * 0.12 + sim, e.schema.as_str())
        })
        .collect();

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut selected: Vec<String> = scored
        .into_iter()
        .take(k)
        .map(|(_, s)| s.to_string())
        .collect();

    // Pair complementary workflow tools so multi-step plans always have schemas ready.
    let pairs = [
        ("web_search(", "scraper", "scraper("),
        ("web_search(", "browser_tool", "browser_tool("),
        ("file_editor(", "code_search", "code_search("),
    ];
    for (trigger, partner_name, partner_prefix) in pairs {
        if selected.iter().any(|s| s.starts_with(trigger))
            && !selected.iter().any(|s| s.starts_with(partner_prefix))
        {
            if let Some(partner) = entries.iter().find(|e| e.name == partner_name) {
                selected.push(partner.schema.clone());
            }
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

#[derive(Debug, Deserialize)]
struct StepsOnly {
    steps: Vec<PlanStep>,
}

#[derive(Debug, Deserialize)]
struct OpenAiStyleCall {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
    #[serde(default)]
    params: serde_json::Value,
}

fn try_parse_step_value(candidate: &str) -> Option<AgentOutput> {
    if let Ok(RawJson::Plan { steps }) = serde_json::from_str::<RawJson>(candidate) {
        if !steps.is_empty() {
            return Some(AgentOutput::Plan(steps));
        }
    }
    if let Ok(RawJson::Final { answer }) = serde_json::from_str::<RawJson>(candidate) {
        return Some(AgentOutput::Final(answer));
    }
    if let Ok(StepsOnly { steps }) = serde_json::from_str::<StepsOnly>(candidate) {
        if !steps.is_empty() {
            return Some(AgentOutput::Plan(steps));
        }
    }
    if let Ok(step) = serde_json::from_str::<PlanStep>(candidate) {
        if !step.tool.trim().is_empty() {
            return Some(AgentOutput::Plan(vec![step]));
        }
    }
    if let Ok(call) = serde_json::from_str::<OpenAiStyleCall>(candidate) {
        if !call.name.trim().is_empty() {
            let raw_args = if !call.params.is_null() {
                call.params
            } else {
                call.arguments
            };
            let params = match raw_args {
                serde_json::Value::String(s) => {
                    serde_json::from_str::<serde_json::Value>(&s)
                        .unwrap_or(serde_json::Value::String(s))
                }
                other => other,
            };
            return Some(AgentOutput::Plan(vec![PlanStep {
                tool: call.name,
                params,
            }]));
        }
    }
    None
}

fn extract_balanced_json_objects(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start_idx = None;
    let mut in_str = false;
    let mut escaped = false;

    for (idx, ch) in text.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start_idx = Some(idx);
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start_idx {
                        out.push(&text[s..=idx]);
                    }
                    start_idx = None;
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_output(raw: &str) -> AgentOutput {
    let without_think = if let Some(end) = raw.rfind("</think>") {
        &raw[end + 8..]
    } else {
        raw
    };

    // Support Qwen3 native `<tool_call>{...}</tool_call>` blocks if emitted.
    if without_think.contains("<tool_call>") {
        let mut collected = Vec::new();
        let mut rest = without_think;
        while let Some(s) = rest.find("<tool_call>") {
            let after = &rest[s + 11..];
            let block = match after.find("</tool_call>") {
                Some(e) => {
                    rest = &after[e + 12..];
                    after[..e].trim()
                }
                None => {
                    rest = "";
                    after.trim()
                }
            };
            for obj in extract_balanced_json_objects(block) {
                if let Some(AgentOutput::Plan(mut steps)) = try_parse_step_value(obj) {
                    collected.append(&mut steps);
                }
            }
        }
        if !collected.is_empty() {
            return AgentOutput::Plan(collected);
        }
    }

    let trimmed = without_think
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    if let Some(parsed) = try_parse_step_value(trimmed) {
        return parsed;
    }

    for obj in extract_balanced_json_objects(trimmed) {
        if let Some(parsed) = try_parse_step_value(obj) {
            return parsed;
        }
    }

    AgentOutput::Final(without_think.trim().to_string())
}

fn looks_like_failed_tool_call(raw: &str) -> bool {
    raw.contains("<tool_call>")
        || (raw.contains('{') && (raw.contains("\"tool\"") || raw.contains("\"steps\"")))
}

fn looks_like_unexecuted_tool_intent(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.len() > 360 {
        return false;
    }
    [
        "let me search",
        "i will search",
        "i'll search",
        "i will perform a more specific search",
        "let me try a different",
        "let me check",
        "i will check",
        "i'll check",
        "let me run ",
        "i will run ",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn extract_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for token in text.split_whitespace() {
        let start = token
            .find("https://")
            .or_else(|| token.find("http://"));
        let Some(idx) = start else {
            continue;
        };
        let raw = &token[idx..];
        let clean = raw
            .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | ')' | ']' | '}' | '"' | '\'' | '>'))
            .to_string();
        if (clean.starts_with("https://") || clean.starts_with("http://"))
            && clean.len() > 10
            && !urls.contains(&clean)
        {
            urls.push(clean);
        }
    }
    urls
}

fn references_prior_urls(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    ["scan", "them", "those", "these", "scrape", "open", "link", "url", "website", "site", "page"]
        .iter()
        .any(|w| lower.contains(w))
}

fn check_unverified_url(
    tool_name: &str,
    params: &serde_json::Value,
    allowed_urls: Option<&[String]>,
) -> Option<String> {
    let Some(allowed) = allowed_urls else {
        return None;
    };
    let normalized = tool_name.trim().to_ascii_lowercase();
    let is_web_fetch = normalized == "scraper"
        || normalized == "web_scraper"
        || normalized == "scrape"
        || normalized == "browser_tool"
        || normalized == "browser";
    if !is_web_fetch {
        return None;
    }

    let url = match params {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Object(map) => map
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        _ => return None,
    };

    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return None;
    }

    let norm_url = url.trim_end_matches('/');
    let matched = allowed.iter().any(|u| {
        let norm_u = u.trim_end_matches('/');
        norm_u.eq_ignore_ascii_case(norm_url)
    });

    if matched { None } else { Some(url) }
}

fn tool_log_dir(history_dir: &str) -> PathBuf {
    let p = Path::new(history_dir);
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("logs"),
        _ => PathBuf::from("./data/logs"),
    }
}

fn strip_think(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(s) = out.find("<think>") {
        if let Some(rel_e) = out[s + 7..].find("</think>") {
            let e = s + 7 + rel_e + 8;
            out.replace_range(s..e, "");
        } else {
            out.truncate(s);
            break;
        }
    }
    if let Some(end) = out.rfind("</think>") {
        out = out[end + 8..].to_string();
    }
    out.trim().to_string()
}

#[derive(Default)]
struct ThinkFilter {
    buf: String,
    in_think: bool,
}

impl ThinkFilter {
    fn push(&mut self, chunk: &str) -> (String, bool) {
        self.buf.push_str(chunk);
        let mut out = String::new();
        let mut entered = false;

        loop {
            if self.in_think {
                if let Some(end) = self.buf.find("</think>") {
                    self.buf.drain(..end + 8);
                    self.in_think = false;
                } else {
                    let keep = 7.min(self.buf.len());
                    let drain_to = self.buf.len() - keep;
                    if drain_to > 0 {
                        let safe = self.buf.floor_char_boundary(drain_to);
                        self.buf.drain(..safe);
                    }
                    break;
                }
            } else if let Some(start) = self.buf.find("<think>") {
                out.push_str(&self.buf[..start]);
                self.buf.drain(..start + 7);
                self.in_think = true;
                entered = true;
            } else {
                let keep = partial_tag_tail_len(&self.buf, "<think>");
                let emit_end = self.buf.len() - keep;
                if emit_end > 0 {
                    out.push_str(&self.buf[..emit_end]);
                    self.buf.drain(..emit_end);
                }
                break;
            }
        }

        (out, entered)
    }

    fn flush(&mut self) -> String {
        if self.in_think {
            self.buf.clear();
            String::new()
        } else {
            std::mem::take(&mut self.buf)
        }
    }
}

fn partial_tag_tail_len(s: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(s.len());
    for len in (1..=max).rev() {
        if s.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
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
                keywords: "git status diff",
                vector: vec![1.0, 0.0, 0.0],
            },
            ToolEmbedding {
                name: "net_diag".into(),
                schema: "net_diag(...)".into(),
                keywords: "wifi ping dns",
                vector: vec![0.0, 1.0, 0.0],
            },
            ToolEmbedding {
                name: "pdf_reader".into(),
                schema: "pdf_reader(...)".into(),
                keywords: "pdf document",
                vector: vec![0.0, 0.0, 1.0],
            },
        ];
        let selected = select_top_tools(&entries, "please run pdf_reader on this", &[1.0, 0.0, 0.0], 2);
        assert_eq!(selected, vec!["pdf_reader(...)", "git_tool(...)"]);
    }

    #[test]
    fn parses_qwen_tool_call_and_bare_shapes() {
        let qwen = "<think>ok</think>\n<tool_call>\n{\"name\": \"web_search\", \"arguments\": \"{\\\"query\\\": \\\"rust\\\"}\"}\n</tool_call>";
        match parse_output(qwen) {
            AgentOutput::Plan(steps) => {
                assert_eq!(steps.len(), 1);
                assert_eq!(steps[0].tool, "web_search");
                assert_eq!(steps[0].params["query"], "rust");
            }
            other => panic!("expected Plan, got {other:?}"),
        }

        let bare = r#"Sure! {"tool":"datetime_calc","params":{"action":"now"}}"#;
        match parse_output(bare) {
            AgentOutput::Plan(steps) => {
                assert_eq!(steps.len(), 1);
                assert_eq!(steps[0].tool, "datetime_calc");
            }
            other => panic!("expected Plan, got {other:?}"),
        }
    }

    #[test]
    fn detects_unexecuted_intent_and_broken_tool_calls() {
        assert!(looks_like_unexecuted_tool_intent(
            "Let me try a different approach. I will search for today's football matches."
        ));
        assert!(!looks_like_unexecuted_tool_intent("The match finished 2-1."));
        assert!(looks_like_failed_tool_call("{\"tool\": \"web_search\", \"params\":"));
    }

    #[test]
    fn extracts_urls_and_blocks_guessed_scraper_urls() {
        let text = "1. MBC2\n   URL: https://tv24.co.uk/channel/mbc/2026-12-13)\n2. BBC\n   URL: https://www.bbc.com/sport";
        let urls = extract_urls(text);
        assert_eq!(
            urls,
            vec![
                "https://tv24.co.uk/channel/mbc/2026-12-13",
                "https://www.bbc.com/sport"
            ]
        );

        let good = serde_json::json!({"url": "https://tv24.co.uk/channel/mbc/2026-12-13/"});
        let guessed = serde_json::json!({"url": "https://www.ddg.com/fake-url"});
        assert!(check_unverified_url("scraper", &good, Some(&urls)).is_none());
        assert_eq!(
            check_unverified_url("scraper", &guessed, Some(&urls)).as_deref(),
            Some("https://www.ddg.com/fake-url")
        );
    }

    #[test]
    fn filters_and_strips_think_blocks_cleanly() {
        assert_eq!(
            strip_think("<think>secret plan</think>\n\nFinal answer"),
            "Final answer"
        );
        assert_eq!(strip_think("<think>unterminated reasoning"), "");

        let mut f = ThinkFilter::default();
        let (v1, e1) = f.push("Hi <thi");
        let (v2, e2) = f.push("nk>internal</thi");
        let (v3, e3) = f.push("nk> there!");
        let v4 = f.flush();
        assert_eq!(format!("{v1}{v2}{v3}{v4}"), "Hi  there!");
        assert!(!e1 && e2 && !e3);
    }
}
