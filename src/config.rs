use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use mistralrs::{RequestBuilder, StopTokens, TextMessageRole};
use serde::{Deserialize, Serialize};

use crate::interference_engines::interfernce_interface::{ChatRole, InferenceRequest};

pub const DEFAULT_SETTINGS_PATH: &str = "agent_settings.json";

#[derive(Debug)]
pub enum ConfigError {
    Io { path: String, source: std::io::Error },
    Parse { path: String, source: serde_json::Error },
    Validation(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "failed to read config '{path}': {source}"),
            Self::Parse { path, source } => write!(f, "failed to parse config '{path}': {source}"),
            Self::Validation(msg) => write!(f, "invalid agent configuration: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
            Self::Validation(_) => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSettings {
    pub agent: AgentInfo,
    pub model: ModelConfig,
    pub thinking: ThinkingConfig,
    pub sampling: SamplingConfig,
    pub prompt: PromptConfig,
    pub operations: OperationsConfig,
    pub embedding: EmbeddingConfig,
    pub memory: MemoryConfig,
    pub tools: ToolsConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentInfo {
    pub name: String,
    pub version: String,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub engine: String,
    pub model_dir: String,
    pub model_files: Vec<String>,
    #[serde(default)]
    pub mmproj_file: Option<String>,
    pub quantization: String,
    pub force_cpu: bool,
    pub lazy_load: bool,
    pub with_logging: bool,
    pub context_window: usize,
    pub max_output_tokens: usize,
    pub prefix_cache_n: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkingConfig {
    pub enabled: bool,
    pub stream_reasoning: bool,
    pub max_thinking_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingConfig {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub stop_tokens: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptConfig {
    #[serde(default)]
    pub system_prompt_file: Option<String>,
    pub initial_prompt: String,
    pub plan_format_instructions: String,
    pub include_tool_schemas: bool,
    pub parse_error_max_retries: usize,
    pub token_budget: TokenBudget,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenBudget {
    pub system_and_tools: usize,
    pub conversation_summary: usize,
    pub rag_context: usize,
    pub user_and_observations: usize,
    pub reserved_output: usize,
}

impl TokenBudget {
    pub fn total(&self) -> usize {
        self.system_and_tools
            + self.conversation_summary
            + self.rag_context
            + self.user_and_observations
            + self.reserved_output
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationsConfig {
    pub streaming: bool,
    pub max_plan_steps: usize,
    pub tool_timeout_secs: u64,
    pub max_tool_output_chars: usize,
    pub require_confirmation_for_commands: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingConfig {
    pub provider: String,
    pub model_name: String,
    pub model_dir: String,
    pub model_file: String,
    pub tokenizer_file: String,
    pub onnx_runtime_lib: String,
    pub dimensions: usize,
    pub max_seq_length: usize,
    pub normalize: bool,
    pub apply_layer_norm: bool,
    pub query_prefix: String,
    pub document_prefix: String,
    pub intra_threads: usize,
}

impl EmbeddingConfig {
    pub fn model_path(&self) -> PathBuf {
        Path::new(&self.model_dir).join(&self.model_file)
    }

    pub fn tokenizer_path(&self) -> PathBuf {
        Path::new(&self.model_dir).join(&self.tokenizer_file)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryConfig {
    pub rag_enabled: bool,
    pub qdrant_url: String,
    pub collection_name: String,
    pub vector_size: u64,
    pub top_k: usize,
    pub score_threshold: f32,
    pub chunk_size_chars: usize,
    pub chunk_overlap_chars: usize,
    pub persist_conversations: bool,
    pub history_dir: String,
    pub recent_turns_window: usize,
    pub summarize_after_turns: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsConfig {
    pub enabled: Vec<String>,
    pub command_tools: CommandToolsConfig,
    pub scraper: ScraperConfig,
    pub conversation_loader: ConversationLoaderConfig,
    pub device_info: DeviceInfoConfig,
    pub device_explorer: DeviceExplorerConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceInfoConfig {
    pub enabled: bool,
    pub top_processes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceExplorerConfig {
    pub enabled: bool,
    pub root_dir: String,
    pub max_entries: usize,
    pub max_depth: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandToolsConfig {
    pub enabled: bool,
    pub allowed_commands: Vec<String>,
    pub blocked_patterns: Vec<String>,
    pub working_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScraperConfig {
    pub enabled: bool,
    pub timeout_secs: u64,
    pub max_response_bytes: usize,
    pub user_agent: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationLoaderConfig {
    pub enabled: bool,
    pub max_loaded_messages: usize,
}

impl AgentSettings {
    pub fn load_default() -> Result<Self, ConfigError> {
        Self::load_from_file(DEFAULT_SETTINGS_PATH)
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, ConfigError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.display().to_string();
        let raw = fs::read_to_string(path_ref).map_err(|source| ConfigError::Io {
            path: path_str.clone(),
            source,
        })?;

        let settings: Self = serde_json::from_str(&raw).map_err(|source| ConfigError::Parse {
            path: path_str,
            source,
        })?;

        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.model.model_files.is_empty() {
            return Err(ConfigError::Validation(
                "model.model_files must contain at least one model file".into(),
            ));
        }
        if self.model.context_window == 0 {
            return Err(ConfigError::Validation(
                "model.context_window must be > 0".into(),
            ));
        }
        if self.model.max_output_tokens == 0
            || self.model.max_output_tokens >= self.model.context_window
        {
            return Err(ConfigError::Validation(
                "model.max_output_tokens must be > 0 and < model.context_window".into(),
            ));
        }
        let budget_total = self.prompt.token_budget.total();
        if budget_total > self.model.context_window {
            return Err(ConfigError::Validation(format!(
                "prompt.token_budget total ({budget_total}) exceeds model.context_window ({})",
                self.model.context_window
            )));
        }
        if let Some(prompt_path) = &self.prompt.system_prompt_file {
            if !prompt_path.trim().is_empty() {
                let content = fs::read_to_string(prompt_path).map_err(|e| {
                    ConfigError::Validation(format!(
                        "prompt.system_prompt_file '{}' could not be read: {e}",
                        prompt_path
                    ))
                })?;
                if content.trim().is_empty() {
                    return Err(ConfigError::Validation(format!(
                        "prompt.system_prompt_file '{}' is empty",
                        prompt_path
                    )));
                }
            }
        }
        if self.sampling.temperature < 0.0 {
            return Err(ConfigError::Validation(
                "sampling.temperature must be >= 0.0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.sampling.top_p) {
            return Err(ConfigError::Validation(
                "sampling.top_p must be between 0.0 and 1.0".into(),
            ));
        }
        if self.operations.max_plan_steps == 0 {
            return Err(ConfigError::Validation(
                "operations.max_plan_steps must be > 0".into(),
            ));
        }
        if self.embedding.dimensions == 0 || self.embedding.dimensions > 768 {
            return Err(ConfigError::Validation(
                "embedding.dimensions must be between 1 and 768".into(),
            ));
        }
        if self.embedding.max_seq_length == 0 {
            return Err(ConfigError::Validation(
                "embedding.max_seq_length must be > 0".into(),
            ));
        }
        if self.embedding.intra_threads == 0 {
            return Err(ConfigError::Validation(
                "embedding.intra_threads must be > 0".into(),
            ));
        }
        if self.memory.rag_enabled {
            if self.embedding.dimensions as u64 != self.memory.vector_size {
                return Err(ConfigError::Validation(format!(
                    "embedding.dimensions ({}) must match memory.vector_size ({})",
                    self.embedding.dimensions, self.memory.vector_size
                )));
            }
            if self.memory.top_k == 0 {
                return Err(ConfigError::Validation(
                    "memory.top_k must be > 0 when rag_enabled is true".into(),
                ));
            }
            if !(0.0..=1.0).contains(&self.memory.score_threshold) {
                return Err(ConfigError::Validation(
                    "memory.score_threshold must be between 0.0 and 1.0".into(),
                ));
            }
            if self.memory.chunk_overlap_chars >= self.memory.chunk_size_chars {
                return Err(ConfigError::Validation(
                    "memory.chunk_overlap_chars must be < memory.chunk_size_chars".into(),
                ));
            }
        }
        Ok(())
    }

    /// Base `mistralrs::RequestBuilder` pre-populated with thinking and sampling settings.
    pub fn base_request(&self) -> RequestBuilder {
        let mut req = RequestBuilder::new()
            .enable_thinking(self.thinking.enabled)
            .set_sampler_max_len(self.model.max_output_tokens)
            .set_sampler_temperature(self.sampling.temperature)
            .set_sampler_topp(self.sampling.top_p)
            .set_sampler_topk(self.sampling.top_k)
            .set_sampler_minp(self.sampling.min_p)
            .set_sampler_frequency_penalty(self.sampling.frequency_penalty)
            .set_sampler_presence_penalty(self.sampling.presence_penalty);

        if !self.sampling.stop_tokens.is_empty() {
            req = req.set_sampler_stop_toks(StopTokens::Seqs(self.sampling.stop_tokens.clone()));
        }

        req
    }

    /// Build an engine-agnostic `InferenceRequest` for any `InterfenceEngine` implementation.
    pub fn build_inference_request(
        &self,
        system_prompt: &str,
        messages: &[(ChatRole, String)],
        enable_thinking: bool,
    ) -> InferenceRequest {
        InferenceRequest {
            system_prompt: system_prompt.to_string(),
            messages: messages.to_vec(),
            max_output_tokens: self.model.max_output_tokens,
            temperature: self.sampling.temperature,
            top_p: self.sampling.top_p,
            top_k: self.sampling.top_k,
            min_p: self.sampling.min_p,
            frequency_penalty: self.sampling.frequency_penalty,
            presence_penalty: self.sampling.presence_penalty,
            enable_thinking,
            stop_tokens: self.sampling.stop_tokens.clone(),
            images: Vec::new(),
        }
    }

    /// Build a `mistralrs::RequestBuilder` for a full system prompt + message sequence.
    pub fn build_chat_request(
        &self,
        system_prompt: &str,
        messages: &[(TextMessageRole, String)],
    ) -> RequestBuilder {
        let mut req = self.base_request();

        if !system_prompt.trim().is_empty() {
            req = req.add_message(TextMessageRole::System, system_prompt);
        }

        for (role, content) in messages {
            req = req.add_message(role.clone(), content);
        }

        req
    }

    /// Resolve the active system prompt from `prompt.system_prompt_file` (e.g. `AGENT.md`),
    /// falling back to `prompt.initial_prompt` if unset or empty.
    pub fn resolve_system_prompt(&self) -> String {
        if let Some(path) = &self.prompt.system_prompt_file {
            if !path.trim().is_empty() {
                if let Ok(md) = fs::read_to_string(path) {
                    if !md.trim().is_empty() {
                        return md;
                    }
                }
            }
        }
        self.prompt.initial_prompt.clone()
    }

    /// Build a `mistralrs::RequestBuilder` pre-populated with system prompt,
    /// thinking settings, output token limit, and sampling parameters.
    pub fn build_request(&self, user_prompt: &str) -> RequestBuilder {
        self.build_chat_request(
            &self.resolve_system_prompt(),
            &[(TextMessageRole::User, user_prompt.to_string())],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_validates_default_agent_settings() {
        let settings = AgentSettings::load_default()
            .expect("agent_settings.json should parse and validate cleanly");
        assert_eq!(settings.agent.name, "rust-ai");
        assert_eq!(
            settings.prompt.token_budget.total(),
            settings.model.context_window
        );
        assert_eq!(settings.embedding.dimensions as u64, settings.memory.vector_size);
        assert_eq!(
            settings.embedding.model_path(),
            Path::new("/home/ahmed/nomic-export/nomic-onnx/model-int8.onnx")
        );
    }
}
