use std::fmt;
use std::fs;
use std::path::Path;

use mistralrs::{RequestBuilder, StopTokens, TextMessageRole};
use serde::{Deserialize, Serialize};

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
pub struct MemoryConfig {
    pub rag_enabled: bool,
    pub qdrant_url: String,
    pub collection_name: String,
    pub embedding_model: String,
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
        if self.memory.rag_enabled {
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

    /// Build a `mistralrs::RequestBuilder` pre-populated with system prompt,
    /// thinking settings, output token limit, and sampling parameters.
    pub fn build_request(&self, user_prompt: &str) -> RequestBuilder {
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

        if !self.prompt.initial_prompt.trim().is_empty() {
            req = req.add_message(TextMessageRole::System, &self.prompt.initial_prompt);
        }

        req.add_message(TextMessageRole::User, user_prompt)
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
    }
}
