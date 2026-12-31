use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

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
