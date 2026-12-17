use futures_util::StreamExt;
use mistralrs::{
    ChatCompletionChunkResponse, ChunkChoice, Delta, GgufModelBuilder, RequestBuilder, Response,
    StopTokens, TextMessageRole,
};

use crate::config::ModelConfig;
use crate::interference_engines::interfernce_interface::{
    BoxStream, ChatRole, InferenceRequest, InterfenceEngine, StreamDelta,
};

pub struct MistralEngine {
    model: Option<mistralrs::Model>,
    model_loaded: bool,
    model_id: String,
    model_vec: Vec<String>,
    force_cpu: bool,
    with_logging: bool,
    prefix_cache_n: Option<usize>,
}

impl InterfenceEngine for MistralEngine {
    type Error = String;

    async fn load_model(&mut self) -> Result<bool, Self::Error> {
        if self.model_loaded {
            return Ok(true);
        }

        let mut builder = GgufModelBuilder::new(
            self.model_id.as_str(),
            self.model_vec.iter().map(|s| s.as_str()).collect(),
        )
        .with_max_num_seqs(1)
        .with_prefix_cache_n(self.prefix_cache_n);

        if self.force_cpu {
            builder = builder.with_force_cpu();
        }
        if self.with_logging {
            builder = builder.with_logging();
        }

        let model = builder.build().await.map_err(|e| e.to_string())?;

        self.model = Some(model);
        self.model_loaded = true;
        Ok(self.model_loaded)
    }

    async fn infer(
        &self,
        req: InferenceRequest,
    ) -> Result<BoxStream<'_, Result<StreamDelta, Self::Error>>, Self::Error> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| "Model is not loaded; call load_model() first".to_string())?;

        let mut builder = RequestBuilder::new()
            .enable_thinking(req.enable_thinking)
            .set_sampler_max_len(req.max_output_tokens)
            .set_sampler_temperature(req.temperature)
            .set_sampler_topp(req.top_p)
            .set_sampler_topk(req.top_k)
            .set_sampler_minp(req.min_p)
            .set_sampler_frequency_penalty(req.frequency_penalty)
            .set_sampler_presence_penalty(req.presence_penalty);

        if !req.stop_tokens.is_empty() {
            builder = builder.set_sampler_stop_toks(StopTokens::Seqs(req.stop_tokens));
        }
        if !req.system_prompt.trim().is_empty() {
            builder = builder.add_message(TextMessageRole::System, req.system_prompt);
        }
        for (role, content) in req.messages {
            let r = match role {
                ChatRole::System => TextMessageRole::System,
                ChatRole::User => TextMessageRole::User,
                ChatRole::Assistant => TextMessageRole::Assistant,
            };
            builder = builder.add_message(r, content);
        }

        let stream = model
            .stream_chat_request(builder)
            .await
            .map_err(|e| e.to_string())?;

        let mapped = stream.filter_map(|chunk| async move {
            match chunk {
                Response::Chunk(ChatCompletionChunkResponse { choices, .. }) => {
                    choices.first().map(|ChunkChoice { delta: Delta { content, reasoning_content, .. }, .. }| {
                        Ok(StreamDelta {
                            content: content.clone(),
                            reasoning_content: reasoning_content.clone(),
                        })
                    })
                }
                Response::InternalError(e) => Some(Err(format!("Internal error: {e}"))),
                Response::ValidationError(e) => Some(Err(format!("Validation error: {e}"))),
                Response::ModelError(m, _) => Some(Err(format!("Model error: {m}"))),
                _ => None,
            }
        });

        Ok(Box::pin(mapped))
    }
}

impl MistralEngine {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        Self {
            model: None,
            model_loaded: false,
            model_id: cfg.model_dir.clone(),
            model_vec: cfg.model_files.clone(),
            force_cpu: cfg.force_cpu,
            with_logging: cfg.with_logging,
            prefix_cache_n: cfg.prefix_cache_n,
        }
    }

    pub fn new() -> Self {
        Self {
            model: None,
            model_loaded: false,
            model_id: String::from("/home/ahmed/Downloads"),
            model_vec: vec![String::from("Qwen3-4B-Q4_K_M.gguf")],
            force_cpu: true,
            with_logging: false,
            prefix_cache_n: Some(16),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.model_loaded
    }
}
