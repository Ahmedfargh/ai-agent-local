use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use futures_util::stream;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use tokio::sync::mpsc;

use crate::config::ModelConfig;
use crate::interference_engines::interfernce_interface::{
    BoxStream, ChatRole, InferenceRequest, InterfenceEngine, StreamDelta,
};

struct PrefixCache {
    tokens: Vec<LlamaToken>,
    state: SeqState,
}

pub struct LlamaCppEngine {
    model_path: PathBuf,
    context_window: u32,
    n_threads: i32,
    backend: Option<Arc<LlamaBackend>>,
    model: Option<Arc<LlamaModel>>,
    prefix_cache: Arc<Mutex<Option<PrefixCache>>>,
    mmproj_path:Option<PathBuf>,
    mmproj_model: Option<Arc<LlamaModel>>,
}

impl LlamaCppEngine {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        let model_file = cfg
            .model_files
            .first()
            .map(String::as_str)
            .unwrap_or("Qwen3-4B-Q4_K_M.gguf");
        let n_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1) as i32)
            .unwrap_or(4);
        Self {
            model_path: PathBuf::from(&cfg.model_dir).join(model_file),
            context_window: cfg.context_window as u32,
            n_threads,
            backend: None,
            model: None,
            prefix_cache: Arc::new(Mutex::new(None)),
            mmproj_path: Some(PathBuf::from(&cfg.model_dir).join("mmproj-model-f16-4B.gguf")),
            mmproj_model: None,
        }
    }

    fn format_prompt(model: &LlamaModel, req: &InferenceRequest) -> Result<String, String> {
        let mut chat = Vec::with_capacity(req.messages.len() + 1);
        if !req.system_prompt.trim().is_empty() {
            chat.push(
                LlamaChatMessage::new("system".to_string(), req.system_prompt.clone())
                    .map_err(|e| format!("Invalid system message: {e}"))?,
            );
        }
        for (role, content) in &req.messages {
            let role_str = match role {
                ChatRole::System => "system",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
            };
            chat.push(
                LlamaChatMessage::new(role_str.to_string(), content.clone())
                    .map_err(|e| format!("Invalid chat message: {e}"))?,
            );
        }

        let tmpl = model
            .chat_template(None)
            .map_err(|e| format!("Failed reading GGUF chat template: {e}"))?;
        let mut formatted = model
            .apply_chat_template(&tmpl, &chat, true)
            .map_err(|e| format!("Failed applying chat template: {e}"))?;

        // Match Qwen3 non-thinking fast mode when `enable_thinking` is false.
        if !req.enable_thinking && !formatted.ends_with("<think>\n\n</think>\n\n") {
            formatted.push_str("<think>\n\n</think>\n\n");
        }
        Ok(formatted)
    }
    async fn load_mmproj_model(&mut self) -> Result<bool, String> {
        let backend = self.backend.as_ref().unwrap().clone();
        let ctx = Arc::new(backend);
        let ctx_clone = ctx.clone();
        let path = self.mmproj_path.clone().ok_or_else(|| "mmproj path not set".to_string())?;
        let path_arc=Arc::new(path.clone());
        let mmproj_model = tokio::task::spawn_blocking(move || -> Result<LlamaModel, String> {
            let params=LlamaModelParams::default();
            let model = LlamaModel::load_from_file(ctx_clone.as_ref(), &path, &params)
                .map_err(|e| format!("Failed loading mmproj '{}': {e}", path_arc.display()))?;
            Ok(model)
        })
        .await
        .map_err(|e| format!("mmproj model load task failed: {e}"))??;
        self.mmproj_model = Some(Arc::new(mmproj_model));
        Ok(true)
    }
}

impl InterfenceEngine for LlamaCppEngine {
    type Error = String;

    async fn load_model(&mut self) -> Result<bool, Self::Error> {
        if self.model.is_some() {
            return Ok(true);
        }
        let path = self.model_path.clone();
        let (backend, model) = tokio::task::spawn_blocking(move || -> Result<(LlamaBackend, LlamaModel), String> {
            llama_cpp_2::send_logs_to_tracing(
                llama_cpp_2::LogOptions::default().with_logs_enabled(false),
            );
            let backend = LlamaBackend::init().map_err(|e| format!("LlamaBackend init failed: {e}"))?;
            let model_params = LlamaModelParams::default();
            let model = LlamaModel::load_from_file(&backend, &path, &model_params)
                .map_err(|e| format!("Failed loading GGUF '{}': {e}", path.display()))?;
            Ok((backend, model))
        })
        .await
        .map_err(|e| format!("Model load task failed: {e}"))??;

        self.backend = Some(Arc::new(backend));
        self.model = Some(Arc::new(model));
        // self.load_mmproj_model().await?;
        Ok(true)
    }
    
    async fn infer(
        &self,
        req: InferenceRequest,
    ) -> Result<BoxStream<'_, Result<StreamDelta, Self::Error>>, Self::Error> {
        let backend = self
            .backend
            .as_ref()
            .cloned()
            .ok_or_else(|| "LlamaCpp backend not initialized; call load_model() first".to_string())?;
        let model = self
            .model
            .as_ref()
            .cloned()
            .ok_or_else(|| "LlamaCpp model not loaded; call load_model() first".to_string())?;

        let prompt_str = Self::format_prompt(&model, &req)?;
        let n_ctx = NonZeroU32::new(self.context_window.max(512));
        let n_threads = self.n_threads;
        let prefix_cache = Arc::clone(&self.prefix_cache);

        let (tx, rx) = mpsc::unbounded_channel::<Result<StreamDelta, String>>();

        tokio::task::spawn_blocking(move || {
            let run = || -> Result<(), String> {
                let ctx_params = LlamaContextParams::default()
                    .with_n_ctx(n_ctx)
                    .with_n_batch(512)
                    .with_n_threads(n_threads)
                    .with_n_threads_batch(n_threads);
                let mut ctx = model
                    .new_context(&backend, ctx_params)
                    .map_err(|e| format!("Failed creating LlamaContext: {e}"))?;

                let vocab = model.vocab();
                let mut tokens = vocab.tokenize(prompt_str.as_bytes(), true, true);

                let n_ctx_limit = ctx.n_ctx() as usize;
                let max_prompt = n_ctx_limit.saturating_sub(64).max(1);
                if tokens.len() > max_prompt {
                    let drop = tokens.len() - max_prompt;
                    tokens.drain(..drop);
                }
                let max_gen = req
                    .max_output_tokens
                    .min(n_ctx_limit.saturating_sub(tokens.len()).max(1));

                let n_batch = 512usize;
                let mut batch = LlamaBatch::new(n_batch, 1);
                let last_idx = tokens.len().saturating_sub(1);

                let mut start_pos = 0usize;
                if let Ok(guard) = prefix_cache.lock() {
                    if let Some(cached) = guard.as_ref() {
                        if !cached.tokens.is_empty()
                            && cached.tokens.len() < tokens.len()
                            && tokens.starts_with(&cached.tokens)
                            && ctx.state_seq_set(&cached.state, 0).is_ok()
                        {
                            start_pos = cached.tokens.len();
                        }
                    }
                }

                for (chunk_idx, chunk) in tokens[start_pos..].chunks(n_batch).enumerate() {
                    batch.clear();
                    let base = start_pos + chunk_idx * n_batch;
                    for (offset, token) in chunk.iter().enumerate() {
                        let pos = base + offset;
                        batch
                            .add(*token, pos as i32, &[0], pos == last_idx)
                            .map_err(|e| format!("Batch add failed: {e}"))?;
                    }
                    ctx.decode(&mut batch)
                        .map_err(|e| format!("Prompt decode failed: {e}"))?;
                }

                if tokens.len() > 64 && start_pos == 0 {
                    if let Ok(state) = ctx.state_seq_get(0, LlamaStateSeqFlags::default()) {
                        if let Ok(mut guard) = prefix_cache.lock() {
                            *guard = Some(PrefixCache {
                                tokens: tokens.clone(),
                                state,
                            });
                        }
                    }
                }

                let mut sampler = LlamaSampler::chain_simple([
                    LlamaSampler::penalties(
                        model.n_vocab(),
                        64,
                        1.0,
                        req.frequency_penalty,
                        req.presence_penalty,
                    ),
                    LlamaSampler::top_k(req.top_k as i32),
                    LlamaSampler::top_p(req.top_p as f32, 1),
                    LlamaSampler::min_p(req.min_p as f32, 1),
                    LlamaSampler::temp(req.temperature as f32),
                    LlamaSampler::dist(42),
                ]);

                let mut n_cur = tokens.len() as i32;
                for _ in 0..max_gen {
                    let token = sampler.sample(&ctx, batch.n_tokens() - 1);
                    sampler.accept(token);

                    if vocab.is_eog(token) {
                        break;
                    }

                    let bytes = vocab.token_to_piece(token, false, None);
                    let piece = String::from_utf8_lossy(&bytes).into_owned();
                    if !piece.is_empty()
                        && tx
                            .send(Ok(StreamDelta {
                                content: Some(piece),
                                reasoning_content: None,
                            }))
                            .is_err()
                    {
                        break;
                    }

                    batch.clear();
                    batch
                        .add(token, n_cur, &[0], true)
                        .map_err(|e| format!("Batch add failed: {e}"))?;
                    n_cur += 1;
                    ctx.decode(&mut batch)
                        .map_err(|e| format!("Token decode failed: {e}"))?;
                }
                Ok(())
            };

            if let Err(e) = run() {
                let _ = tx.send(Err(e));
            }
        });

        let stream = stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Box::pin(stream))
    }
}
