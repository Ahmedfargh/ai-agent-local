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
use llama_cpp_2::mtmd::{
    mtmd_default_marker, MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText,
};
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
    mmproj_path: Option<PathBuf>,
    mtmd_ctx: Option<Arc<Mutex<MtmdContext>>>,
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
            mmproj_path: cfg
                .mmproj_file
                .as_ref()
                .filter(|f| !f.trim().is_empty())
                .map(|f| PathBuf::from(&cfg.model_dir).join(f)),
            mtmd_ctx: None,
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
        let last_user_idx = req
            .messages
            .iter()
            .rposition(|(role, _)| *role == ChatRole::User);
        for (idx, (role, content)) in req.messages.iter().enumerate() {
            let role_str = match role {
                ChatRole::System => "system",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
            };
            let msg_content = if Some(idx) == last_user_idx && !req.images.is_empty() {
                let markers = vec![mtmd_default_marker(); req.images.len()].join("\n");
                format!("{markers}\n{content}")
            } else {
                content.clone()
            };
            chat.push(
                LlamaChatMessage::new(role_str.to_string(), msg_content)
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
}

impl InterfenceEngine for LlamaCppEngine {
    type Error = String;

    async fn load_model(&mut self) -> Result<bool, Self::Error> {
        if self.model.is_some() {
            return Ok(true);
        }
        let path = self.model_path.clone();
        let mmproj_path = self.mmproj_path.clone();
        let (backend, model, mtmd_ctx) = tokio::task::spawn_blocking(
            move || -> Result<(LlamaBackend, LlamaModel, Option<MtmdContext>), String> {
                llama_cpp_2::send_logs_to_tracing(
                    llama_cpp_2::LogOptions::default().with_logs_enabled(false),
                );
                let backend =
                    LlamaBackend::init().map_err(|e| format!("LlamaBackend init failed: {e}"))?;
                let model_params = LlamaModelParams::default();
                let model = LlamaModel::load_from_file(&backend, &path, &model_params)
                    .map_err(|e| format!("Failed loading GGUF '{}': {e}", path.display()))?;
                let mtmd = if let Some(mm_path) = mmproj_path.filter(|p| p.exists()) {
                    let mm_str = mm_path.to_str().ok_or_else(|| "Invalid mmproj UTF-8 path".to_string())?;
                    let ctx = MtmdContext::init_from_file(
                        mm_str,
                        &model,
                        &MtmdContextParams::default(),
                    )
                    .map_err(|e| format!("Failed loading mmproj '{}': {e}", mm_path.display()))?;
                    Some(ctx)
                } else {
                    None
                };
                Ok((backend, model, mtmd))
            },
        )
        .await
        .map_err(|e| format!("Model load task failed: {e}"))??;

        self.backend = Some(Arc::new(backend));
        self.model = Some(Arc::new(model));
        self.mtmd_ctx = mtmd_ctx.map(|c| Arc::new(Mutex::new(c)));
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
        let mtmd_ctx = self.mtmd_ctx.clone();
        let images = req.images.clone();

        let (tx, rx) = mpsc::unbounded_channel::<Result<StreamDelta, String>>();

        tokio::task::spawn_blocking(move || {
            let run = || -> Result<(), String> {
                let ctx_params = LlamaContextParams::default()
                    .with_n_ctx(n_ctx)
                    .with_n_batch(512)
                    .with_n_ubatch(512)
                    .with_n_threads(n_threads)
                    .with_n_threads_batch(n_threads);
                let mut ctx = model
                    .new_context(&backend, ctx_params)
                    .map_err(|e| format!("Failed creating LlamaContext: {e}"))?;

                let vocab = model.vocab();
                let n_ctx_limit = ctx.n_ctx() as usize;
                let n_batch = 512usize;
                let mut batch = LlamaBatch::new(n_batch, 1);

                let (mut n_cur, max_gen) = if !images.is_empty() {
                    let mtmd_arc = mtmd_ctx.as_ref().ok_or_else(|| {
                        "Images provided but mmproj_file is not configured or missing".to_string()
                    })?;
                    let mut mtmd = mtmd_arc
                        .lock()
                        .map_err(|_| "mtmd mutex poisoned".to_string())?;
                    let mut bitmaps = Vec::with_capacity(images.len());
                    for img_path in &images {
                        let bmp = MtmdBitmap::from_file(&mtmd, img_path, false).map_err(|e| {
                            format!("Failed loading image '{}': {e}", img_path)
                        })?;
                        bitmaps.push(bmp);
                    }
                    let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();

                    let chunks = mtmd
                        .tokenize(
                            MtmdInputText {
                                text: prompt_str.clone(),
                                add_special: true,
                                parse_special: true,
                            },
                            &bitmap_refs,
                        )
                        .map_err(|e| format!("mtmd tokenize failed: {e}"))?;

                    let n_past = chunks
                        .eval_chunks(&mut mtmd, &mut ctx, 0, 0, n_batch as i32, true)
                        .map_err(|e| {
                            format!(
                                "mtmd eval failed (n_ctx={}, n_chunks={}): {e}",
                                n_ctx_limit,
                                chunks.len()
                            )
                        })?;
                    let max_gen = req
                        .max_output_tokens
                        .min(n_ctx_limit.saturating_sub(n_past as usize).max(1));
                    (n_past, max_gen)
                } else {
                    let mut tokens = vocab.tokenize(prompt_str.as_bytes(), true, true);
                    let max_prompt = n_ctx_limit.saturating_sub(64).max(1);
                    if tokens.len() > max_prompt {
                        let drop = tokens.len() - max_prompt;
                        tokens.drain(..drop);
                    }
                    let max_gen = req
                        .max_output_tokens
                        .min(n_ctx_limit.saturating_sub(tokens.len()).max(1));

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
                    (tokens.len() as i32, max_gen)
                };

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

                for _ in 0..max_gen {
                    let token = sampler.sample(&ctx, -1);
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
