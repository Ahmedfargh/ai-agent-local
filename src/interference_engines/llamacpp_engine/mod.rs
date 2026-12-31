mod eval;
mod prompt;

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use futures_util::stream;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::{MtmdContext, MtmdContextParams};
use llama_cpp_2::sampling::LlamaSampler;
use tokio::sync::mpsc;

use crate::config::ModelConfig;
use crate::interference_engines::interfernce_interface::{
    BoxStream, InferenceRequest, InterfenceEngine, StreamDelta,
};
use eval::{eval_multimodal_prompt, eval_text_prompt, PrefixCache};
use prompt::format_prompt;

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
                    let mm_str = mm_path
                        .to_str()
                        .ok_or_else(|| "Invalid mmproj UTF-8 path".to_string())?;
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

        let prompt_str = format_prompt(&model, &req)?;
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
                    eval_multimodal_prompt(
                        mtmd_ctx.as_ref(),
                        &mut ctx,
                        &prompt_str,
                        &images,
                        n_batch,
                        n_ctx_limit,
                        req.max_output_tokens,
                    )?
                } else {
                    eval_text_prompt(
                        &model,
                        &mut ctx,
                        &mut batch,
                        &prefix_cache,
                        &prompt_str,
                        n_batch,
                        n_ctx_limit,
                        req.max_output_tokens,
                    )?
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
