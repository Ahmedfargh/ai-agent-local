use std::sync::{Arc, Mutex};

use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::{MtmdBitmap, MtmdContext, MtmdInputText};
use llama_cpp_2::token::LlamaToken;

pub(super) struct PrefixCache {
    tokens: Vec<LlamaToken>,
    state: SeqState,
}

pub(super) fn eval_multimodal_prompt(
    mtmd_ctx: Option<&Arc<Mutex<MtmdContext>>>,
    ctx: &mut LlamaContext<'_>,
    prompt_str: &str,
    images: &[String],
    n_batch: usize,
    n_ctx_limit: usize,
    max_output_tokens: usize,
) -> Result<(i32, usize), String> {
    let mtmd_arc = mtmd_ctx.ok_or_else(|| {
        "Images provided but mmproj_file is not configured or missing".to_string()
    })?;
    let mut mtmd = mtmd_arc
        .lock()
        .map_err(|_| "mtmd mutex poisoned".to_string())?;
    let mut bitmaps = Vec::with_capacity(images.len());
    for img_path in images {
        let bmp = MtmdBitmap::from_file(&mtmd, img_path, false)
            .map_err(|e| format!("Failed loading image '{}': {e}", img_path))?;
        bitmaps.push(bmp);
    }
    let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();

    let chunks = mtmd
        .tokenize(
            MtmdInputText {
                text: prompt_str.to_string(),
                add_special: true,
                parse_special: true,
            },
            &bitmap_refs,
        )
        .map_err(|e| format!("mtmd tokenize failed: {e}"))?;

    let n_past = chunks
        .eval_chunks(&mut mtmd, ctx, 0, 0, n_batch as i32, true)
        .map_err(|e| {
            format!(
                "mtmd eval failed (n_ctx={}, n_chunks={}): {e}",
                n_ctx_limit,
                chunks.len()
            )
        })?;
    let max_gen = max_output_tokens.min(n_ctx_limit.saturating_sub(n_past as usize).max(1));
    Ok((n_past, max_gen))
}

pub(super) fn eval_text_prompt(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    batch: &mut LlamaBatch<'_>,
    prefix_cache: &Arc<Mutex<Option<PrefixCache>>>,
    prompt_str: &str,
    n_batch: usize,
    n_ctx_limit: usize,
    max_output_tokens: usize,
) -> Result<(i32, usize), String> {
    let vocab = model.vocab();
    let mut tokens = vocab.tokenize(prompt_str.as_bytes(), true, true);
    let max_prompt = n_ctx_limit.saturating_sub(64).max(1);
    if tokens.len() > max_prompt {
        let drop = tokens.len() - max_prompt;
        tokens.drain(..drop);
    }
    let max_gen = max_output_tokens.min(n_ctx_limit.saturating_sub(tokens.len()).max(1));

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
        ctx.decode(batch)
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

    Ok((tokens.len() as i32, max_gen))
}
