use crate::rag::vector_store::interface::RetrievedChunk;

/// Split `text` into overlapping character-bounded chunks, preferring word boundaries.
pub fn chunk_text(text: &str, chunk_size_chars: usize, overlap_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || chunk_size_chars == 0 {
        return Vec::new();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= chunk_size_chars {
        return vec![trimmed.to_string()];
    }

    let step_floor = chunk_size_chars.saturating_sub(overlap_chars).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let mut end = (start + chunk_size_chars).min(chars.len());
        if end < chars.len() {
            let min_break = start + (chunk_size_chars / 2);
            if let Some(ws) = (min_break..end).rev().find(|&i| chars[i].is_whitespace()) {
                end = ws;
            }
        }

        let piece: String = chars[start..end].iter().collect();
        let piece = piece.trim().to_string();
        if !piece.is_empty() {
            chunks.push(piece);
        }

        if end >= chars.len() {
            break;
        }

        let next_start = end.saturating_sub(overlap_chars);
        start = if next_start <= start {
            start + step_floor
        } else {
            next_start
        };
    }

    chunks
}

/// Pack retrieved chunks into a prompt-ready context string within `max_tokens` (~4 chars/token).
pub fn pack_context(chunks: &[RetrievedChunk], max_tokens: usize) -> String {
    if chunks.is_empty() || max_tokens == 0 {
        return String::new();
    }

    let max_chars = max_tokens * 4;
    let mut out = String::new();

    for (idx, chunk) in chunks.iter().enumerate() {
        let entry = format!(
            "[{} | source: {} | score: {:.2}]\n{}\n",
            idx + 1,
            chunk.source,
            chunk.score,
            chunk.text.trim()
        );

        if out.chars().count() + entry.chars().count() > max_chars {
            if out.is_empty() {
                let truncated: String = entry.chars().take(max_chars).collect();
                out.push_str(&truncated);
            }
            break;
        }

        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&entry);
    }

    out
}

/// Deterministic FNV-1a 64-bit point ID from source, chunk index, and content.
pub(crate) fn stable_chunk_id(source: &str, chunk_index: usize, text: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in source
        .as_bytes()
        .iter()
        .chain(&chunk_index.to_le_bytes())
        .chain(text.as_bytes())
    {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
