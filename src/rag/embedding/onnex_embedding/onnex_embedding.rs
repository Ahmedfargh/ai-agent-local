use std::sync::Mutex;

use ort::{environment::Environment, session::Session, value::Tensor};
use tokenizers::{Tokenizer, TruncationParams};

use crate::config::{AgentSettings, EmbeddingConfig};
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;

pub struct NomicOnnxEmbedder {
    _env: Environment,
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    config: EmbeddingConfig,
}

impl NomicOnnxEmbedder {
    pub fn new(agent_setting: &AgentSettings) -> Self {
        let cfg = &agent_setting.embedding;

        let env = ort::init_from(&cfg.onnx_runtime_lib)
            .expect("Failed to load libonnxruntime.so")
            .with_name("nomic_embedder")
            .build()
            .expect("Failed to create ONNX environment");

        let session = Session::builder(&env)
            .expect("Can't init session builder")
            .with_intra_threads(cfg.intra_threads)
            .expect("Can't set intra_threads")
            .commit_from_file(cfg.model_path())
            .expect("Can't find the model file itself");

        let mut tokenizer =
            Tokenizer::from_file(cfg.tokenizer_path()).expect("Failed to load tokenizer.json");
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(Some(TruncationParams {
            max_length: cfg.max_seq_length,
            ..Default::default()
        }));

        Self {
            _env: env,
            session: Mutex::new(session),
            tokenizer,
            config: cfg.clone(),
        }
    }

    fn embed(&self, prefix: &str, text: &str) -> Result<Vec<f32>, String> {
        let encoding = self
            .tokenizer
            .encode(format!("{prefix}{text}"), true)
            .map_err(|e| format!("Tokenizer failed: {e}"))?;

        let seq_len = encoding.get_ids().len();
        if seq_len == 0 {
            return Err("Empty token sequence".into());
        }

        let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let attention_mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&m| m as i64)
            .collect();

        let input_tensor = Tensor::from_array(([1usize, seq_len], input_ids))
            .map_err(|e| format!("input_ids tensor error: {e}"))?;
        let mask_tensor = Tensor::from_array(([1usize, seq_len], attention_mask.clone()))
            .map_err(|e| format!("attention_mask tensor error: {e}"))?;

        let mut session = self.session.lock().map_err(|_| "Session lock poisoned")?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_tensor,
                "attention_mask" => mask_tensor,
            ])
            .map_err(|e| format!("ONNX run failed: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Extract output failed: {e}"))?;
        let hidden_dim = shape[2] as usize;

        // Mean pool over non-padded tokens
        let mut vec = vec![0.0_f32; hidden_dim];
        let mut count = 0.0_f32;
        for (t, &mask) in attention_mask.iter().enumerate() {
            if mask > 0 {
                count += 1.0;
                for (d, v) in vec.iter_mut().enumerate() {
                    *v += data[t * hidden_dim + d];
                }
            }
        }
        let denom = count.max(1e-9);
        vec.iter_mut().for_each(|v| *v /= denom);

        // LayerNorm + L2 normalize
        if self.config.apply_layer_norm {
            let mean = vec.iter().sum::<f32>() / hidden_dim as f32;
            let var = vec.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / hidden_dim as f32;
            let inv_std = 1.0 / (var + 1e-12_f32).sqrt();
            vec.iter_mut().for_each(|v| *v = (*v - mean) * inv_std);
        }

        vec.truncate(self.config.dimensions);

        if self.config.normalize {
            let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            vec.iter_mut().for_each(|v| *v /= norm);
        }

        Ok(vec)
    }
}

impl EmbeddingTrait for NomicOnnxEmbedder {
    fn embed_query(&self, query: &str) -> Result<Vec<f32>, String> {
        self.embed(&self.config.query_prefix, query)
    }

    fn embed_document(&self, doc: &str) -> Result<Vec<f32>, String> {
        self.embed(&self.config.document_prefix, doc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeds_query_and_doc() {
        let settings = AgentSettings::load_default().expect("load settings");
        let embedder = NomicOnnxEmbedder::new(&settings);
        let q = embedder.embed_query("What is Rust?").expect("embed_query");
        let d = embedder
            .embed_document("Rust is a systems programming language.")
            .expect("embed_document");
        assert_eq!(q.len(), 768);
        assert_eq!(d.len(), 768);
    }
}