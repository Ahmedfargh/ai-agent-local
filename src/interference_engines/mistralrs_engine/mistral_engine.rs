use crate::config::ModelConfig;
use crate::interference_engines::interfernce_interface::{BoxStream, InterfenceEngine};
use mistralrs::{GgufModelBuilder, RequestBuilder, Response};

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

    async fn infer(&self, data: RequestBuilder) -> Result<BoxStream<'_, Response>, Self::Error> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| "Model is not loaded; call load_model() first".to_string())?;

        let stream = model
            .stream_chat_request(data)
            .await
            .map_err(|e| e.to_string())?;

        Ok(Box::pin(stream))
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
