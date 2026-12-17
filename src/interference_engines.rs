pub mod interfernce_interface;
pub mod llamacpp_engine;
pub mod mistralrs_engine;

use crate::config::ModelConfig;
use crate::interference_engines::interfernce_interface::{
    BoxStream, InferenceRequest, InterfenceEngine, StreamDelta,
};
use crate::interference_engines::llamacpp_engine::LlamaCppEngine;
use crate::interference_engines::mistralrs_engine::mistral_engine::MistralEngine;

pub enum ActiveEngine {
    Mistral(MistralEngine),
    LlamaCpp(LlamaCppEngine),
}

impl ActiveEngine {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        if cfg.engine.eq_ignore_ascii_case("llamacpp") {
            Self::LlamaCpp(LlamaCppEngine::from_config(cfg))
        } else {
            Self::Mistral(MistralEngine::from_config(cfg))
        }
    }
}

impl InterfenceEngine for ActiveEngine {
    type Error = String;

    async fn load_model(&mut self) -> Result<bool, Self::Error> {
        match self {
            Self::Mistral(e) => e.load_model().await,
            Self::LlamaCpp(e) => e.load_model().await,
        }
    }

    async fn infer(
        &self,
        req: InferenceRequest,
    ) -> Result<BoxStream<'_, Result<StreamDelta, Self::Error>>, Self::Error> {
        match self {
            Self::Mistral(e) => e.infer(req).await,
            Self::LlamaCpp(e) => e.infer(req).await,
        }
    }
}
