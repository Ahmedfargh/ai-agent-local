use std::future::Future;
use std::pin::Pin;

use futures_util::Stream;

pub type BoxStream<'a, T> = Pin<Box<dyn Stream<Item = T> + Send + 'a>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub system_prompt: String,
    pub messages: Vec<(ChatRole, String)>,
    pub max_output_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub enable_thinking: bool,
    pub stop_tokens: Vec<String>,
    pub images: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct StreamDelta {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
}

pub trait InterfenceEngine {
    type Error;

    fn load_model(&mut self) -> impl Future<Output = Result<bool, Self::Error>> + Send;
    fn infer(
        &self,
        req: InferenceRequest,
    ) -> impl Future<Output = Result<BoxStream<'_, Result<StreamDelta, Self::Error>>, Self::Error>> + Send;
}
