use std::future::Future;
use std::pin::Pin;

pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;

pub trait AiTool: Send + Sync {
    fn name(&self) -> &str;
    fn schema(&self) -> String;
    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a>;
}
