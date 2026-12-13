use std::future::Future;
use std::pin::Pin;

pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;

/// Core contract implemented by every agent tool.
pub trait AiTool: Send + Sync {
    fn name(&self) -> &str;
    fn schema(&self) -> String;
    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a>;
}

/// Narrow abstraction for rendering JavaScript-heavy pages (ISP + DIP).
pub trait DomRenderer: Send + Sync {
    fn render_dom<'a>(&'a self, url: &'a str) -> ToolFuture<'a>;
    fn render_raw_html<'a>(&'a self, url: &'a str) -> ToolFuture<'a>;
}
