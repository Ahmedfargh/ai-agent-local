use std::future::Future;
use std::pin::Pin;
use std::process::{Command, Output};
use std::sync::OnceLock;
use std::time::Duration;

pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;

pub trait AiTool: Send + Sync {
    fn name(&self) -> &str;
    fn schema(&self) -> String;
    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a>;
}

pub fn clamp_output(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let clipped: String = text.chars().take(max_chars).collect();
    format!("{clipped}\n... [truncated]")
}

pub fn shared_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

pub async fn run_blocking_cmd(mut cmd: Command) -> Result<Output, String> {
    tokio::task::spawn_blocking(move || cmd.output())
        .await
        .map_err(|e| format!("Task join error: {e}"))?
        .map_err(|e| format!("Command execution failed: {e}"))
}
