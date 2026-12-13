use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{run_blocking_cmd};

pub struct NotifyTool;

#[derive(Deserialize, Default)]
struct NotifyParams {
    #[serde(default)]
    title: String,
    #[serde(default)]
    body: String,
    #[serde(default = "default_urgency")]
    urgency: String,
}

fn default_urgency() -> String {
    "normal".to_string()
}

impl NotifyTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NotifyTool {
    fn default() -> Self {
        Self::new()
    }
}

impl AiTool for NotifyTool {
    fn name(&self) -> &str {
        "notify_tool"
    }

    fn schema(&self) -> String {
        "notify_tool(title: string, body?: string, urgency?: \"low\"|\"normal\"|\"critical\") — send Linux desktop notification".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<NotifyParams>(params).unwrap_or_else(|_| NotifyParams {
                title: "rust-ai".into(),
                body: params.trim().to_string(),
                urgency: default_urgency(),
            });

            let title = p.title.trim();
            if title.is_empty() {
                return Err("Missing 'title' for notify_tool".into());
            }

            let urgency = match p.urgency.trim().to_ascii_lowercase().as_str() {
                "low" => "low",
                "critical" => "critical",
                _ => "normal",
            };

            let mut cmd = Command::new("notify-send");
            cmd.args(["-u", urgency, "--", title]);
            if !p.body.trim().is_empty() {
                cmd.arg(p.body.trim());
            }

            let out = run_blocking_cmd(cmd).await?;

            if out.status.success() {
                Ok(format!("Notification sent ({urgency}): {title}"))
            } else {
                let err = String::from_utf8_lossy(&out.stderr);
                Err(format!("notify-send failed: {}", err.trim()))
            }
        })
    }
}
