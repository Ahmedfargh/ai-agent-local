use std::process::Command;

use crate::config::CommandToolsConfig;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct CommandTool {
    config: CommandToolsConfig,
    max_chars: usize,
}

impl CommandTool {
    pub fn new(config: CommandToolsConfig, max_chars: usize) -> Self {
        Self { config, max_chars }
    }
}

impl AiTool for CommandTool {
    fn name(&self) -> &str {
        "command_tools"
    }

    fn schema(&self) -> String {
        format!(
            "command_tools(command: string) — allowed: [{}]",
            self.config.allowed_commands.join(", ")
        )
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let cmd = serde_json::from_str::<serde_json::Value>(params)
                .ok()
                .and_then(|v| v.get("command")?.as_str().map(str::to_string))
                .unwrap_or_else(|| params.trim().to_string());

            let cmd = cmd.trim();
            if cmd.is_empty() {
                return Err("Empty command".into());
            }
            if self.config.blocked_patterns.iter().any(|p| cmd.contains(p)) {
                return Err(format!("Blocked command: {cmd}"));
            }
            if !self
                .config
                .allowed_commands
                .iter()
                .any(|a| cmd == a || cmd.starts_with(&format!("{a} ")))
            {
                return Err(format!("Command not allowed: {cmd}"));
            }

            let mut parts = cmd.split_whitespace();
            let prog = parts.next().ok_or("Empty command")?;
            let out = Command::new(prog)
                .args(parts)
                .current_dir(&self.config.working_dir)
                .output()
                .map_err(|e| e.to_string())?;

            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            Ok(text.chars().take(self.max_chars).collect())
        })
    }
}
