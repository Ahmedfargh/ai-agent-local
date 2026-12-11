use std::path::PathBuf;
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

pub struct GitTool {
    working_dir: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize)]
struct GitParams {
    action: String,
    #[serde(default)]
    args: String,
}

impl GitTool {
    pub fn new(working_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        Self {
            working_dir: working_dir.into(),
            max_chars,
        }
    }
}

impl AiTool for GitTool {
    fn name(&self) -> &str {
        "git_tool"
    }

    fn schema(&self) -> String {
        "git_tool(action: \"status\"|\"diff\"|\"log\"|\"branch\", args?: string) — inspect local git repository state"
            .to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<GitParams>(params).unwrap_or(GitParams {
                action: params.trim().to_string(),
                args: String::new(),
            });

            let base_args: Vec<&str> = match p.action.trim() {
                "status" => vec!["status", "--short"],
                "diff" => vec!["diff", "--stat"],
                "log" => vec!["log", "--oneline", "-n", "10"],
                "branch" => vec!["branch", "-a"],
                other => {
                    return Err(format!(
                        "Unknown git action '{other}'. Use: status, diff, log, branch"
                    ));
                }
            };

            let mut cmd = Command::new("git");
            cmd.args(base_args).current_dir(&self.working_dir);
            if !p.args.trim().is_empty() {
                cmd.args(p.args.split_whitespace());
            }

            let out = cmd.output().map_err(|e| format!("git failed: {e}"))?;
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            Ok(text.chars().take(self.max_chars).collect())
        })
    }
}
