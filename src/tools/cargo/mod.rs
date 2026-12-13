use std::path::PathBuf;
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct CargoTool {
    working_dir: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct CargoParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    test_name: String,
    #[serde(default)]
    package: String,
}

fn default_action() -> String {
    "check".to_string()
}

impl CargoTool {
    pub fn new(working_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        Self {
            working_dir: working_dir.into(),
            max_chars,
        }
    }
}

fn is_safe_ident(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':'))
}

impl AiTool for CargoTool {
    fn name(&self) -> &str {
        "cargo_tool"
    }

    fn schema(&self) -> String {
        "cargo_tool(action?: \"check\"|\"test\"|\"clippy\"|\"fmt\", test_name?: string, package?: string) — run Rust check/test/clippy/fmt in workspace".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<CargoParams>(params).unwrap_or_else(|_| CargoParams {
                action: if params.trim().is_empty() {
                    default_action()
                } else {
                    params.trim().to_string()
                },
                ..Default::default()
            });

            if !p.package.trim().is_empty() && !is_safe_ident(p.package.trim()) {
                return Err("Invalid package identifier".into());
            }
            if !p.test_name.trim().is_empty() && !is_safe_ident(p.test_name.trim()) {
                return Err("Invalid test_name identifier".into());
            }

            let mut cmd = Command::new("cargo");
            cmd.current_dir(&self.working_dir);

            match p.action.as_str() {
                "check" => {
                    cmd.args(["check", "--all-targets", "--message-format=short"]);
                    if !p.package.trim().is_empty() {
                        cmd.args(["-p", p.package.trim()]);
                    }
                }
                "clippy" => {
                    cmd.args(["clippy", "--all-targets", "--message-format=short"]);
                    if !p.package.trim().is_empty() {
                        cmd.args(["-p", p.package.trim()]);
                    }
                }
                "test" => {
                    cmd.arg("test");
                    if !p.package.trim().is_empty() {
                        cmd.args(["-p", p.package.trim()]);
                    }
                    if !p.test_name.trim().is_empty() {
                        cmd.arg(p.test_name.trim());
                    }
                }
                "fmt" => {
                    cmd.args(["fmt", "--check"]);
                }
                other => {
                    return Err(format!(
                        "Unknown cargo_tool action '{other}'. Use: check, test, clippy, fmt"
                    ))
                }
            }

            let out = run_blocking_cmd(cmd).await?;

            let code = out.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let combined = format!(
                "exit_code: {code}\n{}{}",
                if stdout.trim().is_empty() {
                    String::new()
                } else {
                    format!("{}\n", stdout.trim())
                },
                stderr.trim()
            );
            Ok(clamp_output(combined.trim(), self.max_chars))
        })
    }
}
