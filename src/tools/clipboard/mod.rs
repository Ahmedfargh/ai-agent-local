use std::io::Write;
use std::process::{Command, Stdio};

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

pub struct ClipboardTool {
    max_chars: usize,
}

#[derive(Deserialize)]
struct ClipParams {
    action: String,
    #[serde(default)]
    text: String,
}

impl ClipboardTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

impl AiTool for ClipboardTool {
    fn name(&self) -> &str {
        "clipboard_tool"
    }

    fn schema(&self) -> String {
        "clipboard_tool(action: \"read\"|\"write\", text?: string) — read or write the system clipboard"
            .to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p: ClipParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for clipboard_tool: {e}"))?;

            match p.action.as_str() {
                "read" => {
                    let candidates: &[(&str, &[&str])] = &[
                        ("wl-paste", &["--no-newline"]),
                        ("xclip", &["-selection", "clipboard", "-o"]),
                        ("xsel", &["--clipboard", "--output"]),
                        ("pbpaste", &[]),
                    ];
                    for (bin, args) in candidates {
                        if let Ok(out) = Command::new(bin).args(*args).output() {
                            if out.status.success() {
                                let txt = String::from_utf8_lossy(&out.stdout);
                                return Ok(txt.chars().take(self.max_chars).collect());
                            }
                        }
                    }
                    Err("No clipboard utility found (tried wl-paste, xclip, xsel, pbpaste)".into())
                }
                "write" => {
                    let candidates: &[(&str, &[&str])] = &[
                        ("wl-copy", &[]),
                        ("xclip", &["-selection", "clipboard"]),
                        ("xsel", &["--clipboard", "--input"]),
                        ("pbcopy", &[]),
                    ];
                    for (bin, args) in candidates {
                        if let Ok(mut child) = Command::new(bin)
                            .args(*args)
                            .stdin(Stdio::piped())
                            .spawn()
                        {
                            if let Some(mut stdin) = child.stdin.take() {
                                let _ = stdin.write_all(p.text.as_bytes());
                            }
                            if child.wait().map(|s| s.success()).unwrap_or(false) {
                                return Ok(format!("Copied {} chars to clipboard.", p.text.len()));
                            }
                        }
                    }
                    Err("No clipboard utility found (tried wl-copy, xclip, xsel, pbcopy)".into())
                }
                other => Err(format!("Unknown action '{other}'. Use: read, write")),
            }
        })
    }
}
