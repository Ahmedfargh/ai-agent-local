use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct PdfReaderTool {
    working_dir: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct PdfParams {
    #[serde(default)]
    path: String,
    first_page: Option<u32>,
    last_page: Option<u32>,
    #[serde(default)]
    info_only: bool,
}

impl PdfReaderTool {
    pub fn new(working_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        Self {
            working_dir: working_dir.into(),
            max_chars,
        }
    }

    fn resolve_pdf(&self, raw: &str) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Missing 'path' to PDF file".into());
        }
        let candidate = Path::new(trimmed);
        let full = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.working_dir.join(candidate)
        };
        if !full.exists() || !full.is_file() {
            return Err(format!("PDF file not found: {}", full.display()));
        }
        Ok(full)
    }
}

impl AiTool for PdfReaderTool {
    fn name(&self) -> &str {
        "pdf_reader"
    }

    fn schema(&self) -> String {
        "pdf_reader(path: string, first_page?: number, last_page?: number, info_only?: boolean) — extract text or metadata from a local PDF".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<PdfParams>(params).unwrap_or_else(|_| PdfParams {
                path: params.trim().to_string(),
                ..Default::default()
            });

            let path = self.resolve_pdf(&p.path)?;
            let path_str = path.to_string_lossy().to_string();

            if p.info_only {
                let meta_len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let mut info_cmd = Command::new("pdfinfo");
                info_cmd.arg(&path_str);
                if let Ok(out) = run_blocking_cmd(info_cmd).await {
                    if out.status.success() {
                        let text = String::from_utf8_lossy(&out.stdout);
                        return Ok(clamp_output(
                            &format!("size_bytes: {meta_len}\n{text}"),
                            self.max_chars,
                        ));
                    }
                }
                return Ok(format!(
                    "path: {}\nsize_bytes: {meta_len}\n(pdfinfo unavailable)",
                    path.display()
                ));
            }

            let mut cmd = Command::new("pdftotext");
            cmd.arg("-layout");
            if let Some(first) = p.first_page {
                cmd.args(["-f", &first.to_string()]);
            }
            if let Some(last) = p.last_page {
                cmd.args(["-l", &last.to_string()]);
            }
            cmd.args([&path_str, "-"]);

            let out = run_blocking_cmd(cmd).await?;

            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("pdftotext failed: {}", err.trim()));
            }

            let text = String::from_utf8_lossy(&out.stdout);
            if text.trim().is_empty() {
                return Ok("PDF contains no extractable text (might be scanned/image-only).".into());
            }
            Ok(clamp_output(text.trim(), self.max_chars))
        })
    }
}
