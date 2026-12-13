use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct ArchiveTool {
    working_dir: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct ArchiveParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    archive: String,
    #[serde(default)]
    dest: String,
    #[serde(default)]
    sources: Vec<String>,
}

fn default_action() -> String {
    "list".to_string()
}

impl ArchiveTool {
    pub fn new(working_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        Self {
            working_dir: working_dir.into(),
            max_chars,
        }
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw.trim());
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.working_dir.join(p)
        }
    }
}

fn is_zip(path: &Path) -> bool {
    path.to_string_lossy().to_ascii_lowercase().ends_with(".zip")
}

fn has_unsafe_entry(listing: &str) -> Option<String> {
    for line in listing.lines() {
        let entry = line.trim();
        if entry.is_empty() {
            continue;
        }
        let p = Path::new(entry);
        if p.is_absolute()
            || p.components().any(|c| matches!(c, Component::ParentDir))
        {
            return Some(entry.to_string());
        }
    }
    None
}

impl AiTool for ArchiveTool {
    fn name(&self) -> &str {
        "archive_tool"
    }

    fn schema(&self) -> String {
        "archive_tool(action: \"list\"|\"extract\"|\"create\", archive: string, dest?: string, sources?: [string]) — list, extract, or create .zip/.tar.gz archives".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p: ArchiveParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for archive_tool: {e}"))?;

            if p.archive.trim().is_empty() {
                return Err("Missing 'archive' path".into());
            }

            let archive_path = self.resolve_path(&p.archive);
            let archive_str = archive_path.to_string_lossy().to_string();

            let output = match p.action.as_str() {
                "list" => {
                    if !archive_path.exists() {
                        return Err(format!("Archive not found: {}", archive_path.display()));
                    }
                    let cmd = if is_zip(&archive_path) {
                        let mut c = Command::new("unzip");
                        c.args(["-l", &archive_str]);
                        c
                    } else {
                        let mut c = Command::new("tar");
                        c.args(["-tf", &archive_str]);
                        c
                    };
                    let out = run_blocking_cmd(cmd).await?;
                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
                    }
                    String::from_utf8_lossy(&out.stdout).trim().to_string()
                }
                "extract" => {
                    if !archive_path.exists() {
                        return Err(format!("Archive not found: {}", archive_path.display()));
                    }
                    let inspect_cmd = if is_zip(&archive_path) {
                        let mut c = Command::new("unzip");
                        c.args(["-Z1", &archive_str]);
                        c
                    } else {
                        let mut c = Command::new("tar");
                        c.args(["-tf", &archive_str]);
                        c
                    };
                    let entries = run_blocking_cmd(inspect_cmd).await?;
                    if !entries.status.success() {
                        return Err(String::from_utf8_lossy(&entries.stderr).trim().to_string());
                    }
                    let listing = String::from_utf8_lossy(&entries.stdout);
                    if let Some(bad) = has_unsafe_entry(&listing) {
                        return Err(format!("Unsafe path inside archive rejected: {bad}"));
                    }

                    let dest_dir = if p.dest.trim().is_empty() {
                        let stem = archive_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("extracted");
                        self.working_dir.join(stem)
                    } else {
                        self.resolve_path(&p.dest)
                    };
                    fs::create_dir_all(&dest_dir)
                        .map_err(|e| format!("Cannot create dest dir '{}': {e}", dest_dir.display()))?;
                    let dest_str = dest_dir.to_string_lossy().to_string();

                    let extract_cmd = if is_zip(&archive_path) {
                        let mut c = Command::new("unzip");
                        c.args(["-o", &archive_str, "-d", &dest_str]);
                        c
                    } else {
                        let mut c = Command::new("tar");
                        c.args(["-xf", &archive_str, "-C", &dest_str]);
                        c
                    };
                    let out = run_blocking_cmd(extract_cmd).await?;

                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
                    }
                    format!(
                        "Extracted {} to {} ({} entries)",
                        archive_path.display(),
                        dest_dir.display(),
                        listing.lines().count()
                    )
                }
                "create" => {
                    if p.sources.is_empty() {
                        return Err("Provide non-empty 'sources' array for create".into());
                    }
                    if let Some(parent) = archive_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)
                                .map_err(|e| format!("Failed to create parent dir: {e}"))?;
                        }
                    }
                    let create_cmd = if is_zip(&archive_path) {
                        let mut cmd = Command::new("zip");
                        cmd.current_dir(&self.working_dir)
                            .arg("-r")
                            .arg(&archive_str);
                        for src in &p.sources {
                            cmd.arg(src);
                        }
                        cmd
                    } else {
                        let mut cmd = Command::new("tar");
                        cmd.current_dir(&self.working_dir)
                            .args(["-czf", &archive_str]);
                        for src in &p.sources {
                            cmd.arg(src);
                        }
                        cmd
                    };
                    let out = run_blocking_cmd(create_cmd).await?;

                    if !out.status.success() {
                        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
                    }
                    format!("Created archive: {}", archive_path.display())
                }
                other => {
                    return Err(format!(
                        "Unknown archive_tool action '{other}'. Use: list, extract, create"
                    ))
                }
            };

            Ok(clamp_output(&output, self.max_chars))
        })
    }
}
