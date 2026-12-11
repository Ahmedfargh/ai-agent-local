use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::config::DeviceExplorerConfig;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct DeviceExplorerTool {
    config: DeviceExplorerConfig,
    max_chars: usize,
}

#[derive(Deserialize)]
struct ExplorerParams {
    action: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default)]
    pattern: String,
    #[serde(default = "default_max_lines")]
    max_lines: usize,
}

fn default_path() -> String {
    ".".to_string()
}

fn default_max_lines() -> usize {
    80
}

impl DeviceExplorerTool {
    pub fn new(config: DeviceExplorerConfig, max_chars: usize) -> Self {
        Self { config, max_chars }
    }

    fn resolve_path(&self, raw: &str) -> Result<PathBuf, String> {
        let root = fs::canonicalize(&self.config.root_dir)
            .map_err(|e| format!("Invalid root_dir '{}': {e}", self.config.root_dir))?;
        let candidate = if Path::new(raw).is_absolute() {
            PathBuf::from(raw)
        } else {
            Path::new(".").join(raw)
        };
        let resolved = fs::canonicalize(&candidate)
            .map_err(|e| format!("Path not accessible '{}': {e}", candidate.display()))?;

        if !resolved.starts_with(&root) {
            return Err(format!(
                "Path '{}' is outside allowed root '{}'",
                resolved.display(),
                root.display()
            ));
        }
        Ok(resolved)
    }

    fn list_dir(&self, path: &Path) -> Result<String, String> {
        let mut lines = Vec::new();
        let entries = fs::read_dir(path)
            .map_err(|e| format!("Failed to read dir '{}': {e}", path.display()))?;

        for entry in entries.flatten().take(self.config.max_entries) {
            let name = entry.file_name().to_string_lossy().to_string();
            let meta = entry.metadata();
            let desc = match meta {
                Ok(m) if m.is_dir() => format!("[dir]  {name}/"),
                Ok(m) => format!("[file] {name} ({} bytes)", m.len()),
                Err(_) => format!("[?]    {name}"),
            };
            lines.push(desc);
        }
        lines.sort();
        Ok(format!("Directory: {}\n{}", path.display(), lines.join("\n")))
    }

    fn stat_path(&self, path: &Path) -> Result<String, String> {
        let meta = fs::symlink_metadata(path)
            .map_err(|e| format!("Failed to stat '{}': {e}", path.display()))?;
        let kind = if meta.is_dir() {
            "directory"
        } else if meta.is_symlink() {
            "symlink"
        } else {
            "file"
        };
        Ok(format!(
            "Path: {}\nType: {kind}\nSize: {} bytes\nReadonly: {}{}",
            path.display(),
            meta.len(),
            meta.permissions().readonly(),
            if meta.is_dir() {
                "\nNote: directory entry metadata is 4096 bytes; use device_diagnose(action: \"disk_usage\", path: \"...\") to measure recursive folder sizes."
            } else {
                ""
            }
        ))
    }

    fn read_file(&self, path: &Path, max_lines: usize) -> Result<String, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        let preview_bytes = &bytes[..bytes.len().min(self.max_chars.saturating_mul(2))];
        let text = String::from_utf8_lossy(preview_bytes);
        let lines: Vec<&str> = text.lines().take(max_lines.max(1)).collect();
        Ok(format!("File: {}\n{}", path.display(), lines.join("\n")))
    }

    fn find_entries(&self, root: &Path, pattern: &str) -> Result<String, String> {
        let needle = pattern.to_lowercase();
        let mut matches = Vec::new();
        walk_dir(
            root,
            &needle,
            0,
            self.config.max_depth,
            self.config.max_entries,
            &mut matches,
        );
        Ok(format!(
            "Matches in {} ({}):\n{}",
            root.display(),
            matches.len(),
            matches.join("\n")
        ))
    }
}

impl AiTool for DeviceExplorerTool {
    fn name(&self) -> &str {
        "device_explorer"
    }

    fn schema(&self) -> String {
        "device_explorer(action: \"list\"|\"stat\"|\"read\"|\"find\", path: string, pattern?: string, max_lines?: number) — explore directories, inspect file metadata, read files, and search paths".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: ExplorerParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for device_explorer: {e}"))?;
            let path = self.resolve_path(&parsed.path)?;

            let out = match parsed.action.as_str() {
                "list" => self.list_dir(&path)?,
                "stat" => self.stat_path(&path)?,
                "read" => self.read_file(&path, parsed.max_lines)?,
                "find" => self.find_entries(&path, &parsed.pattern)?,
                other => {
                    return Err(format!(
                        "Unknown action '{other}'. Use: list, stat, read, find"
                    ));
                }
            };

            Ok(out.chars().take(self.max_chars).collect())
        })
    }
}

fn walk_dir(
    dir: &Path,
    needle: &str,
    depth: usize,
    max_depth: usize,
    max_entries: usize,
    out: &mut Vec<String>,
) {
    if depth > max_depth || out.len() >= max_entries {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= max_entries {
            break;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if needle.is_empty() || name.to_lowercase().contains(needle) {
            out.push(path.display().to_string());
        }
        if path.is_dir() && !name.starts_with('.') && name != "target" {
            walk_dir(&path, needle, depth + 1, max_depth, max_entries, out);
        }
    }
}
