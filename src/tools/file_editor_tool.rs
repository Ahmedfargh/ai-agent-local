use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

pub struct FileEditorTool {
    working_dir: PathBuf,
}

#[derive(Deserialize)]
struct EditorParams {
    action: String,
    path: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    target: String,
    #[serde(default)]
    replacement: String,
}

impl FileEditorTool {
    pub fn new(working_dir: impl Into<PathBuf>) -> Self {
        Self {
            working_dir: working_dir.into(),
        }
    }

    fn resolve_scoped(&self, raw: &str) -> Result<PathBuf, String> {
        let root = fs::canonicalize(&self.working_dir)
            .map_err(|e| format!("Invalid working_dir '{}': {e}", self.working_dir.display()))?;
        let rel = Path::new(raw);
        if rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, Component::ParentDir))
        {
            return Err("Path must be relative inside working_dir without '..'".into());
        }
        let target = root.join(rel);
        if let Ok(canon) = fs::canonicalize(&target) {
            if !canon.starts_with(&root) {
                return Err("Resolved path escapes working_dir".into());
            }
        }
        Ok(target)
    }
}

impl AiTool for FileEditorTool {
    fn name(&self) -> &str {
        "file_editor"
    }

    fn schema(&self) -> String {
        "file_editor(action: \"write\"|\"patch\", path: string, content?: string, target?: string, replacement?: string) — write or patch files inside working_dir".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p: EditorParams = serde_json::from_str(params)
                .map_err(|e| format!("Invalid JSON params for file_editor: {e}"))?;
            let path = self.resolve_scoped(&p.path)?;

            match p.action.as_str() {
                "write" => {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(&path, &p.content).map_err(|e| e.to_string())?;
                    Ok(format!("Wrote {} bytes to '{}'.", p.content.len(), p.path))
                }
                "patch" => {
                    let existing = fs::read_to_string(&path).map_err(|e| e.to_string())?;
                    let count = existing.matches(&p.target).count();
                    if count == 0 {
                        return Err(format!("Target text not found in '{}'", p.path));
                    }
                    if count > 1 {
                        return Err(format!(
                            "Target text matched {count} times in '{}'; provide a more specific target",
                            p.path
                        ));
                    }
                    let updated = existing.replacen(&p.target, &p.replacement, 1);
                    fs::write(&path, updated).map_err(|e| e.to_string())?;
                    Ok(format!("Patched '{}'.", p.path))
                }
                other => Err(format!("Unknown action '{other}'. Use: write, patch")),
            }
        })
    }
}
