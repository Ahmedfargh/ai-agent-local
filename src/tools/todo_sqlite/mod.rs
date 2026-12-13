use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct TodoSqliteTool {
    db_path: PathBuf,
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct TodoParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    tag: String,
    id: Option<i64>,
    #[serde(default)]
    key: String,
    #[serde(default)]
    value: String,
}

fn default_action() -> String {
    "list".to_string()
}

impl TodoSqliteTool {
    pub fn new(history_dir: impl Into<PathBuf>, max_chars: usize) -> Self {
        let mut dir = history_dir.into();
        dir.push("agent_tasks.db");
        Self {
            db_path: dir,
            max_chars,
        }
    }

    async fn run_sql(&self, sql: &str, json_mode: bool) -> Result<String, String> {
        if let Some(parent) = self.db_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create db directory: {e}"))?;
        }
        let init_sql = "CREATE TABLE IF NOT EXISTS todos(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, tag TEXT NOT NULL DEFAULT 'general', done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);\nCREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);\n";
        let full_sql = format!("{init_sql}{sql}");

        let mut cmd = Command::new("sqlite3");
        if json_mode {
            cmd.arg("-json");
        }
        cmd.arg(&self.db_path).arg(&full_sql);
        let out = run_blocking_cmd(cmd).await?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("sqlite3 error: {}", err.trim()));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

fn sql_quote(raw: &str) -> Result<String, String> {
    if raw.contains('\0') {
        return Err("NUL bytes are not allowed in SQL string values".into());
    }
    Ok(format!("'{}'", raw.replace('\'', "''")))
}

impl AiTool for TodoSqliteTool {
    fn name(&self) -> &str {
        "todo_tool"
    }

    fn schema(&self) -> String {
        "todo_tool(action?: \"add\"|\"list\"|\"done\"|\"delete\"|\"kv_set\"|\"kv_get\", title?: string, tag?: string, id?: number, key?: string, value?: string) — persistent SQLite todo list & KV store".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<TodoParams>(params).unwrap_or_else(|_| TodoParams {
                action: if params.trim().is_empty() {
                    "list".into()
                } else {
                    params.trim().into()
                },
                ..Default::default()
            });

            let result = match p.action.as_str() {
                "add" => {
                    let title = p.title.trim();
                    if title.is_empty() {
                        return Err("Missing 'title' for todo_tool action=add".into());
                    }
                    let tag = if p.tag.trim().is_empty() {
                        "general"
                    } else {
                        p.tag.trim()
                    };
                    let sql = format!(
                        "INSERT INTO todos(title, tag) VALUES({}, {}); SELECT id, title, tag, done, created_at FROM todos WHERE id = last_insert_rowid();",
                        sql_quote(title)?,
                        sql_quote(tag)?
                    );
                    self.run_sql(&sql, true).await?
                }
                "list" => {
                    let sql = if p.tag.trim().is_empty() {
                        "SELECT id, title, tag, done, created_at FROM todos ORDER BY done ASC, id DESC LIMIT 50;".to_string()
                    } else {
                        format!(
                            "SELECT id, title, tag, done, created_at FROM todos WHERE tag = {} ORDER BY done ASC, id DESC LIMIT 50;",
                            sql_quote(p.tag.trim())?
                        )
                    };
                    let out = self.run_sql(&sql, true).await?;
                    if out.is_empty() { "[]".into() } else { out }
                }
                "done" => {
                    let id = p.id.ok_or("Missing 'id' for todo_tool action=done")?;
                    let sql = format!(
                        "UPDATE todos SET done = 1 WHERE id = {id}; SELECT id, title, tag, done FROM todos WHERE id = {id};"
                    );
                    let out = self.run_sql(&sql, true).await?;
                    if out.is_empty() {
                        format!("No todo found with id={id}")
                    } else {
                        out
                    }
                }
                "delete" => {
                    let id = p.id.ok_or("Missing 'id' for todo_tool action=delete")?;
                    let sql = format!(
                        "DELETE FROM todos WHERE id = {id}; SELECT changes() AS deleted;"
                    );
                    self.run_sql(&sql, true).await?
                }
                "kv_set" => {
                    let key = p.key.trim();
                    if key.is_empty() {
                        return Err("Missing 'key' for kv_set".into());
                    }
                    let sql = format!(
                        "INSERT OR REPLACE INTO kv(key, value, updated_at) VALUES({}, {}, CURRENT_TIMESTAMP); SELECT key, value, updated_at FROM kv WHERE key = {};",
                        sql_quote(key)?,
                        sql_quote(&p.value)?,
                        sql_quote(key)?
                    );
                    self.run_sql(&sql, true).await?
                }
                "kv_get" => {
                    let sql = if p.key.trim().is_empty() {
                        "SELECT key, value, updated_at FROM kv ORDER BY key LIMIT 50;".to_string()
                    } else {
                        format!(
                            "SELECT key, value, updated_at FROM kv WHERE key = {};",
                            sql_quote(p.key.trim())?
                        )
                    };
                    let out = self.run_sql(&sql, true).await?;
                    if out.is_empty() { "[]".into() } else { out }
                }
                other => {
                    return Err(format!(
                        "Unknown todo_tool action '{other}'. Use: add, list, done, delete, kv_set, kv_get"
                    ))
                }
            };

            Ok(clamp_output(&result, self.max_chars))
        })
    }
}
