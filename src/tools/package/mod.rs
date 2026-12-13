use std::fs;
use std::path::Path;
use std::process::Command;

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct PackageTool {
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct PackageParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    query: String,
}

fn default_action() -> String {
    "cache".to_string()
}

impl PackageTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

fn validate_pkg_query(q: &str) -> Result<&str, String> {
    let t = q.trim();
    if t.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
    {
        Ok(t)
    } else {
        Err(format!("Invalid package query characters in '{t}'"))
    }
}

async fn run_read_cmd(prog: &str, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new(prog);
    cmd.args(args);
    let out = run_blocking_cmd(cmd).await?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() {
        Ok(if stdout.is_empty() { "(none)".into() } else { stdout })
    } else if !stdout.is_empty() {
        Ok(stdout)
    } else if !stderr.is_empty() {
        Err(stderr)
    } else {
        Ok("(no matching packages)".into())
    }
}

impl AiTool for PackageTool {
    fn name(&self) -> &str {
        "package_tool"
    }

    fn schema(&self) -> String {
        "package_tool(action?: \"search\"|\"info\"|\"installed\"|\"orphans\"|\"cache\", query?: string) — inspect Arch/Linux packages and pacman cache (read-only)".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<PackageParams>(params).unwrap_or_else(|_| {
                PackageParams {
                    action: params.trim().to_string(),
                    ..Default::default()
                }
            });

            let has_pacman = Path::new("/usr/bin/pacman").exists();
            let has_dpkg = Path::new("/usr/bin/dpkg-query").exists();

            let result = if has_pacman {
                match p.action.as_str() {
                    "search" => {
                        let q = validate_pkg_query(&p.query)?;
                        if q.is_empty() {
                            return Err("Missing 'query' for package search".into());
                        }
                        run_read_cmd("pacman", &["-Ss", q]).await?
                    }
                    "info" => {
                        let q = validate_pkg_query(&p.query)?;
                        if q.is_empty() {
                            return Err("Missing 'query' for package info".into());
                        }
                        match run_read_cmd("pacman", &["-Qi", q]).await {
                            Ok(res) => res,
                            Err(_) => run_read_cmd("pacman", &["-Si", q]).await?,
                        }
                    }
                    "installed" => {
                        let q = validate_pkg_query(&p.query)?;
                        if q.is_empty() {
                            run_read_cmd("pacman", &["-Q"]).await?
                        } else {
                            run_read_cmd("pacman", &["-Qs", q]).await?
                        }
                    }
                    "orphans" => run_read_cmd("pacman", &["-Qdt"]).await?,
                    "cache" => {
                        let cache_dir = Path::new("/var/cache/pacman/pkg");
                        let (files, bytes) = dir_stats(cache_dir);
                        let foreign = run_read_cmd("pacman", &["-Qm"])
                            .await
                            .map(|s| if s == "(none)" { 0 } else { s.lines().count() })
                            .unwrap_or(0);
                        let total_installed = run_read_cmd("pacman", &["-Q"])
                            .await
                            .map(|s| s.lines().count())
                            .unwrap_or(0);
                        format!(
                            "pacman_cache: {:.2} GB ({files} files in /var/cache/pacman/pkg)\ninstalled_packages: {total_installed}\nforeign_aur_packages: {foreign}",
                            bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                        )
                    }
                    other => {
                        return Err(format!(
                            "Unknown package_tool action '{other}'. Use: search, info, installed, orphans, cache"
                        ))
                    }
                }
            } else if has_dpkg {
                match p.action.as_str() {
                    "search" => {
                        let q = validate_pkg_query(&p.query)?;
                        run_read_cmd("apt-cache", &["search", q]).await?
                    }
                    "info" => {
                        let q = validate_pkg_query(&p.query)?;
                        run_read_cmd("apt-cache", &["show", q]).await?
                    }
                    "installed" => {
                        let q = validate_pkg_query(&p.query)?;
                        if q.is_empty() {
                            run_read_cmd("dpkg-query", &["-W", "-f=${Package}\t${Version}\n"]).await?
                        } else {
                            run_read_cmd("dpkg-query", &["-l", &format!("*{q}*")]).await?
                        }
                    }
                    _ => return Err("Supported actions on Debian/Ubuntu: search, info, installed".into()),
                }
            } else {
                return Err("Neither pacman nor dpkg-query found on this system".into());
            };

            Ok(clamp_output(&result, self.max_chars))
        })
    }
}

fn dir_stats(dir: &Path) -> (usize, u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut count = 0;
    let mut bytes = 0;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                count += 1;
                bytes += meta.len();
            }
        }
    }
    (count, bytes)
}
