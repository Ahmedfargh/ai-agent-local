use std::fs;
use std::process::Command;

use serde::Deserialize;
use sysinfo::{ProcessRefreshKind, RefreshKind, System, UpdateKind};

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd};

pub struct ProcessTool {
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct ProcessParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    query: String,
    pid: Option<u32>,
    #[serde(default = "default_lines")]
    lines: usize,
}

fn default_action() -> String {
    "find".to_string()
}

fn default_lines() -> usize {
    40
}

impl ProcessTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

fn valid_unit_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '@'))
}

impl AiTool for ProcessTool {
    fn name(&self) -> &str {
        "process_tool"
    }

    fn schema(&self) -> String {
        "process_tool(action?: \"find\"|\"pid\"|\"unit_logs\"|\"units\", query?: string, pid?: number, lines?: number) — inspect processes by name/PID and systemd unit logs".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<ProcessParams>(params).unwrap_or_else(|_| {
                let s = params.trim();
                if let Ok(pid) = s.parse::<u32>() {
                    ProcessParams {
                        action: "pid".into(),
                        pid: Some(pid),
                        ..Default::default()
                    }
                } else {
                    ProcessParams {
                        action: "find".into(),
                        query: s.into(),
                        ..Default::default()
                    }
                }
            });

            let result = match p.action.as_str() {
                "find" => {
                    let sys = System::new_with_specifics(
                        RefreshKind::nothing().with_processes(
                            ProcessRefreshKind::nothing()
                                .with_memory()
                                .with_cpu()
                                .with_cmd(UpdateKind::OnlyIfNotSet),
                        ),
                    );
                    let q = p.query.trim().to_ascii_lowercase();
                    let mut rows: Vec<(u64, String)> = sys
                        .processes()
                        .values()
                        .filter(|proc_| {
                            if q.is_empty() {
                                true
                            } else {
                                let name = proc_.name().to_string_lossy().to_ascii_lowercase();
                                let cmd = proc_
                                    .cmd()
                                    .iter()
                                    .map(|s| s.to_string_lossy())
                                    .collect::<Vec<_>>()
                                    .join(" ")
                                    .to_ascii_lowercase();
                                name.contains(&q) || cmd.contains(&q)
                            }
                        })
                        .map(|proc_| {
                            let mem_bytes = proc_.memory();
                            let cmd_str = proc_
                                .cmd()
                                .iter()
                                .map(|s| s.to_string_lossy())
                                .collect::<Vec<_>>()
                                .join(" ");
                            let line = format!(
                                "pid={} name={} cpu={:.1}% rss={:.1}MB cmd={}",
                                proc_.pid(),
                                proc_.name().to_string_lossy(),
                                proc_.cpu_usage(),
                                mem_bytes as f64 / (1024.0 * 1024.0),
                                if cmd_str.is_empty() {
                                    "-".to_string()
                                } else {
                                    cmd_str
                                }
                            );
                            (mem_bytes, line)
                        })
                        .collect();
                    rows.sort_by(|a, b| b.0.cmp(&a.0));
                    rows.truncate(25);
                    if rows.is_empty() {
                        format!("No processes matched '{}'", p.query)
                    } else {
                        rows.into_iter().map(|(_, l)| l).collect::<Vec<_>>().join("\n")
                    }
                }
                "pid" => {
                    let pid = p.pid.ok_or("Missing 'pid' for process_tool action=pid")?;
                    let status_path = format!("/proc/{pid}/status");
                    let cmdline_path = format!("/proc/{pid}/cmdline");
                    let status = fs::read_to_string(&status_path)
                        .map_err(|e| format!("Cannot read {status_path}: {e}"))?;
                    let cmdline = fs::read(&cmdline_path)
                        .map(|b| {
                            String::from_utf8_lossy(&b)
                                .replace('\0', " ")
                                .trim()
                                .to_string()
                        })
                        .unwrap_or_default();
                    let fd_count = fs::read_dir(format!("/proc/{pid}/fd"))
                        .map(|d| d.count())
                        .unwrap_or(0);
                    let interesting: Vec<&str> = status
                        .lines()
                        .filter(|l| {
                            l.starts_with("Name:")
                                || l.starts_with("State:")
                                || l.starts_with("PPid:")
                                || l.starts_with("Threads:")
                                || l.starts_with("VmRSS:")
                                || l.starts_with("VmSwap:")
                        })
                        .collect();
                    format!(
                        "pid: {pid}\nopen_fds: {fd_count}\ncmdline: {cmdline}\n{}",
                        interesting.join("\n")
                    )
                }
                "unit_logs" => {
                    let unit = p.query.trim();
                    if !valid_unit_name(unit) {
                        return Err("Provide a valid systemd unit name in 'query'".into());
                    }
                    let lines = p.lines.clamp(5, 150).to_string();
                    let mut cmd = Command::new("journalctl");
                    cmd.args(["-u", unit, "-n", &lines, "--no-pager"]);
                    let out = run_blocking_cmd(cmd).await?;
                    let text = String::from_utf8_lossy(&out.stdout);
                    if text.trim().is_empty() {
                        String::from_utf8_lossy(&out.stderr).trim().to_string()
                    } else {
                        text.trim().to_string()
                    }
                }
                "units" => {
                    let mut cmd = Command::new("systemctl");
                    cmd.args([
                        "list-units",
                        "--type=service",
                        "--state=running,failed",
                        "--no-pager",
                    ]);
                    let out = run_blocking_cmd(cmd).await?;
                    let text = String::from_utf8_lossy(&out.stdout);
                    let q = p.query.trim().to_ascii_lowercase();
                    if q.is_empty() {
                        text.trim().to_string()
                    } else {
                        let matched: Vec<&str> = text
                            .lines()
                            .filter(|l| l.to_ascii_lowercase().contains(&q))
                            .collect();
                        if matched.is_empty() {
                            format!("No active/failed services matched '{q}'")
                        } else {
                            matched.join("\n")
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "Unknown process_tool action '{other}'. Use: find, pid, unit_logs, units"
                    ))
                }
            };

            Ok(clamp_output(&result, self.max_chars))
        })
    }
}
