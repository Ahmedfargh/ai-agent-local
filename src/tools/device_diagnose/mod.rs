mod disk;
mod health;

use std::path::Path;

use serde::Deserialize;
use serde_json::json;

use crate::tools::interface::{AiTool, ToolFuture};
use disk::run_disk_usage;
use health::{collect_battery, run_cmd, run_health_check};

pub struct DeviceDiagnoseTool {
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct DiagnoseParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default = "default_top_n")]
    top_n: usize,
}

fn default_action() -> String {
    "health".to_string()
}

fn default_path() -> String {
    "/home".to_string()
}

fn default_top_n() -> usize {
    10
}

impl DeviceDiagnoseTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

impl AiTool for DeviceDiagnoseTool {
    fn name(&self) -> &str {
        "device_diagnose"
    }

    fn schema(&self) -> String {
        "device_diagnose(action?: \"health\"|\"disk_usage\"|\"battery\"|\"services\"|\"logs\"|\"ports\", path?: string, top_n?: number) — diagnose full device health, find what fills disk/RAM, check battery, failed services, error logs, and open ports".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<DiagnoseParams>(params).unwrap_or_else(|_| {
                let s = params.trim();
                DiagnoseParams {
                    action: if s.is_empty() { "health".into() } else { s.into() },
                    path: default_path(),
                    top_n: default_top_n(),
                }
            });

            let top_n = p.top_n.clamp(1, 25);
            let out = match p.action.to_lowercase().as_str() {
                "health" => run_health_check(top_n),
                "disk_usage" => run_disk_usage(Path::new(&p.path), top_n),
                "battery" => json!({ "power": collect_battery() }),
                "services" => json!({ "failed_services": run_cmd("systemctl", &["--failed", "--no-pager", "--no-legend"]) }),
                "logs" => json!({ "recent_errors": run_cmd("journalctl", &["-p", "0..3", "-n", "15", "--no-pager", "--output=short-iso"]) }),
                "ports" => json!({ "listening_ports": run_cmd("ss", &["-tuln"]) }),
                other => {
                    return Err(format!(
                        "Unknown action '{other}'. Use: health, disk_usage, battery, services, logs, ports"
                    ));
                }
            };

            let text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
            Ok(text.chars().take(self.max_chars).collect())
        })
    }
}
