use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};
use sysinfo::{Components, Disks, System};

use crate::tools::interface::{AiTool, ToolFuture};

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

fn run_health_check(top_n: usize) -> Value {
    let mut sys = System::new_all();
    sys.refresh_all();

    let mut warnings = Vec::new();

    // 1. Disks > 80% used
    let disks = Disks::new_with_refreshed_list();
    let mut fullest_mount: Option<(String, u64)> = None;
    let mut disk_alerts = Vec::new();

    for d in disks.list() {
        let total = d.total_space();
        if total == 0 {
            continue;
        }
        let avail = d.available_space();
        let used = total.saturating_sub(avail);
        let pct = (used as f64 / total as f64) * 100.0;
        let mount = d.mount_point().display().to_string();

        if pct >= 80.0 {
            warnings.push(format!(
                "Disk '{}' is {:.1}% full ({} free of {})",
                mount,
                pct,
                fmt_bytes(avail),
                fmt_bytes(total)
            ));
            disk_alerts.push(json!({
                "mount": mount,
                "used_pct": format!("{pct:.1}%"),
                "free": fmt_bytes(avail),
                "total": fmt_bytes(total),
            }));
            if fullest_mount.as_ref().map(|(_, p)| used > *p).unwrap_or(true) {
                fullest_mount = Some((mount, pct as u64));
            }
        }
    }

    // 2. Memory & Swap pressure
    let total_mem = sys.total_memory();
    let used_mem = sys.used_memory();
    let mem_pct = if total_mem > 0 {
        (used_mem as f64 / total_mem as f64) * 100.0
    } else {
        0.0
    };
    if mem_pct >= 80.0 {
        warnings.push(format!(
            "High RAM usage: {:.1}% ({} / {})",
            mem_pct,
            fmt_bytes(used_mem),
            fmt_bytes(total_mem)
        ));
    }

    let mut procs: Vec<_> = sys.processes().values().collect();
    procs.sort_by(|a, b| b.memory().cmp(&a.memory()));
    let top_ram_procs: Vec<Value> = procs
        .into_iter()
        .take(5)
        .map(|p| {
            json!({
                "pid": p.pid().as_u32(),
                "name": p.name().to_string_lossy(),
                "ram": fmt_bytes(p.memory()),
                "cpu_pct": format!("{:.1}%", p.cpu_usage()),
            })
        })
        .collect();

    // 3. CPU load & Thermals
    let cores = System::physical_core_count().unwrap_or(1) as f64;
    let load = System::load_average();
    if load.one > cores {
        warnings.push(format!(
            "High 1m load average ({:.2}) vs {cores} physical cores",
            load.one
        ));
    }

    let components = Components::new_with_refreshed_list();
    let mut hot_sensors = Vec::new();
    for c in components.list() {
        if let Some(temp) = c.temperature() {
            let warn_at = c.critical().map(|crit| crit - 15.0).unwrap_or(85.0);
            if temp >= warn_at {
                warnings.push(format!("High temp on {}: {:.1}°C", c.label(), temp));
                hot_sensors.push(json!({ "label": c.label(), "temp_c": temp }));
            }
        }
    }

    // 4. Failed services
    let failed_services = run_cmd("systemctl", &["--failed", "--no-pager", "--no-legend"]);
    if !failed_services.trim().is_empty() && !failed_services.starts_with("[unavailable") {
        warnings.push("One or more systemd services have failed".to_string());
    }

    // 5. Auto-diagnose the fullest disk if one is >= 80%
    let disk_breakdown = fullest_mount.map(|(mount, _)| run_disk_usage(Path::new(&mount), top_n.min(6)));

    json!({
        "status": if warnings.is_empty() { "healthy" } else { "warnings_found" },
        "warnings": warnings,
        "memory": {
            "used_pct": format!("{mem_pct:.1}%"),
            "used": fmt_bytes(used_mem),
            "total": fmt_bytes(total_mem),
            "swap_used": fmt_bytes(sys.used_swap()),
            "top_ram_processes": top_ram_procs,
        },
        "disk_alerts": disk_alerts,
        "fullest_disk_breakdown": disk_breakdown,
        "hot_sensors": hot_sensors,
        "battery": collect_battery(),
        "failed_services": failed_services,
    })
}

fn run_disk_usage(root: &Path, top_n: usize) -> Value {
    let Ok(canon) = fs::canonicalize(root) else {
        return json!({ "error": format!("Path not accessible: {}", root.display()) });
    };

    let root_dev = path_dev(&canon);
    let start = Instant::now();
    let time_budget = Duration::from_secs(4);
    let mut entries_scanned = 0usize;
    let max_entries = 200_000usize;
    let mut truncated = false;

    let mut top_dirs: Vec<(String, u64)> = Vec::new();
    let mut top_files: Vec<(String, u64)> = Vec::new();
    let mut total_bytes: u64 = 0;

    if let Ok(entries) = fs::read_dir(&canon) {
        for entry in entries.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if is_virtual_mount(&p) {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.file_type().is_symlink() {
                    continue;
                }
                if meta.is_dir() {
                    if let (Some(rd), Some(cd)) = (root_dev, path_dev(&p)) {
                        if rd != cd {
                            continue;
                        }
                    }
                    let size = scan_dir_size(
                        &p,
                        root_dev,
                        start,
                        time_budget,
                        max_entries,
                        &mut entries_scanned,
                        &mut truncated,
                        &mut top_files,
                    );
                    total_bytes += size;
                    top_dirs.push((name, size));
                } else if meta.is_file() {
                    let size = meta.len();
                    total_bytes += size;
                    push_top_file(&mut top_files, p.display().to_string(), size, top_n);
                }
            }
        }
    }

    // If the path has only 1 top dir (e.g. /home -> ahmed), also break down that user folder!
    let mut sub_breakdown = Value::Null;
    if top_dirs.len() == 1 {
        let only_dir = canon.join(&top_dirs[0].0);
        if let Ok(sub_entries) = fs::read_dir(&only_dir) {
            let mut sub_dirs: Vec<(String, u64)> = Vec::new();
            for entry in sub_entries.flatten() {
                let p = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if let Ok(meta) = fs::symlink_metadata(&p) {
                    if meta.file_type().is_symlink() {
                        continue;
                    }
                    if meta.is_dir() {
                        if let (Some(rd), Some(cd)) = (root_dev, path_dev(&p)) {
                            if rd != cd {
                                continue;
                            }
                        }
                        let size = scan_dir_size(
                            &p,
                            root_dev,
                            start,
                            time_budget,
                            max_entries,
                            &mut entries_scanned,
                            &mut truncated,
                            &mut top_files,
                        );
                        sub_dirs.push((format!("{}/{name}", only_dir.display()), size));
                    } else if meta.is_file() {
                        push_top_file(&mut top_files, p.display().to_string(), meta.len(), top_n);
                    }
                }
            }
            sub_dirs.sort_by(|a, b| b.1.cmp(&a.1));
            sub_breakdown = Value::Array(
                sub_dirs
                    .into_iter()
                    .take(top_n)
                    .map(|(p, sz)| json!({ "path": p, "size": fmt_bytes(sz) }))
                    .collect(),
            );
        }
    }

    top_dirs.sort_by(|a, b| b.1.cmp(&a.1));
    top_files.sort_by(|a, b| b.1.cmp(&a.1));

    json!({
        "path": canon.display().to_string(),
        "total_scanned": fmt_bytes(total_bytes),
        "entries_scanned": entries_scanned,
        "truncated_by_budget": truncated,
        "largest_dirs": top_dirs.into_iter().take(top_n).map(|(n, sz)| json!({ "name": n, "size": fmt_bytes(sz) })).collect::<Vec<_>>(),
        "sub_dir_breakdown": sub_breakdown,
        "largest_files": top_files.into_iter().take(top_n).map(|(p, sz)| json!({ "path": p, "size": fmt_bytes(sz) })).collect::<Vec<_>>(),
    })
}

#[allow(clippy::too_many_arguments)]
fn scan_dir_size(
    dir: &Path,
    root_dev: Option<u64>,
    start: Instant,
    budget: Duration,
    max_entries: usize,
    scanned: &mut usize,
    truncated: &mut bool,
    top_files: &mut Vec<(String, u64)>,
) -> u64 {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    let mut sum = 0u64;

    while let Some(curr) = stack.pop() {
        if *scanned >= max_entries || start.elapsed() >= budget {
            *truncated = true;
            break;
        }
        let Ok(entries) = fs::read_dir(&curr) else {
            continue;
        };
        for entry in entries.flatten() {
            *scanned += 1;
            if *scanned >= max_entries || start.elapsed() >= budget {
                *truncated = true;
                break;
            }
            let p = entry.path();
            if is_virtual_mount(&p) {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if let (Some(rd), Some(cd)) = (root_dev, path_dev(&p)) {
                    if rd != cd {
                        continue;
                    }
                }
                stack.push(p);
            } else if meta.is_file() {
                let sz = meta.len();
                sum += sz;
                if sz >= 50 * 1024 * 1024 {
                    push_top_file(top_files, p.display().to_string(), sz, 25);
                }
            }
        }
    }

    sum
}

fn push_top_file(top_files: &mut Vec<(String, u64)>, path: String, size: u64, limit: usize) {
    if !top_files.iter().any(|(p, _)| p == &path) {
        top_files.push((path, size));
        if top_files.len() > limit * 2 {
            top_files.sort_by(|a, b| b.1.cmp(&a.1));
            top_files.truncate(limit);
        }
    }
}

fn collect_battery() -> Value {
    let ps_dir = Path::new("/sys/class/power_supply");
    let Ok(entries) = fs::read_dir(ps_dir) else {
        return Value::Null;
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let kind = read_trimmed(&p.join("type"));
        if kind.as_deref() == Some("Battery") {
            items.push(json!({
                "name": name,
                "status": read_trimmed(&p.join("status")),
                "capacity_pct": read_trimmed(&p.join("capacity")),
                "cycle_count": read_trimmed(&p.join("cycle_count")),
            }));
        } else if kind.as_deref() == Some("Mains") {
            items.push(json!({
                "name": name,
                "ac_online": read_trimmed(&p.join("online")),
            }));
        }
    }
    Value::Array(items)
}

fn read_trimmed(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn run_cmd(bin: &str, args: &[&str]) -> String {
    match Command::new(bin).args(args).output() {
        Ok(out) => {
            let txt = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let t = txt.trim();
            if t.is_empty() {
                "none".to_string()
            } else {
                t.to_string()
            }
        }
        Err(e) => format!("[unavailable: {e}]"),
    }
}

fn is_virtual_mount(p: &Path) -> bool {
    matches!(
        p.to_str(),
        Some("/proc" | "/sys" | "/dev" | "/run" | "/tmp")
    )
}

#[cfg(unix)]
fn path_dev(p: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(p).ok().map(|m| m.dev())
}

#[cfg(not(unix))]
fn path_dev(_p: &Path) -> Option<u64> {
    None
}

fn fmt_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    if bytes as f64 >= GB {
        format!("{:.2} GB", bytes as f64 / GB)
    } else {
        format!("{:.1} MB", bytes as f64 / MB)
    }
}
