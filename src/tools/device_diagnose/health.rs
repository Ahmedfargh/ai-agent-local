use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};
use sysinfo::{Components, Disks, System};

use super::disk::{fmt_bytes, run_disk_usage};

pub(super) fn run_health_check(top_n: usize) -> Value {
    let mut sys = System::new_all();
    sys.refresh_all();

    let mut warnings = Vec::new();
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

    let failed_services = run_cmd("systemctl", &["--failed", "--no-pager", "--no-legend"]);
    if !failed_services.trim().is_empty() && !failed_services.starts_with("[unavailable") {
        warnings.push("One or more systemd services have failed".to_string());
    }

    let disk_breakdown =
        fullest_mount.map(|(mount, _)| run_disk_usage(Path::new(&mount), top_n.min(6)));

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

pub(super) fn collect_battery() -> Value {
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

pub(super) fn run_cmd(bin: &str, args: &[&str]) -> String {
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
