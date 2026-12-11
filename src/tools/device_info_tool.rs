use std::process::Command;

use serde_json::{json, Value};
use sysinfo::{
    Components, CpuRefreshKind, Disks, MemoryRefreshKind, Motherboard, Networks,
    ProcessRefreshKind, Product, RefreshKind, System,
};

use crate::config::DeviceInfoConfig;
use crate::tools::interface::{AiTool, ToolFuture};

pub struct DeviceInfoTool {
    config: DeviceInfoConfig,
    max_chars: usize,
}

impl DeviceInfoTool {
    pub fn new(config: DeviceInfoConfig, max_chars: usize) -> Self {
        Self { config, max_chars }
    }
}

impl AiTool for DeviceInfoTool {
    fn name(&self) -> &str {
        "device_info"
    }

    fn schema(&self) -> String {
        "device_info(section?: \"all\"|\"os\"|\"cpu\"|\"memory\"|\"disks\"|\"network\"|\"sensors\"|\"gpu\"|\"processes\") — inspect hardware, OS, memory, disks, network, sensors, GPUs, and top processes".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let section = serde_json::from_str::<Value>(params)
                .ok()
                .and_then(|v| v.get("section")?.as_str().map(str::to_lowercase))
                .unwrap_or_else(|| {
                    let s = params.trim().to_lowercase();
                    if s.is_empty() { "all".to_string() } else { s }
                });

            let report = match section.as_str() {
                "os" => collect_os(),
                "cpu" => {
                    let sys = System::new_with_specifics(
                        RefreshKind::nothing().with_cpu(CpuRefreshKind::everything()),
                    );
                    collect_cpu(&sys)
                }
                "memory" => {
                    let sys = System::new_with_specifics(
                        RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
                    );
                    collect_memory(&sys)
                }
                "disks" => collect_disks(),
                "network" => collect_network(),
                "sensors" => collect_sensors(),
                "gpu" => collect_gpu(),
                "processes" => {
                    let sys = System::new_with_specifics(
                        RefreshKind::nothing().with_processes(
                            ProcessRefreshKind::nothing().with_memory().with_cpu(),
                        ),
                    );
                    collect_processes(&sys, self.config.top_processes)
                }
                "all" => {
                    let sys = System::new_with_specifics(
                        RefreshKind::nothing()
                            .with_cpu(CpuRefreshKind::everything())
                            .with_memory(MemoryRefreshKind::everything())
                            .with_processes(
                                ProcessRefreshKind::nothing().with_memory().with_cpu(),
                            ),
                    );
                    json!({
                        "os": collect_os(),
                        "cpu": collect_cpu(&sys),
                        "memory": collect_memory(&sys),
                        "disks": collect_disks(),
                        "network": collect_network(),
                        "sensors": collect_sensors(),
                        "gpu": collect_gpu(),
                        "top_processes": collect_processes(&sys, self.config.top_processes),
                    })
                }
                other => {
                    return Err(format!(
                        "Unknown section '{other}'. Use: all, os, cpu, memory, disks, network, sensors, gpu, processes"
                    ));
                }
            };

            let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            Ok(text.chars().take(self.max_chars).collect())
        })
    }
}

fn collect_os() -> Value {
    let mb = Motherboard::new();
    let load = System::load_average();
    json!({
        "name": System::name(),
        "os_version": System::os_version(),
        "long_os_version": System::long_os_version(),
        "distribution_id": System::distribution_id(),
        "kernel_version": System::kernel_version(),
        "host_name": System::host_name(),
        "arch": System::cpu_arch(),
        "uptime_secs": System::uptime(),
        "boot_time": System::boot_time(),
        "load_avg": { "one": load.one, "five": load.five, "fifteen": load.fifteen },
        "product": {
            "name": Product::name(),
            "vendor": Product::vendor_name(),
            "version": Product::version(),
        },
        "motherboard": mb.as_ref().map(|m| json!({
            "name": m.name(),
            "vendor": m.vendor_name(),
            "version": m.version(),
        })),
    })
}

fn collect_cpu(sys: &System) -> Value {
    let cpus = sys.cpus();
    let first = cpus.first();
    json!({
        "brand": first.map(|c| c.brand().trim()).unwrap_or("unknown"),
        "vendor_id": first.map(|c| c.vendor_id()).unwrap_or("unknown"),
        "physical_cores": System::physical_core_count(),
        "logical_cores": cpus.len(),
        "frequency_mhz": first.map(|c| c.frequency()).unwrap_or(0),
        "global_usage_pct": format!("{:.1}", sys.global_cpu_usage()),
    })
}

fn collect_memory(sys: &System) -> Value {
    json!({
        "total_gb": bytes_to_gb(sys.total_memory()),
        "used_gb": bytes_to_gb(sys.used_memory()),
        "available_gb": bytes_to_gb(sys.available_memory()),
        "free_gb": bytes_to_gb(sys.free_memory()),
        "swap_total_gb": bytes_to_gb(sys.total_swap()),
        "swap_used_gb": bytes_to_gb(sys.used_swap()),
    })
}

fn collect_disks() -> Value {
    let disks = Disks::new_with_refreshed_list();
    let list: Vec<Value> = disks
        .list()
        .iter()
        .filter(|d| d.total_space() > 0)
        .map(|d| {
            let total = d.total_space();
            let avail = d.available_space();
            let used_pct = ((total.saturating_sub(avail)) as f64 / total as f64) * 100.0;
            json!({
                "name": d.name().to_string_lossy(),
                "mount": d.mount_point().display().to_string(),
                "fs": d.file_system().to_string_lossy(),
                "kind": format!("{:?}", d.kind()),
                "total_gb": bytes_to_gb(total),
                "available_gb": bytes_to_gb(avail),
                "used_pct": format!("{used_pct:.1}%"),
                "removable": d.is_removable(),
                "read_only": d.is_read_only(),
            })
        })
        .collect();
    Value::Array(list)
}

fn collect_network() -> Value {
    let networks = Networks::new_with_refreshed_list();
    let list: Vec<Value> = networks
        .list()
        .iter()
        .map(|(iface, data)| {
            let ips: Vec<String> = data.ip_networks().iter().map(|ip| ip.to_string()).collect();
            json!({
                "interface": iface,
                "ips": ips,
                "mac": data.mac_address().to_string(),
                "mtu": data.mtu(),
                "rx_mb": format!("{:.2}", data.total_received() as f64 / 1_048_576.0),
                "tx_mb": format!("{:.2}", data.total_transmitted() as f64 / 1_048_576.0),
            })
        })
        .collect();
    Value::Array(list)
}

fn collect_sensors() -> Value {
    let components = Components::new_with_refreshed_list();
    let list: Vec<Value> = components
        .list()
        .iter()
        .map(|c| {
            json!({
                "label": c.label(),
                "temp_c": c.temperature(),
                "max_c": c.max(),
                "critical_c": c.critical(),
            })
        })
        .collect();
    Value::Array(list)
}

fn collect_gpu() -> Value {
    let mut gpus = Vec::new();

    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,temperature.gpu",
            "--format=csv,noheader",
        ])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let line = line.trim();
                if !line.is_empty() {
                    gpus.push(json!({ "source": "nvidia-smi", "info": line }));
                }
            }
        }
    }

    if gpus.is_empty() {
        if let Ok(out) = Command::new("lspci").output() {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let lower = line.to_lowercase();
                    if lower.contains("vga") || lower.contains("3d") || lower.contains("display") {
                        gpus.push(json!({ "source": "lspci", "info": line.trim() }));
                    }
                }
            }
        }
    }

    Value::Array(gpus)
}

fn collect_processes(sys: &System, limit: usize) -> Value {
    let mut procs: Vec<_> = sys.processes().values().collect();
    procs.sort_by(|a, b| b.memory().cmp(&a.memory()));

    let list: Vec<Value> = procs
        .into_iter()
        .take(limit)
        .map(|p| {
            json!({
                "pid": p.pid().as_u32(),
                "name": p.name().to_string_lossy(),
                "memory_mb": format!("{:.1}", p.memory() as f64 / 1_048_576.0),
                "cpu_pct": format!("{:.1}", p.cpu_usage()),
            })
        })
        .collect();
    Value::Array(list)
}

fn bytes_to_gb(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / 1_073_741_824.0)
}
