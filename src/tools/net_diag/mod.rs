use std::collections::BTreeSet;
use std::net::{TcpStream, ToSocketAddrs};
use std::process::Command;
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use crate::tools::shared::{clamp_output, run_blocking_cmd, shared_http_client};

pub struct NetDiagTool {
    max_chars: usize,
}

#[derive(Deserialize, Default)]
struct NetDiagParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    host: String,
    port: Option<u16>,
}

fn default_action() -> String {
    "ip".to_string()
}

impl NetDiagTool {
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

fn valid_host(host: &str) -> bool {
    !host.is_empty()
        && host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':'))
}

impl AiTool for NetDiagTool {
    fn name(&self) -> &str {
        "net_diag"
    }

    fn schema(&self) -> String {
        "net_diag(action?: \"dns\"|\"port\"|\"ping\"|\"wifi\"|\"ip\", host?: string, port?: number) — check DNS, TCP port reachability, ping, Wi-Fi signal, local/public IP".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<NetDiagParams>(params).unwrap_or_else(|_| {
                NetDiagParams {
                    action: if params.trim().is_empty() {
                        "ip".into()
                    } else {
                        params.trim().into()
                    },
                    ..Default::default()
                }
            });

            let result = match p.action.as_str() {
                "dns" => {
                    let host = p.host.trim();
                    if !valid_host(host) {
                        return Err("Provide a valid 'host' for dns lookup".into());
                    }
                    let addrs = format!("{host}:80")
                        .to_socket_addrs()
                        .map_err(|e| format!("DNS resolution failed for '{host}': {e}"))?;
                    let unique: BTreeSet<String> =
                        addrs.map(|a| a.ip().to_string()).collect();
                    if unique.is_empty() {
                        format!("No addresses resolved for {host}")
                    } else {
                        format!(
                            "host: {host}\naddresses: {}",
                            unique.into_iter().collect::<Vec<_>>().join(", ")
                        )
                    }
                }
                "port" => {
                    let host = p.host.trim();
                    let port = p.port.ok_or("Missing 'port' for net_diag action=port")?;
                    if !valid_host(host) {
                        return Err("Provide a valid 'host' for port check".into());
                    }
                    let target = format!("{host}:{port}");
                    let mut addrs = target
                        .to_socket_addrs()
                        .map_err(|e| format!("Cannot resolve '{target}': {e}"))?;
                    let sock = addrs
                        .next()
                        .ok_or_else(|| format!("No socket address for '{target}'"))?;
                    let started = Instant::now();
                    match TcpStream::connect_timeout(&sock, Duration::from_secs(3)) {
                        Ok(_) => format!(
                            "reachable: {target} ({sock}) in {}ms",
                            started.elapsed().as_millis()
                        ),
                        Err(e) => format!("unreachable: {target} ({sock}) — {e}"),
                    }
                }
                "ping" => {
                    let host = p.host.trim();
                    if !valid_host(host) {
                        return Err("Provide a valid 'host' for ping".into());
                    }
                    let mut cmd = Command::new("ping");
                    cmd.args(["-c", "3", "-W", "2", host]);
                    let out = run_blocking_cmd(cmd).await?;
                    let text = String::from_utf8_lossy(&out.stdout);
                    let err = String::from_utf8_lossy(&out.stderr);
                    if text.trim().is_empty() {
                        err.trim().to_string()
                    } else {
                        text.trim().to_string()
                    }
                }
                "wifi" => {
                    let mut dev_cmd = Command::new("nmcli");
                    dev_cmd.args(["-t", "-f", "DEVICE,TYPE,STATE,CONNECTION", "dev"]);
                    let dev = run_blocking_cmd(dev_cmd)
                        .await
                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                        .unwrap_or_default();

                    let mut wifi_cmd = Command::new("nmcli");
                    wifi_cmd.args([
                        "-f",
                        "IN-USE,SSID,SIGNAL,RATE,SECURITY",
                        "dev",
                        "wifi",
                        "list",
                        "--rescan",
                        "no",
                    ]);
                    let wifi = run_blocking_cmd(wifi_cmd)
                        .await
                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                        .unwrap_or_else(|e| format!("nmcli error: {e}"));
                    format!("devices:\n{dev}\n\nwifi:\n{wifi}")
                }
                "ip" => {
                    let mut ip_cmd = Command::new("ip");
                    ip_cmd.args(["-brief", "addr"]);
                    let local = run_blocking_cmd(ip_cmd)
                        .await
                        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                        .unwrap_or_else(|e| format!("ip command error: {e}"));
                    let public_ip = match shared_http_client()
                        .get("https://api.ipify.org")
                        .timeout(Duration::from_secs(4))
                        .send()
                        .await
                    {
                        Ok(resp) => resp
                            .text()
                            .await
                            .unwrap_or_else(|_| "unavailable".into()),
                        Err(e) => format!("unavailable ({e})"),
                    };
                    format!("public_ip: {}\n\nlocal_interfaces:\n{local}", public_ip.trim())
                }
                other => {
                    return Err(format!(
                        "Unknown net_diag action '{other}'. Use: dns, port, ping, wifi, ip"
                    ))
                }
            };

            Ok(clamp_output(&result, self.max_chars))
        })
    }
}
