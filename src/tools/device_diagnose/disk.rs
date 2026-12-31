use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

pub(super) fn run_disk_usage(root: &Path, top_n: usize) -> Value {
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

pub(super) fn fmt_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    if bytes as f64 >= GB {
        format!("{:.2} GB", bytes as f64 / GB)
    } else {
        format!("{:.1} MB", bytes as f64 / MB)
    }
}
