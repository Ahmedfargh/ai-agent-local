use std::path::Path;
use std::time::{Duration, Instant};

use opencv::core::{self, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc, videoio};
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

#[derive(Deserialize, Default)]
struct CaptureVideoParams {
    path: Option<String>,
    duration_secs: Option<u64>,
    fps: Option<f64>,
    extract_frames: Option<usize>,
}

pub struct CaptureVideoCamera;

impl CaptureVideoCamera {
    pub fn new() -> Self {
        Self
    }
}

impl AiTool for CaptureVideoCamera {
    fn name(&self) -> &str {
        "capture_video_camera"
    }

    fn schema(&self) -> String {
        "capture_video_camera(path?: string, duration_secs?: int, fps?: float, extract_frames?: int) — record webcam video to MP4 (default: capture.mp4, 5s, 20fps) and optionally extract keyframes as PNGs".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: CaptureVideoParams = if params.trim().is_empty() {
                CaptureVideoParams::default()
            } else {
                serde_json::from_str(params).unwrap_or_default()
            };
            let out_path = parsed
                .path
                .filter(|p| !p.trim().is_empty())
                .unwrap_or_else(|| "capture.mp4".to_string());
            let duration_secs = parsed.duration_secs.unwrap_or(5).clamp(1, 30);
            let fps = parsed.fps.unwrap_or(20.0).clamp(5.0, 60.0);
            let extract_frames = parsed.extract_frames.unwrap_or(4).min(12);

            tokio::task::spawn_blocking(move || -> Result<String, String> {
                let mut cam = videoio::VideoCapture::new(0, videoio::CAP_V4L2)
                    .or_else(|_| videoio::VideoCapture::new(0, videoio::CAP_ANY))
                    .map_err(|e| format!("Failed to open camera: {e}"))?;
                if !cam
                    .is_opened()
                    .map_err(|e| format!("Failed to check camera: {e}"))?
                {
                    cam = videoio::VideoCapture::new(0, videoio::CAP_ANY)
                        .map_err(|e| format!("Failed to open camera with CAP_ANY: {e}"))?;
                    if !cam
                        .is_opened()
                        .map_err(|e| format!("Failed to check camera: {e}"))?
                    {
                        return Err("Failed to open camera device 0".to_string());
                    }
                }

                let mut first = core::Mat::default();
                cam.read(&mut first)
                    .map_err(|e| format!("Failed reading initial frame: {e}"))?;
                if first.empty() {
                    return Err("Captured empty frame from camera".to_string());
                }

                let size = core::Size::new(640, 480);
                let (actual_path, mut writer) = open_video_writer(&out_path, fps, size)?;

                let mut frames_written = 0usize;
                let deadline = Instant::now() + Duration::from_secs(duration_secs);
                let mut frame = core::Mat::default();
                let mut resized = core::Mat::default();

                while Instant::now() < deadline {
                    if !cam
                        .read(&mut frame)
                        .map_err(|e| format!("Failed reading frame: {e}"))?
                        || frame.empty()
                    {
                        break;
                    }
                    imgproc::resize(
                        &frame,
                        &mut resized,
                        size,
                        0.0,
                        0.0,
                        imgproc::INTER_LINEAR,
                    )
                    .map_err(|e| format!("Failed resizing frame: {e}"))?;
                    writer
                        .write(&resized)
                        .map_err(|e| format!("Failed writing frame: {e}"))?;
                    frames_written += 1;
                }
                drop(writer);
                drop(cam);

                let mut extracted = Vec::new();
                if extract_frames > 0 && frames_written > 0 {
                    extracted = extract_video_keyframes(&actual_path, extract_frames)?;
                }

                if extracted.is_empty() {
                    Ok(format!(
                        "Recorded {} frames ({}s) to {}",
                        frames_written, duration_secs, actual_path
                    ))
                } else {
                    Ok(format!(
                        "Recorded {} frames ({}s) to {}. Keyframes: {}",
                        frames_written,
                        duration_secs,
                        actual_path,
                        extracted.join(", ")
                    ))
                }
            })
            .await
            .map_err(|e| format!("CaptureVideoCamera task failed: {e}"))?
        })
    }
}

fn open_video_writer(
    requested_path: &str,
    fps: f64,
    size: core::Size,
) -> Result<(String, videoio::VideoWriter), String> {
    let candidates: Vec<(String, i32)> = vec![
        (
            requested_path.to_string(),
            videoio::VideoWriter::fourcc('m', 'p', '4', 'v').unwrap_or(0),
        ),
        (
            requested_path.to_string(),
            videoio::VideoWriter::fourcc('M', 'J', 'P', 'G').unwrap_or(0),
        ),
        (
            Path::new(requested_path)
                .with_extension("avi")
                .display()
                .to_string(),
            videoio::VideoWriter::fourcc('M', 'J', 'P', 'G').unwrap_or(0),
        ),
    ];

    for (path, fourcc) in candidates {
        if let Ok(writer) = videoio::VideoWriter::new(&path, fourcc, fps, size, true) {
            if writer.is_opened().unwrap_or(false) {
                return Ok((path, writer));
            }
        }
    }

    Err(format!(
        "Failed to open OpenCV VideoWriter for '{}' (tried mp4v and MJPG)",
        requested_path
    ))
}

/// Extract up to `max_frames` evenly-spaced PNG keyframes from a video file.
pub fn extract_video_keyframes(video_path: &str, max_frames: usize) -> Result<Vec<String>, String> {
    let mut cap = videoio::VideoCapture::from_file(video_path, videoio::CAP_ANY)
        .map_err(|e| format!("Failed opening video '{}': {e}", video_path))?;
    if !cap
        .is_opened()
        .map_err(|e| format!("Video '{}' not opened: {e}", video_path))?
    {
        return Err(format!("Could not open video '{}'", video_path));
    }

    let total_frames = cap
        .get(videoio::CAP_PROP_FRAME_COUNT)
        .unwrap_or(0.0)
        .max(1.0) as usize;
    let count = max_frames.clamp(1, 12).min(total_frames);
    let step = (total_frames / count).max(1);

    let stem = Path::new(video_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let mut out_paths = Vec::with_capacity(count);
    let mut frame = core::Mat::default();
    let mut resized = core::Mat::default();

    for i in 0..count {
        let target = (i * step) as f64;
        let _ = cap.set(videoio::CAP_PROP_POS_FRAMES, target);
        if !cap.read(&mut frame).unwrap_or(false) || frame.empty() {
            continue;
        }
        let _ = imgproc::resize(
            &frame,
            &mut resized,
            core::Size::new(640, 480),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        );
        let mut buf: Vector<u8> = Vector::new();
        if imgcodecs::imencode(".png", &resized, &mut buf, &Vector::<i32>::new()).is_ok() {
            let out = format!("/tmp/{}_frame_{}.png", stem, i);
            if std::fs::write(&out, buf.as_slice()).is_ok() {
                out_paths.push(out);
            }
        }
    }

    Ok(out_paths)
}
