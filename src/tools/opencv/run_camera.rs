
use std::fs;

use opencv::core::{self, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc, videoio};
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

#[derive(Deserialize, Default)]
struct RunCameraParams {
    path: Option<String>,
    width: Option<i32>,
    height: Option<i32>,
}
pub struct RunCameraTool {
}
impl RunCameraTool {
    pub fn new() -> Self {
        Self {}
    }
}
impl AiTool for RunCameraTool {
    fn name(&self) -> &str {
        "run_camera_tool"
    }
    fn schema(&self) -> String {
        "run_camera_tool(path?: string, width?: int, height?: int) — capture a webcam frame and save it to path (default: screenshot.png, 640x480)".to_string()
    }
    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: RunCameraParams = if params.trim().is_empty() {
                RunCameraParams::default()
            } else {
                serde_json::from_str(params).unwrap_or_default()
            };
            let out_path = parsed
                .path
                .filter(|p| !p.trim().is_empty())
                .unwrap_or_else(|| "screenshot.png".to_string());
            let width = parsed.width.unwrap_or(640).max(64);
            let height = parsed.height.unwrap_or(480).max(64);

            tokio::task::spawn_blocking(move || -> Result<String, String> {
                let mut cam = videoio::VideoCapture::new(0, videoio::CAP_V4L2)
                    .map_err(|e| format!("Failed to open camera: {e}"))?;
                if !cam
                    .is_opened()
                    .map_err(|e| format!("Failed to check if camera is opened: {e}"))?
                {
                    return Err("Failed to open camera".to_string());
                }
                let mut frame = core::Mat::default();
                cam.read(&mut frame)
                    .map_err(|e| format!("Failed to read frame from camera: {e}"))?;
                if frame.empty() {
                    return Err("Failed to capture frame from camera".to_string());
                }
                let mut resized_frame = core::Mat::default();
                imgproc::resize(
                    &frame,
                    &mut resized_frame,
                    core::Size::new(width, height),
                    0.0,
                    0.0,
                    imgproc::INTER_LINEAR,
                )
                .map_err(|e| format!("Failed to resize frame: {e}"))?;
                let mut buf: Vector<u8> = Vector::new();
                imgcodecs::imencode(".png", &resized_frame, &mut buf, &Vector::<i32>::new())
                    .map_err(|e| format!("Failed to encode frame to PNG: {e}"))?;
                fs::write(&out_path, buf.as_slice())
                    .map_err(|e| format!("Failed to write screenshot to '{out_path}': {e}"))?;
                Ok(format!("Saved webcam capture to {out_path}"))
            })
            .await
            .map_err(|e| format!("Camera task failed: {e}"))?
        })
    }
}
