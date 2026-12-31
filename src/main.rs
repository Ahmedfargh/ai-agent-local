use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressStyle};
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

pub mod agent;
pub mod config;
pub mod interference_engines;
pub mod rag;
pub mod tools;

use crate::agent::core::AgentCore;
use crate::config::AgentSettings;
use crate::interference_engines::ActiveEngine;
use crate::rag::pipeline::RagPipeline;
use crate::tools::factory::ToolFactory;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = AgentSettings::load_default()?;
    println!("\x1b[1;36m╭──────────────────────────────────────────╮\x1b[0m");
    println!(
        "\x1b[1;36m│\x1b[0m \x1b[1m{} v{}\x1b[0m  \x1b[2m({} | RAG: {})\x1b[0m",
        settings.agent.name,
        settings.agent.version,
        settings.model.engine,
        if settings.memory.rag_enabled { "on" } else { "off" }
    );
    println!("\x1b[1;36m╰──────────────────────────────────────────╯\x1b[0m");
    println!("\x1b[2mType 'exit' or 'quit' to leave.\x1b[0m");

    let engine = ActiveEngine::from_config(&settings.model);
    let rag = if settings.memory.rag_enabled {
        Some(Arc::new(RagPipeline::from_settings(&settings)?))
    } else {
        None
    };
    let tools = ToolFactory::from_settings(&settings, rag.clone());

    let mut agent = AgentCore::new(engine, rag, tools, settings.clone());

    if !settings.model.lazy_load {
        let t_load = Instant::now();
        let spinner = ProgressBar::new_spinner();
        spinner.set_style(
            ProgressStyle::with_template("{spinner:.cyan} {msg}")
                .unwrap_or_else(|_| ProgressStyle::default_spinner()),
        );
        spinner.set_message("Loading model...");
        spinner.enable_steady_tick(Duration::from_millis(80));
        agent.init().await?;
        spinner.finish_and_clear();
        println!(
            "\x1b[32m✓\x1b[0m \x1b[2mModel ready in {:.2}s\x1b[0m",
            t_load.elapsed().as_secs_f32()
        );
    }

    let mut rl = DefaultEditor::new()?;

    loop {
        let line = match rl.readline("\n\x1b[1;36m❯\x1b[0m ") {
            Ok(line) => line,
            Err(ReadlineError::Interrupted) => {
                println!("\x1b[2m(Ctrl+C — type 'exit' or press Ctrl+D to quit)\x1b[0m");
                continue;
            }
            Err(ReadlineError::Eof) => {
                println!("\x1b[2mGoodbye!\x1b[0m");
                break;
            }
            Err(err) => return Err(err.into()),
        };

        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(prompt);
        if prompt.eq_ignore_ascii_case("exit") || prompt.eq_ignore_ascii_case("quit") {
            println!("\x1b[2mGoodbye!\x1b[0m");
            break;
        }

        let (cleaned_prompt, images) = extract_media_from_input(prompt);
        let effective_prompt = if cleaned_prompt.is_empty() && !images.is_empty() {
            "Describe what you see in the attached media.".to_string()
        } else {
            cleaned_prompt
        };
        if !images.is_empty() {
            println!("\x1b[2m📎 Attached {} image(s)\x1b[0m", images.len());
        }

        let t_req = Instant::now();
        let mut first_token = true;

        agent
            .run_streaming_with_images(&effective_prompt, images, |text| {
                if first_token {
                    eprintln!("\x1b[2m[TTFT: {:.2}s]\x1b[0m", t_req.elapsed().as_secs_f32());
                    print!("\x1b[1;32m◆\x1b[0m ");
                    first_token = false;
                }
                print!("{text}");
                let _ = io::stdout().flush();
            })
            .await?;

        println!(
            "\n\x1b[2m[Done in {:.2}s]\x1b[0m",
            t_req.elapsed().as_secs_f32()
        );
    }

    Ok(())
}

/// Parse pasted or dragged-and-dropped image/video file paths from terminal input,
/// preserving quoted paths (`'...'`, `"..."`) and backslash-escaped spaces (`\ `).
fn extract_media_from_input(input: &str) -> (String, Vec<String>) {
    let mut images = Vec::new();
    let mut text_parts = Vec::new();

    for tok in split_shell_like_tokens(input) {
        let path = Path::new(&tok);
        if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "png" | "jpg" | "jpeg" | "webp" | "bmp" => {
                    images.push(tok);
                    continue;
                }
                "mp4" | "avi" | "mkv" | "webm" | "mov" => {
                    if let Ok(frames) =
                        crate::tools::opencv::capture_video_camera::extract_video_keyframes(
                            &tok, 4,
                        )
                    {
                        images.extend(frames);
                        continue;
                    }
                }
                _ => {}
            }
        }
        text_parts.push(tok);
    }

    (text_parts.join(" "), images)
}

fn split_shell_like_tokens(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => {
                quote = None;
            }
            Some(_) => {
                cur.push(c);
            }
            None if c == '\'' || c == '"' => {
                quote = Some(c);
            }
            None if c == '\\' => {
                if let Some(&next) = chars.peek() {
                    cur.push(next);
                    chars.next();
                }
            }
            None if c.is_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(c),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}
