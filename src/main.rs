use std::io::{self, Write};
use std::time::Instant;

pub mod config;
pub mod interference_engines;

use futures_util::StreamExt;
use mistralrs::{ChatCompletionChunkResponse, ChunkChoice, Delta, Response};

use crate::config::AgentSettings;
use crate::interference_engines::interfernce_interface::InterfenceEngine;
use crate::interference_engines::mistralrs_engine::mistral_engine::MistralEngine;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = AgentSettings::load_default()?;
    println!(
        "{} v{} initialized (context: {} tokens, thinking: {})",
        settings.agent.name,
        settings.agent.version,
        settings.model.context_window,
        settings.thinking.enabled
    );

    let mut engine = MistralEngine::from_config(&settings.model);

    if !settings.model.lazy_load {
        let t_load = Instant::now();
        print!("Loading model...");
        let _ = io::stdout().flush();
        engine.load_model().await?;
        println!(" ready in {:.2}s", t_load.elapsed().as_secs_f32());
    }

    let mut stdout = io::stdout();
    let stdin = io::stdin();
    let mut input = String::new();

    loop {
        print!("\n> ");
        let _ = stdout.flush();
        input.clear();
        if stdin.read_line(&mut input).unwrap_or(0) == 0 {
            break;
        }
        let prompt = input.trim();
        if prompt.is_empty() || prompt == "exit" || prompt == "quit" {
            break;
        }

        if !engine.is_loaded() {
            let t_load = Instant::now();
            print!("Loading model...");
            let _ = stdout.flush();
            engine.load_model().await?;
            println!(" ready in {:.2}s", t_load.elapsed().as_secs_f32());
        }

        let t_req = Instant::now();
        let mut first_token = true;

        let request = settings.build_request(prompt);
        let mut stream = engine.infer(request).await?;

        while let Some(chunk) = stream.next().await {
            match chunk {
                Response::Chunk(ChatCompletionChunkResponse { choices, .. }) => {
                    if let Some(ChunkChoice {
                        delta:
                            Delta {
                                content,
                                reasoning_content,
                                ..
                            },
                        ..
                    }) = choices.first()
                    {
                        let reasoning = if settings.thinking.stream_reasoning {
                            reasoning_content.as_deref()
                        } else {
                            None
                        };

                        for text in [reasoning, content.as_deref()].into_iter().flatten() {
                            if text.is_empty() {
                                continue;
                            }
                            if first_token {
                                eprintln!("[TTFT: {:.2}s]", t_req.elapsed().as_secs_f32());
                                first_token = false;
                            }
                            print!("{text}");
                            let _ = stdout.flush();
                        }
                    }
                }
                Response::InternalError(e) => eprintln!("\nInternal error: {e}"),
                Response::ValidationError(e) => eprintln!("\nValidation error: {e}"),
                Response::ModelError(msg, _) => eprintln!("\nModel error: {msg}"),
                _ => {}
            }
        }
        println!();
    }

    Ok(())
}




