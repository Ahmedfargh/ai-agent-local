use std::io::{self, Write};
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

        let t_req = Instant::now();
        let mut first_token = true;

        agent
            .run_streaming(prompt, |text| {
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
