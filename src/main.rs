use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

pub mod agent;
pub mod config;
pub mod interference_engines;
pub mod rag;
pub mod tools;

use crate::agent::core::AgentCore;
use crate::config::AgentSettings;
use crate::interference_engines::mistralrs_engine::mistral_engine::MistralEngine;
use crate::rag::pipeline::RagPipeline;
use crate::tools::factory::ToolFactory;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = AgentSettings::load_default()?;
    println!("{} v{} ready", settings.agent.name, settings.agent.version);

    let engine = MistralEngine::from_config(&settings.model);
    let rag = if settings.memory.rag_enabled {
        Some(Arc::new(RagPipeline::from_settings(&settings)?))
    } else {
        None
    };
    let tools = ToolFactory::from_settings(&settings, rag.clone());

    let mut agent = AgentCore::new(engine, rag, tools, settings.clone());

    if !settings.model.lazy_load {
        let t_load = Instant::now();
        print!("Loading model & warming prefix cache...");
        let _ = io::stdout().flush();
        agent.init().await?;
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
        if prompt.is_empty() {
            continue;
        }
        if prompt.eq_ignore_ascii_case("exit") || prompt.eq_ignore_ascii_case("quit") {
            break;
        }

        let t_req = Instant::now();
        let mut first_token = true;

        agent
            .run_streaming(prompt, |text| {
                if first_token {
                    eprintln!("[TTFT: {:.2}s]", t_req.elapsed().as_secs_f32());
                    first_token = false;
                }
                print!("{text}");
                let _ = io::stdout().flush();
            })
            .await?;

        println!();
    }

    Ok(())
}
