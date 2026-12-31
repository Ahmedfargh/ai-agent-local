use std::sync::Arc;
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressStyle};

pub mod agent;
pub mod config;
pub mod interference_engines;
pub mod interfaces;
pub mod rag;
pub mod tools;

use crate::agent::core::AgentCore;
use crate::config::AgentSettings;
use crate::interference_engines::ActiveEngine;
use crate::rag::pipeline::RagPipeline;
use crate::tools::factory::ToolFactory;

enum RunMode {
    Cli,
    Web { port: u16 },
}

fn parse_args() -> RunMode {
    let args: Vec<String> = std::env::args().collect();
    let is_web = args.iter().any(|a| a == "--web" || a == "-w");
    let port = args
        .windows(2)
        .find(|w| w[0] == "--port" || w[0] == "-p")
        .and_then(|w| w[1].parse::<u16>().ok())
        .unwrap_or(3000);

    if is_web {
        RunMode::Web { port }
    } else {
        RunMode::Cli
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mode = parse_args();
    let settings = AgentSettings::load_default()?;
    let mode_label = match &mode {
        RunMode::Cli => "CLI".to_string(),
        RunMode::Web { port } => format!("Web :{port}"),
    };
    interfaces::cli::print_banner(&settings, &mode_label);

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

    match mode {
        RunMode::Cli => interfaces::cli::run(agent, &settings).await,
        RunMode::Web { port } => interfaces::web::run(agent, &settings, port).await,
    }
}
