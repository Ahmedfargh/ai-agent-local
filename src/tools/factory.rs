use std::sync::Arc;

use crate::config::AgentSettings;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::archive::ArchiveTool;
use crate::tools::browser::BrowserTool;
use crate::tools::cargo::CargoTool;
use crate::tools::clipboard::ClipboardTool;
use crate::tools::code_search::CodeSearchTool;
use crate::tools::command::CommandTool;
use crate::tools::conversation_loader::ConversationLoaderTool;
use crate::tools::datetime_calc::DateTimeCalcTool;
use crate::tools::device_diagnose::DeviceDiagnoseTool;
use crate::tools::device_explorer::DeviceExplorerTool;
use crate::tools::device_info::DeviceInfoTool;
use crate::tools::file_editor::FileEditorTool;
use crate::tools::git::GitTool;
use crate::tools::http_request::HttpRequestTool;
use crate::tools::interface::{AiTool, DomRenderer};
use crate::tools::memory_note::MemoryNoteTool;
use crate::tools::net_diag::NetDiagTool;
use crate::tools::notify::NotifyTool;
use crate::tools::package::PackageTool;
use crate::tools::pdf_reader::PdfReaderTool;
use crate::tools::process::ProcessTool;
use crate::tools::rag_ingest::RagIngestTool;
use crate::tools::scraper::ScraperTool;
use crate::tools::todo_sqlite::TodoSqliteTool;
use crate::tools::web_search::WebSearchTool;

pub struct ToolFactory {
    tools: Vec<Arc<dyn AiTool>>,
}

impl ToolFactory {
    pub fn empty() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn from_settings<E, V>(
        settings: &AgentSettings,
        rag: Option<Arc<RagPipeline<E, V>>>,
    ) -> Self
    where
        E: EmbeddingTrait + Send + Sync + 'static,
        V: VectorStore + Send + Sync + 'static,
    {
        let mut factory = Self::empty();
        let enabled = |name: &str| settings.tools.enabled.iter().any(|t| t == name);
        let max_chars = settings.operations.max_tool_output_chars;
        let working_dir = &settings.tools.command_tools.working_dir;

        if settings.tools.command_tools.enabled && enabled("command_tools") {
            factory.register(Arc::new(CommandTool::new(
                settings.tools.command_tools.clone(),
                max_chars,
            )));
        }

        if settings.tools.conversation_loader.enabled && enabled("conversation_loader") {
            factory.register(Arc::new(ConversationLoaderTool::new(
                &settings.memory.history_dir,
                settings.tools.conversation_loader.clone(),
                max_chars,
            )));
        }

        let browser = if enabled("browser_tool") {
            Some(Arc::new(BrowserTool::new(max_chars)))
        } else {
            None
        };

        if settings.tools.scraper.enabled && enabled("scraper") {
            let renderer = browser.clone().map(|b| b as Arc<dyn DomRenderer>);
            factory.register(Arc::new(ScraperTool::new(
                settings.tools.scraper.clone(),
                max_chars,
                renderer,
            )));
        }

        if enabled("web_search") {
            let renderer = browser.clone().map(|b| b as Arc<dyn DomRenderer>);
            factory.register(Arc::new(WebSearchTool::new(
                &settings.tools.scraper,
                max_chars,
                renderer,
            )));
        }

        if let Some(rag_arc) = rag {
            if enabled("rag_ingest") {
                factory.register(Arc::new(RagIngestTool::new(Arc::clone(&rag_arc))));
            }
            if enabled("memory_note") {
                factory.register(Arc::new(MemoryNoteTool::new(
                    rag_arc,
                    settings.prompt.token_budget.rag_context,
                )));
            }
        }

        if enabled("file_editor") {
            factory.register(Arc::new(FileEditorTool::new(working_dir)));
        }

        if enabled("code_search") {
            factory.register(Arc::new(CodeSearchTool::new(working_dir, max_chars)));
        }

        if enabled("git_tool") {
            factory.register(Arc::new(GitTool::new(working_dir, max_chars)));
        }

        if enabled("clipboard_tool") {
            factory.register(Arc::new(ClipboardTool::new(max_chars)));
        }

        if enabled("http_request") {
            factory.register(Arc::new(HttpRequestTool::new(
                settings.operations.tool_timeout_secs,
                max_chars,
            )));
        }

        if settings.tools.device_info.enabled && enabled("device_info") {
            factory.register(Arc::new(DeviceInfoTool::new(
                settings.tools.device_info.clone(),
                max_chars,
            )));
        }

        if enabled("device_diagnose") {
            factory.register(Arc::new(DeviceDiagnoseTool::new(max_chars)));
        }

        if settings.tools.device_explorer.enabled && enabled("device_explorer") {
            factory.register(Arc::new(DeviceExplorerTool::new(
                settings.tools.device_explorer.clone(),
                max_chars,
            )));
        }

        if enabled("datetime_calc") {
            factory.register(Arc::new(DateTimeCalcTool::new()));
        }

        if enabled("pdf_reader") {
            factory.register(Arc::new(PdfReaderTool::new(working_dir, max_chars)));
        }

        if enabled("package_tool") {
            factory.register(Arc::new(PackageTool::new(max_chars)));
        }

        if let Some(browser_tool) = browser {
            factory.register(browser_tool);
        }

        if enabled("cargo_tool") {
            factory.register(Arc::new(CargoTool::new(working_dir, max_chars)));
        }

        if enabled("process_tool") {
            factory.register(Arc::new(ProcessTool::new(max_chars)));
        }

        if enabled("archive_tool") {
            factory.register(Arc::new(ArchiveTool::new(working_dir, max_chars)));
        }

        if enabled("todo_tool") {
            factory.register(Arc::new(TodoSqliteTool::new(
                &settings.memory.history_dir,
                max_chars,
            )));
        }

        if enabled("notify_tool") {
            factory.register(Arc::new(NotifyTool::new()));
        }

        if enabled("net_diag") {
            factory.register(Arc::new(NetDiagTool::new(max_chars)));
        }
        if enabled("run_camera_tool") {
            factory.register(Arc::new(crate::tools::opencv::run_camera::RunCameraTool::new()));
        }
        if enabled("capture_video_camera") {
            factory.register(Arc::new(
                crate::tools::opencv::capture_video_camera::CaptureVideoCamera::new(),
            ));
        }
        factory
    }

    pub fn register(&mut self, tool: Arc<dyn AiTool>) {
        self.tools.push(tool);
    }

    pub fn init_tool(&self, keyword: &str) -> Option<Arc<dyn AiTool>> {
        let q = keyword.trim();
        if let Some(exact) = self.tools.iter().find(|t| t.name().eq_ignore_ascii_case(q)) {
            return Some(exact.clone());
        }
        let canonical = resolve_tool_alias(q)?;
        self.tools
            .iter()
            .find(|t| t.name().eq_ignore_ascii_case(canonical))
            .cloned()
    }

    pub fn schemas(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.schema()).collect()
    }

    pub fn tool_entries(&self) -> Vec<(String, String)> {
        self.tools
            .iter()
            .map(|t| (t.name().to_string(), t.schema()))
            .collect()
    }
}

fn resolve_tool_alias(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().replace('-', "_").as_str() {
        "search" | "google" | "bing" | "ddg" | "websearch" => Some("web_search"),
        "scrape" | "web_scraper" | "fetch_page" => Some("scraper"),
        "browser" | "chrome" | "cdp" => Some("browser_tool"),
        "http" | "fetch" | "curl" | "api" => Some("http_request"),
        "shell" | "bash" | "terminal" | "cmd" | "run_command" => Some("command_tools"),
        "calc" | "calculator" | "math" | "datetime" | "date" | "time" => Some("datetime_calc"),
        "pdf" | "read_pdf" => Some("pdf_reader"),
        "pacman" | "apt" | "package" | "packages" => Some("package_tool"),
        "cargo" | "rust" | "rustc" => Some("cargo_tool"),
        "process" | "ps" | "systemd" | "journalctl" => Some("process_tool"),
        "archive" | "zip" | "unzip" | "tar" => Some("archive_tool"),
        "todo" | "todos" | "tasks" | "sqlite" | "kv" => Some("todo_tool"),
        "notify" | "notification" | "alert" => Some("notify_tool"),
        "net" | "network" | "ping" | "dns" | "wifi" => Some("net_diag"),
        "git" => Some("git_tool"),
        "grep" | "rg" | "ripgrep" | "search_code" => Some("code_search"),
        "edit" | "edit_file" | "write_file" => Some("file_editor"),
        "clipboard" | "copy" | "paste" => Some("clipboard_tool"),
        "sysinfo" | "system_info" | "hardware" => Some("device_info"),
        "diagnose" | "diagnostics" | "health" => Some("device_diagnose"),
        "explorer" | "file_explorer" | "list_dir" => Some("device_explorer"),
        "memory" | "note" | "notes" => Some("memory_note"),
        "ingest" | "rag" | "index" => Some("rag_ingest"),
        "history" | "conversations" | "sessions" => Some("conversation_loader"),
        "camera" | "webcam" => Some("run_camera_tool"),
        "video" | "record_video" | "capture_video" => Some("capture_video_camera"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_tool_aliases() {
        let settings = AgentSettings::load_default().expect("load settings");
        let factory = ToolFactory::from_settings::<
            crate::rag::embedding::onnex_embedding::onnex_embedding::NomicOnnxEmbedder,
            crate::rag::vector_store::qdrant_db::vector_store::QdrantStore,
        >(&settings, None);
        assert_eq!(factory.init_tool("web_scraper").unwrap().name(), "scraper");
        assert_eq!(
            factory.init_tool("calculator").unwrap().name(),
            "datetime_calc"
        );
        assert_eq!(factory.init_tool("wifi").unwrap().name(), "net_diag");
        assert_eq!(factory.init_tool("camera").unwrap().name(), "run_camera_tool");
        assert!(factory.init_tool("nonexistent_tool_xyz").is_none());
    }
}
