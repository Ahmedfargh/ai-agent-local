use std::sync::Arc;

use crate::config::AgentSettings;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::pipeline::RagPipeline;
use crate::rag::vector_store::interface::VectorStore;
use crate::tools::archive_tool::ArchiveTool;
use crate::tools::browser_tool::BrowserTool;
use crate::tools::cargo_tool::CargoTool;
use crate::tools::clipboard_tool::ClipboardTool;
use crate::tools::code_search_tool::CodeSearchTool;
use crate::tools::command_tool::CommandTool;
use crate::tools::conversation_loader_tool::ConversationLoaderTool;
use crate::tools::datetime_calc_tool::DateTimeCalcTool;
use crate::tools::device_diagnose_tool::DeviceDiagnoseTool;
use crate::tools::device_explorer_tool::DeviceExplorerTool;
use crate::tools::device_info_tool::DeviceInfoTool;
use crate::tools::file_editor_tool::FileEditorTool;
use crate::tools::git_tool::GitTool;
use crate::tools::http_request_tool::HttpRequestTool;
use crate::tools::interface::AiTool;
use crate::tools::memory_note_tool::MemoryNoteTool;
use crate::tools::net_diag_tool::NetDiagTool;
use crate::tools::notify_tool::NotifyTool;
use crate::tools::package_tool::PackageTool;
use crate::tools::pdf_reader_tool::PdfReaderTool;
use crate::tools::process_tool::ProcessTool;
use crate::tools::rag_ingest_tool::RagIngestTool;
use crate::tools::scraper_tool::ScraperTool;
use crate::tools::todo_sqlite_tool::TodoSqliteTool;
use crate::tools::web_search_tool::WebSearchTool;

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

        if settings.tools.scraper.enabled && enabled("scraper") {
            factory.register(Arc::new(ScraperTool::new(
                settings.tools.scraper.clone(),
                max_chars,
            )));
        }

        if enabled("web_search") {
            factory.register(Arc::new(WebSearchTool::new(
                &settings.tools.scraper,
                max_chars,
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

        if enabled("browser_tool") {
            factory.register(Arc::new(BrowserTool::new(max_chars)));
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

        factory
    }

    pub fn register(&mut self, tool: Arc<dyn AiTool>) {
        self.tools.push(tool);
    }

    pub fn init_tool(&self, keyword: &str) -> Option<Arc<dyn AiTool>> {
        self.tools
            .iter()
            .find(|t| t.name().eq_ignore_ascii_case(keyword.trim()))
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
