use std::sync::Arc;

use crate::config::AgentSettings;
use crate::tools::command_tool::CommandTool;
use crate::tools::device_explorer_tool::DeviceExplorerTool;
use crate::tools::device_info_tool::DeviceInfoTool;
use crate::tools::interface::AiTool;

pub struct ToolFactory {
    tools: Vec<Arc<dyn AiTool>>,
}

impl ToolFactory {
    pub fn empty() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn from_settings(settings: &AgentSettings) -> Self {
        let mut factory = Self::empty();
        let enabled = &settings.tools.enabled;
        let max_chars = settings.operations.max_tool_output_chars;

        if settings.tools.command_tools.enabled && enabled.iter().any(|t| t == "command_tools") {
            factory.register(Arc::new(CommandTool::new(
                settings.tools.command_tools.clone(),
                max_chars,
            )));
        }

        if settings.tools.device_info.enabled && enabled.iter().any(|t| t == "device_info") {
            factory.register(Arc::new(DeviceInfoTool::new(
                settings.tools.device_info.clone(),
                max_chars,
            )));
        }

        if settings.tools.device_explorer.enabled
            && enabled.iter().any(|t| t == "device_explorer")
        {
            factory.register(Arc::new(DeviceExplorerTool::new(
                settings.tools.device_explorer.clone(),
                max_chars,
            )));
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
}
