use mistralrs::TextMessageRole;

use crate::config::AgentSettings;
use crate::tools::factory::ToolFactory;

pub fn build_static_system_prompt(settings: &AgentSettings, tools: &ToolFactory) -> String {
    let schemas = tools.schemas();
    assemble_system_prompt(settings, &schemas, "\n")
}

pub fn build_compact_system_prompt(settings: &AgentSettings, tools: &ToolFactory) -> String {
    let names: Vec<String> = tools.tool_entries().into_iter().map(|(n, _)| n).collect();
    assemble_system_prompt(settings, &names, ", ")
}

fn assemble_system_prompt(settings: &AgentSettings, tool_items: &[String], sep: &str) -> String {
    let mut out = settings.resolve_system_prompt();
    if settings.prompt.include_tool_schemas && !tool_items.is_empty() {
        out.push_str("\n\n## Available Tools\n");
        out.push_str(&tool_items.join(sep));
        out.push_str("\n\n");
        out.push_str(&settings.prompt.plan_format_instructions);
    }
    let max_chars = settings.prompt.token_budget.system_and_tools * 4;
    truncate_chars(&out, max_chars)
}

pub fn build_user_turn(
    today: &str,
    active_tools: &[String],
    recent_urls: &[String],
    rag_ctx: &str,
    prompt: &str,
) -> String {
    let tools_block = if active_tools.is_empty() {
        String::new()
    } else {
        format!("Relevant tools:\n{}\n\n", active_tools.join("\n"))
    };
    let urls_block = if recent_urls.is_empty() {
        String::new()
    } else {
        let list: Vec<String> = recent_urls.iter().take(8).map(|u| format!("- {u}")).collect();
        format!("Recent URLs from previous search:\n{}\n\n", list.join("\n"))
    };

    if rag_ctx.trim().is_empty() {
        format!("Today: {today}\n{tools_block}{urls_block}{prompt}")
    } else {
        format!("Today: {today}\n{tools_block}{urls_block}Context:\n{rag_ctx}\n\nQuestion: {prompt}")
    }
}

pub fn build_followup_prompt(
    obs: &str,
    used_web_search: bool,
    has_scraped_page: bool,
    has_more_tool_steps: bool,
) -> String {
    if !has_more_tool_steps {
        return format!(
            "Tool output:\n{obs}\n\nSummarize what is inside the tool output above in plain text, reasoning strictly from the actual retrieved content. If details were unavailable or failed, state the exact reason without guessing."
        );
    }

    if used_web_search && !has_scraped_page {
        format!(
            "Tool output:\n{obs}\n\nweb_search returned URLs and snippets. Do NOT stop or summarize search links yet — pick 1-2 exact URLs from above and call scraper on them now with JSON: {{\"type\":\"plan\",\"steps\":[{{\"tool\":\"scraper\",\"params\":{{\"url\":\"<exact URL>\"}}}}]}}"
        )
    } else {
        format!(
            "Tool output:\n{obs}\n\nInspect the output carefully. If it contains real content/items/facts answering the user, summarize what is inside clearly in plain text (do NOT say content is missing if items are listed above). Only output another JSON tool plan if you need details from another URL."
        )
    }
}

pub fn trim_history_to_budget(
    history: &[(TextMessageRole, String)],
    max_chars: usize,
) -> Vec<(TextMessageRole, String)> {
    let mut kept = Vec::new();
    let mut used = 0;

    for (role, text) in history.iter().rev() {
        let len = text.chars().count();
        if used + len > max_chars {
            break;
        }
        used += len;
        kept.push((role.clone(), text.clone()));
    }

    kept.reverse();
    kept
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_system_prompt_respects_budget() {
        let settings = AgentSettings::load_default().expect("load settings");
        let tools = ToolFactory::from_settings::<
            crate::rag::embedding::onnex_embedding::onnex_embedding::NomicOnnxEmbedder,
            crate::rag::vector_store::qdrant_db::vector_store::QdrantStore,
        >(&settings, None);
        let sys = build_static_system_prompt(&settings, &tools);
        assert!(sys.chars().count() <= settings.prompt.token_budget.system_and_tools * 4);
        assert!(sys.contains("device_info"));
    }

    #[test]
    fn trims_oldest_history_beyond_char_budget() {
        let history = vec![
            (TextMessageRole::User, "a".repeat(20)),
            (TextMessageRole::Assistant, "b".repeat(20)),
            (TextMessageRole::User, "c".repeat(10)),
        ];
        let trimmed = trim_history_to_budget(&history, 30);
        assert_eq!(trimmed.len(), 2);
        assert_eq!(trimmed[0].1, "b".repeat(20));
        assert_eq!(trimmed[1].1, "c".repeat(10));
    }
}
