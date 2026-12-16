use serde::Deserialize;

use crate::agent::interface::{AgentOutput, PlanStep};

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum RawJson {
    Plan { steps: Vec<PlanStep> },
    Final { answer: String },
}

#[derive(Debug, Deserialize)]
struct StepsOnly {
    steps: Vec<PlanStep>,
}

#[derive(Debug, Deserialize)]
struct OpenAiStyleCall {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
    #[serde(default)]
    params: serde_json::Value,
}

/// Parses model output across `{"type":"plan"}`, `{"steps":...}`, single-step, and `<tool_call>` shapes.
pub fn parse_output(raw: &str) -> AgentOutput {
    let without_think = if let Some(end) = raw.rfind("</think>") {
        &raw[end + 8..]
    } else {
        raw
    };

    if without_think.contains("<tool_call>") {
        let mut collected = Vec::new();
        let mut rest = without_think;
        while let Some(s) = rest.find("<tool_call>") {
            let after = &rest[s + 11..];
            let block = match after.find("</tool_call>") {
                Some(e) => {
                    rest = &after[e + 12..];
                    after[..e].trim()
                }
                None => {
                    rest = "";
                    after.trim()
                }
            };
            for obj in extract_balanced_json_objects(block) {
                if let Some(AgentOutput::Plan(mut steps)) = try_parse_step_value(obj) {
                    collected.append(&mut steps);
                }
            }
        }
        if !collected.is_empty() {
            return AgentOutput::Plan(collected);
        }
    }

    let trimmed = without_think
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    if let Some(parsed) = try_parse_step_value(trimmed) {
        return parsed;
    }

    for obj in extract_balanced_json_objects(trimmed) {
        if let Some(parsed) = try_parse_step_value(obj) {
            return parsed;
        }
    }

    AgentOutput::Final(without_think.trim().to_string())
}

pub fn looks_like_failed_tool_call(raw: &str) -> bool {
    raw.contains("<tool_call>")
        || (raw.contains('{') && (raw.contains("\"tool\"") || raw.contains("\"steps\"")))
}

pub fn looks_like_unexecuted_tool_intent(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.len() > 360 {
        return false;
    }
    [
        "let me search",
        "i will search",
        "i'll search",
        "i will perform a more specific search",
        "let me try a different",
        "let me check",
        "i will check",
        "i'll check",
        "let me run ",
        "i will run ",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn try_parse_step_value(candidate: &str) -> Option<AgentOutput> {
    if let Ok(RawJson::Plan { steps }) = serde_json::from_str::<RawJson>(candidate) {
        if !steps.is_empty() {
            return Some(AgentOutput::Plan(steps));
        }
    }
    if let Ok(RawJson::Final { answer }) = serde_json::from_str::<RawJson>(candidate) {
        return Some(AgentOutput::Final(answer));
    }
    if let Ok(StepsOnly { steps }) = serde_json::from_str::<StepsOnly>(candidate) {
        if !steps.is_empty() {
            return Some(AgentOutput::Plan(steps));
        }
    }
    if let Ok(step) = serde_json::from_str::<PlanStep>(candidate) {
        if !step.tool.trim().is_empty() {
            return Some(AgentOutput::Plan(vec![step]));
        }
    }
    if let Ok(call) = serde_json::from_str::<OpenAiStyleCall>(candidate) {
        if !call.name.trim().is_empty() {
            let raw_args = if !call.params.is_null() {
                call.params
            } else {
                call.arguments
            };
            let params = match raw_args {
                serde_json::Value::String(s) => serde_json::from_str::<serde_json::Value>(&s)
                    .unwrap_or(serde_json::Value::String(s)),
                other => other,
            };
            return Some(AgentOutput::Plan(vec![PlanStep {
                tool: call.name,
                params,
            }]));
        }
    }
    None
}

fn extract_balanced_json_objects(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start_idx = None;
    let mut in_str = false;
    let mut escaped = false;

    for (idx, ch) in text.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start_idx = Some(idx);
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start_idx {
                        out.push(&text[s..=idx]);
                    }
                    start_idx = None;
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_tool_call_and_bare_shapes() {
        let qwen = "<think>ok</think>\n<tool_call>\n{\"name\": \"web_search\", \"arguments\": \"{\\\"query\\\": \\\"rust\\\"}\"}\n</tool_call>";
        match parse_output(qwen) {
            AgentOutput::Plan(steps) => {
                assert_eq!(steps.len(), 1);
                assert_eq!(steps[0].tool, "web_search");
                assert_eq!(steps[0].params["query"], "rust");
            }
            other => panic!("expected Plan, got {other:?}"),
        }

        let bare = r#"Sure! {"tool":"datetime_calc","params":{"action":"now"}}"#;
        match parse_output(bare) {
            AgentOutput::Plan(steps) => {
                assert_eq!(steps.len(), 1);
                assert_eq!(steps[0].tool, "datetime_calc");
            }
            other => panic!("expected Plan, got {other:?}"),
        }
    }

    #[test]
    fn detects_unexecuted_intent_and_broken_tool_calls() {
        assert!(looks_like_unexecuted_tool_intent(
            "Let me try a different approach. I will search for today's football matches."
        ));
        assert!(!looks_like_unexecuted_tool_intent("The match finished 2-1."));
        assert!(looks_like_failed_tool_call("{\"tool\": \"web_search\", \"params\":"));
    }
}
