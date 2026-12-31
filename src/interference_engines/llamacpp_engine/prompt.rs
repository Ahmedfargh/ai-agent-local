use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::mtmd::mtmd_default_marker;

use crate::interference_engines::interfernce_interface::{ChatRole, InferenceRequest};

pub(super) fn format_prompt(model: &LlamaModel, req: &InferenceRequest) -> Result<String, String> {
    let mut chat = Vec::with_capacity(req.messages.len() + 1);
    if !req.system_prompt.trim().is_empty() {
        chat.push(
            LlamaChatMessage::new("system".to_string(), req.system_prompt.clone())
                .map_err(|e| format!("Invalid system message: {e}"))?,
        );
    }

    let last_user_idx = req
        .messages
        .iter()
        .rposition(|(role, _)| *role == ChatRole::User);
    for (idx, (role, content)) in req.messages.iter().enumerate() {
        let role_str = match role {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
        };
        let msg_content = if Some(idx) == last_user_idx && !req.images.is_empty() {
            let markers = vec![mtmd_default_marker(); req.images.len()].join("\n");
            format!("{markers}\n{content}")
        } else {
            content.clone()
        };
        chat.push(
            LlamaChatMessage::new(role_str.to_string(), msg_content)
                .map_err(|e| format!("Invalid chat message: {e}"))?,
        );
    }

    let tmpl = model
        .chat_template(None)
        .map_err(|e| format!("Failed reading GGUF chat template: {e}"))?;
    let mut formatted = model
        .apply_chat_template(&tmpl, &chat, true)
        .map_err(|e| format!("Failed applying GGUF chat template: {e}"))?;

    if !req.enable_thinking && !formatted.ends_with("<think>\n\n</think>\n\n") {
        formatted.push_str("<think>\n\n</think>\n\n");
    }
    Ok(formatted)
}
