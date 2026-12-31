use futures_util::StreamExt;

use crate::agent::thinking::ThinkFilter;
use crate::interference_engines::interfernce_interface::{
    InferenceRequest, InterfenceEngine, StreamDelta,
};

pub(super) async fn stream_reply<I, F>(
    engine: &I,
    req: InferenceRequest,
    stream_reasoning: bool,
    on_token: &mut F,
) -> Result<String, String>
where
    I: InterfenceEngine<Error = String>,
    F: FnMut(&str),
{
    let mut stream = engine.infer(req).await?;
    let mut full = String::new();
    let mut think_filter = ThinkFilter::default();
    let mut announced_think = false;

    while let Some(item) = stream.next().await {
        let StreamDelta {
            content,
            reasoning_content,
        } = item?;

        if let Some(r) = reasoning_content.as_deref().filter(|s| !s.is_empty()) {
            if stream_reasoning {
                on_token(r);
            } else if !announced_think {
                announced_think = true;
                eprintln!("[thinking...]");
            }
        }
        if let Some(c) = content.as_deref().filter(|s| !s.is_empty()) {
            full.push_str(c);
            if stream_reasoning {
                on_token(c);
            } else {
                let (visible, entered_think) = think_filter.push(c);
                if entered_think && !announced_think {
                    announced_think = true;
                    eprintln!("[thinking...]");
                }
                if !visible.is_empty() {
                    on_token(&visible);
                }
            }
        }
    }

    if !stream_reasoning {
        let tail = think_filter.flush();
        if !tail.is_empty() {
            on_token(&tail);
        }
    }

    Ok(full)
}
