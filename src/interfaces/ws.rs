use std::sync::Arc;

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::tungstenite::Message;

use crate::agent::core::AgentCore;
use crate::interference_engines::interfernce_interface::InterfenceEngine;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::vector_store::interface::VectorStore;

#[derive(Deserialize)]
struct WsChatRequest {
    prompt: String,
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum WsEvent {
    #[serde(rename = "token")]
    Token { text: String },
    #[serde(rename = "done")]
    Done { reply: String },
    #[serde(rename = "error")]
    Error { message: String },
}

pub async fn handle_websocket<I, E, V>(
    stream: TcpStream,
    agent: Arc<Mutex<AgentCore<I, E, V>>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    I: InterfenceEngine<Error = String> + Send + Sync + 'static,
    E: EmbeddingTrait + Sync + Send + 'static,
    V: VectorStore + Sync + Send + 'static,
{
    let ws_stream = tokio_tungstenite::accept_async(stream).await?;
    let (mut ws_tx, mut ws_rx) = ws_stream.split();

    while let Some(msg) = ws_rx.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(_) => break,
        };
        if !msg.is_text() {
            if msg.is_close() {
                break;
            }
            continue;
        }

        let req: WsChatRequest = match serde_json::from_str(msg.to_text().unwrap_or("")) {
            Ok(r) => r,
            Err(e) => {
                send_event(
                    &mut ws_tx,
                    &WsEvent::Error {
                        message: format!("Invalid JSON: {e}"),
                    },
                )
                .await?;
                continue;
            }
        };

        let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<String>();
        let agent_clone = Arc::clone(&agent);
        let prompt = req.prompt;
        let images = req.images;

        let handle = tokio::spawn(async move {
            let mut guard = agent_clone.lock().await;
            guard
                .run_streaming_with_images(&prompt, images, |tok| {
                    let _ = tok_tx.send(tok.to_string());
                })
                .await
        });

        while let Some(tok) = tok_rx.recv().await {
            if send_event(&mut ws_tx, &WsEvent::Token { text: tok })
                .await
                .is_err()
            {
                break;
            }
        }

        let final_event = match handle.await {
            Ok(Ok(reply)) => WsEvent::Done { reply },
            Ok(Err(e)) => WsEvent::Error { message: e },
            Err(e) => WsEvent::Error {
                message: format!("Agent task failed: {e}"),
            },
        };
        let _ = send_event(&mut ws_tx, &final_event).await;
    }

    Ok(())
}

async fn send_event<S>(
    ws_tx: &mut S,
    event: &WsEvent,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    S: SinkExt<Message> + Unpin,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let payload = serde_json::to_string(event)?;
    ws_tx.send(Message::Text(payload.into())).await?;
    Ok(())
}
