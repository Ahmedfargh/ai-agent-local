use std::sync::Arc;

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::tungstenite::Message;

use crate::agent::core::AgentCore;
use crate::config::AgentSettings;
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

pub async fn run<I, E, V>(
    agent: AgentCore<I, E, V>,
    settings: &AgentSettings,
    port: u16,
) -> Result<(), Box<dyn std::error::Error>>
where
    I: InterfenceEngine<Error = String> + Send + Sync + 'static,
    E: EmbeddingTrait + Sync + Send + 'static,
    V: VectorStore + Sync + Send + 'static,
{
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).await?;
    println!("\x1b[32m🌐 Vue.js + WebSocket UI listening on http://{addr}\x1b[0m");

    let shared_agent = Arc::new(Mutex::new(agent));
    let engine_name = settings.model.engine.clone();
    let rag_enabled = settings.memory.rag_enabled;

    loop {
        let (stream, _) = listener.accept().await?;
        let agent = Arc::clone(&shared_agent);
        let engine = engine_name.clone();
        tokio::spawn(async move {
            let _ = handle_connection(stream, agent, &engine, rag_enabled).await;
        });
    }
}

async fn handle_connection<I, E, V>(
    mut stream: TcpStream,
    agent: Arc<Mutex<AgentCore<I, E, V>>>,
    engine: &str,
    rag_enabled: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    I: InterfenceEngine<Error = String> + Send + Sync + 'static,
    E: EmbeddingTrait + Sync + Send + 'static,
    V: VectorStore + Sync + Send + 'static,
{
    let mut peek_buf = [0u8; 2048];
    let n = stream.peek(&mut peek_buf).await?;
    if n == 0 {
        return Ok(());
    }
    let head = String::from_utf8_lossy(&peek_buf[..n]);
    let request_line = head.lines().next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");

    if path == "/ws"
        && head
            .to_ascii_lowercase()
            .contains("upgrade: websocket")
    {
        return handle_websocket(stream, agent).await;
    }

    let mut discard = vec![0u8; 8192];
    let _ = stream.read(&mut discard).await?;

    match (method, path) {
        ("GET", "/") => {
            let html = std::fs::read_to_string("frontend/dist/index.html")
                .unwrap_or_else(|_| INDEX_HTML.to_string());
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", &html).await?;
        }
        ("GET", p) if p.starts_with("/assets/") && !p.contains("..") => {
            let file_path = format!("frontend/dist{p}");
            if let Ok(content) = std::fs::read_to_string(&file_path) {
                let ctype = if p.ends_with(".js") {
                    "application/javascript; charset=utf-8"
                } else if p.ends_with(".css") {
                    "text/css; charset=utf-8"
                } else {
                    "application/octet-stream"
                };
                write_response(&mut stream, "200 OK", ctype, &content).await?;
            } else {
                write_response(&mut stream, "404 Not Found", "text/plain", "Not Found").await?;
            }
        }
        ("GET", "/api/health") => {
            let body = format!(r#"{{"status":"ok","engine":"{engine}","rag":{rag_enabled}}}"#);
            write_response(&mut stream, "200 OK", "application/json", &body).await?;
        }
        _ => {
            write_response(&mut stream, "404 Not Found", "text/plain", "Not Found").await?;
        }
    }

    Ok(())
}

async fn handle_websocket<I, E, V>(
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
                let payload = serde_json::to_string(&WsEvent::Error {
                    message: format!("Invalid JSON: {e}"),
                })?;
                let _ = ws_tx.send(Message::Text(payload.into())).await;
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
            let payload = serde_json::to_string(&WsEvent::Token { text: tok })?;
            if ws_tx.send(Message::Text(payload.into())).await.is_err() {
                break;
            }
        }

        match handle.await {
            Ok(Ok(reply)) => {
                let payload = serde_json::to_string(&WsEvent::Done { reply })?;
                let _ = ws_tx.send(Message::Text(payload.into())).await;
            }
            Ok(Err(e)) => {
                let payload = serde_json::to_string(&WsEvent::Error { message: e })?;
                let _ = ws_tx.send(Message::Text(payload.into())).await;
            }
            Err(e) => {
                let payload = serde_json::to_string(&WsEvent::Error {
                    message: format!("Agent task failed: {e}"),
                })?;
                let _ = ws_tx.send(Message::Text(payload.into())).await;
            }
        }
    }

    Ok(())
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> Result<(), std::io::Error> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

const INDEX_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rust-ai — Vue + WebSocket</title>
<script src="https://unpkg.com/vue@3/dist/vue.global.prod.js"></script>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; height: 100vh; }
  #app { display: flex; flex-direction: column; height: 100vh; }
  header { padding: 12px 20px; background: #111827; border-bottom: 1px solid #1f2937; display: flex; justify-content: space-between; align-items: center; }
  .brand { font-weight: 700; font-size: 16px; color: #38bdf8; }
  .status { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #1f2937; }
  .status.ok { color: #4ade80; border: 1px solid #166534; }
  .status.off { color: #f87171; border: 1px solid #7f1d1d; }
  .actions { display: flex; gap: 8px; padding: 10px 20px; background: #0f172a; border-bottom: 1px solid #1e293b; flex-wrap: wrap; }
  .chip { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 6px 12px; border-radius: 8px; font-size: 12px; cursor: pointer; }
  .chip:hover { border-color: #38bdf8; color: #fff; }
  .chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 820px; padding: 12px 16px; border-radius: 12px; white-space: pre-wrap; line-height: 1.55; font-size: 14px; }
  .msg.user { align-self: flex-end; background: #0284c7; color: #fff; }
  .msg.bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .msg .meta { font-size: 11px; opacity: 0.7; margin-bottom: 4px; }
  form { display: flex; gap: 8px; padding: 12px 20px; background: #111827; border-top: 1px solid #1f2937; }
  input { flex: 1; padding: 10px 14px; border-radius: 8px; border: 1px solid #374151; background: #0b1120; color: #f8fafc; font-size: 14px; }
  button.send { padding: 10px 20px; border-radius: 8px; border: 0; background: #0ea5e9; color: #fff; font-weight: 600; cursor: pointer; }
  button.send:disabled { opacity: 0.5; cursor: not-allowed; }
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="brand">rust-ai · Local Agent</div>
    <div class="status" :class="connected ? 'ok' : 'off'">
      {{ connected ? 'WebSocket Connected' : 'Disconnected' }}
    </div>
  </header>

  <div class="actions">
    <button class="chip" @click="quickAction('Run device_info and summarize my system health')">System Health</button>
    <button class="chip" @click="quickAction('Capture a photo using run_camera_tool')">Webcam Photo</button>
    <button class="chip" @click="quickAction('Record a 3s video using capture_video_camera')">Record Video</button>
    <button class="chip" @click="messages = []">Clear Chat</button>
  </div>

  <div class="chat" ref="chatEl">
    <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role">
      <div class="meta" v-if="m.images && m.images.length">📎 {{ m.images.join(', ') }}</div>
      {{ m.text }}
    </div>
  </div>

  <form @submit.prevent="send">
    <input v-model="imagePath" placeholder="Optional image path..." style="max-width: 240px" />
    <input v-model="prompt" placeholder="Ask anything or trigger a web action..." autofocus />
    <button class="send" type="submit" :disabled="!connected || busy">
      {{ busy ? 'Streaming...' : 'Send' }}
    </button>
  </form>
</div>

<script>
const { createApp, ref, nextTick, onMounted } = Vue;
createApp({
  setup() {
    const ws = ref(null);
    const connected = ref(false);
    const busy = ref(false);
    const prompt = ref('');
    const imagePath = ref('');
    const messages = ref([]);
    const chatEl = ref(null);

    const scrollBottom = () => nextTick(() => {
      if (chatEl.value) chatEl.value.scrollTop = chatEl.value.scrollHeight;
    });

    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const sock = new WebSocket(`${proto}//${location.host}/ws`);
      sock.onopen = () => { connected.value = true; };
      sock.onclose = () => {
        connected.value = false;
        busy.value = false;
        setTimeout(connect, 2000);
      };
      sock.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        const last = messages.value[messages.value.length - 1];
        if (data.type === 'token' && last && last.role === 'bot') {
          last.text += data.text;
          scrollBottom();
        } else if (data.type === 'done') {
          if (last && last.role === 'bot' && !last.text && data.reply) {
            last.text = data.reply;
          }
          busy.value = false;
          scrollBottom();
        } else if (data.type === 'error') {
          if (last && last.role === 'bot') last.text = 'Error: ' + data.message;
          busy.value = false;
        }
      };
      ws.value = sock;
    };

    const sendPayload = (text, imgs) => {
      if (!ws.value || !connected.value || busy.value || !text.trim()) return;
      messages.value.push({ role: 'user', text, images: imgs });
      messages.value.push({ role: 'bot', text: '' });
      busy.value = true;
      scrollBottom();
      ws.value.send(JSON.stringify({ prompt: text, images: imgs }));
    };

    const send = () => {
      const imgs = imagePath.value.trim() ? [imagePath.value.trim()] : [];
      const text = prompt.value.trim();
      if (!text) return;
      prompt.value = '';
      sendPayload(text, imgs);
    };

    const quickAction = (text) => sendPayload(text, []);

    onMounted(connect);
    return { connected, busy, prompt, imagePath, messages, chatEl, send, quickAction };
  }
}).mount('#app');
</script>
</body>
</html>"#;
