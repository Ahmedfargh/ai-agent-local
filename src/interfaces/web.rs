use std::sync::Arc;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;

use crate::agent::core::AgentCore;
use crate::config::AgentSettings;
use crate::interference_engines::interfernce_interface::InterfenceEngine;
use crate::interfaces::ws::handle_websocket;
use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;
use crate::rag::vector_store::interface::VectorStore;

const FALLBACK_HTML: &str = include_str!("fallback_ui.html");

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

    if path == "/ws" && head.to_ascii_lowercase().contains("upgrade: websocket") {
        return handle_websocket(stream, agent).await;
    }

    let mut discard = vec![0u8; 8192];
    let _ = stream.read(&mut discard).await?;

    match (method, path) {
        ("GET", "/") => {
            let html = std::fs::read_to_string("frontend/dist/index.html")
                .unwrap_or_else(|_| FALLBACK_HTML.to_string());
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
