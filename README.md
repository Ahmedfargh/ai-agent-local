# ai-agent-local (`rust-ai`)

A local-first AI agent written in **Rust**, powered by quantized GGUF models via [`llama-cpp-2`](https://github.com/utilityai/llama-cpp-rs) (`LlamaCppEngine`, default) or [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs) (`MistralEngine`), designed for **RAG memory (Qdrant)**, **semantic tool routing**, **streaming responses**, **multimodal vision (`mtmd` / `mmproj`)**, **CLI & Vue 3 WebSocket UI**, and **26 extensible async tools** — with zero cloud API dependencies.

---

## Features

- **Local Quantized LLM Inference** — Runs quantized `.gguf` models (e.g. `Qwen3-4B-Q4_K_M.gguf`) directly in-process via `llama-cpp-2` (`LlamaCppEngine`) or `mistralrs` (`MistralEngine`) behind `InterfenceEngine` and `ActiveEngine`, selectable via `"engine"` in `agent_settings.json`.
- **Local ONNX Embeddings (`nomic-embed-text-v1.5`)** — Runs `model-int8.onnx` locally via `ort 2.0` (`load-dynamic`) + `tokenizers`, with masked mean pooling, LayerNorm, and L2 normalization behind `EmbeddingTrait`.
- **Qdrant RAG Pipeline & Semantic Tool Routing** — `RagPipeline` composes `EmbeddingTrait` + `VectorStore` (`QdrantStore` via gRPC) for document chunking/ingestion and token-budgeted context retrieval. `AgentCore` reuses a single per-turn ONNX query embedding for both Qdrant RAG and top-K tool selection (keeping the static prompt compact at ~600 tokens).
- **SOLID Agent Core & Parallel Tool Loop** — `AgentCore` implements `AgentInterface`, orchestrating [`AGENT.md`](./AGENT.md) role instructions, date-aware turns, adaptive `<think>` reasoning (fast Step 0 tool planning, reasoning over tool results on Step 1+), multi-format `<tool_call>`/JSON plan parsing with retries and URL-guess guards, parallel `join_all` tool execution, `tool_timeout_secs` enforcement, and per-tool debug logging (`data/logs/tools.log` & `data/logs/<tool>.log`).
- **Interactive CLI & Vue 3 WebSocket UI** — `make run` launches the `rustyline` + `indicatif` CLI (with pasted/dragged image & video path support), and `make run-web` serves the dark-mode **Vue 3 + Vite** WebSocket UI (`frontend/`) on `http://127.0.0.1:3000`.
- **Built-in Tools (26 async `AiTool` folders via `ToolFactory` + SOLID abstractions)**:
  - **System, Diagnostics & Hardware**: `device_info` (OS, motherboard, CPU, RAM/swap, disks, network, sensors, GPUs, top processes), `device_diagnose` (`health`, `disk_usage`, `battery`, `services`, `logs`, `ports`), `device_explorer` (bounded list/stat/read/find), `process_tool` (find process / `/proc/<pid>` / `journalctl -u` / `systemctl` units), `package_tool` (read-only `pacman` / `dpkg` package & cache inspector), `net_diag` (DNS, TCP port latency, `ping`, Wi-Fi via `nmcli`, local/public IP), `notify_tool` (`notify-send`), `command_tools` (allowlisted shell execution), `clipboard_tool` (system clipboard read/write), `run_camera_tool` (OpenCV V4L2 webcam capture to PNG with configurable `path`, `width`, `height`), `capture_video_camera` (OpenCV V4L2 webcam video recording to MP4 + PNG keyframe extraction).
  - **Web, Browser & HTTP**: `web_search` (concurrent Google + Bing meta-search), `scraper` (HTML `<main>`/`<article>` extraction + injected `DomRenderer` JS fallback), `browser_tool` (isolated headless Chrome DOM dump & interactive CDP WebSocket `goto`/`snapshot`/`click`/`type`/`eval`), `http_request` (GET/POST/PUT/DELETE JSON client).
  - **Knowledge, Tasks & Memory**: `rag_ingest` (index local files/directories or text into Qdrant), `memory_note` (save/recall long-term facts in Qdrant), `conversation_loader` (list/load saved sessions), `todo_tool` (persistent SQLite todo list & key-value store via `sqlite3`).
  - **Developer, Files & Utilities**: `file_editor` (scoped write/patch inside `working_dir`), `code_search` (regex search across files), `git_tool` (read-only `status`, `diff`, `log`, `branch`), `cargo_tool` (`check`, `test`, `clippy`, `fmt`), `pdf_reader` (`pdftotext` / `pdfinfo`), `archive_tool` (list/extract/create `.zip` & `.tar.gz` with zip-slip checks), `datetime_calc` (local/UTC time, safe math parser, date diffs).
- **Declarative Prompt & Typed JSON Config** — Agent role and tool rules live in [`AGENT.md`](./AGENT.md); runtime settings are validated in [`agent_settings.json`](./agent_settings.json).
- **Architecture Diagrams** — Component rationale, UML structure, prompt pipeline, and RAG/embedding flows documented in [`Untitled Diagram.drawio`](./Untitled%20Diagram.drawio).

---

## Project Structure

```text
rust-ai/
├── Cargo.toml                                  # Crate manifest & dependencies
├── Makefile                                    # Build, test, run, and Qdrant targets
├── AGENT.md                                    # Agent system role, core rules, and tool rules
├── agent_settings.json                         # Runtime config (model, prompt, embedding, RAG, tools)
├── Untitled Diagram.drawio                     # 4-page architecture & pipeline diagrams
└── src/
    ├── main.rs                                 # CLI REPL entrypoint & streaming output
    ├── config.rs                               # Strongly-typed config loader & validator
    ├── config/
    │   └── schema.rs                           # AgentSettings & sub-config structs
    ├── interfaces.rs                           # CLI & Web interface exports
    ├── interfaces/
    │   ├── cli.rs                              # Interactive rustyline CLI & media path parser
    │   ├── web.rs                              # HTTP server & Vue 3 static asset serving
    │   ├── ws.rs                               # WebSocket /ws real-time token streaming
    │   └── fallback_ui.html                    # Fallback HTML when frontend/dist is absent
    ├── agent.rs                                # Agent module exports
    ├── agent/
    │   ├── context.rs                          # Query embedding, RAG retrieval & active tool selection
    │   ├── interface.rs                        # AgentInterface trait & PlanStep / AgentOutput
    │   ├── core.rs                             # AgentCore orchestrator & multi-step tool loop
    │   ├── parser.rs                           # Multi-format JSON / <tool_call> parser & retry checks
    │   ├── prompt.rs                           # System/user/followup prompts & history trimming
    │   ├── router.rs                           # Semantic + keyword hybrid ToolRouter
    │   ├── runner.rs                           # Parallel ToolRunner, timeouts, URL guard & debug logs
    │   ├── stream.rs                           # Delta streaming & ThinkFilter integration
    │   └── thinking.rs                         # Chunk-safe ThinkFilter & strip_think helper
    ├── interference_engines.rs                 # Inference module exports (ActiveEngine)
    ├── interference_engines/
    │   ├── interfernce_interface.rs            # Engine-agnostic InterfenceEngine, InferenceRequest & StreamDelta
    │   ├── llamacpp_engine/
    │   │   ├── mod.rs                          # LlamaCppEngine lifecycle & token streaming
    │   │   ├── eval.rs                         # KV-cache prefix reuse, chunked decode & mtmd image eval
    │   │   └── prompt.rs                       # GGUF chat-template & <__media__> formatting
    │   └── mistralrs_engine/
    │       └── mistral_engine.rs               # GGUF mistral.rs implementation
    ├── rag.rs                                  # RAG module exports
    ├── rag/
    │   ├── chunker.rs                          # Overlap text chunking, context packing & stable IDs
    │   ├── pipeline.rs                         # RagPipeline (ingest, retrieve, delete)
    │   ├── embedding/
    │   │   ├── interface/embedding_trait.rs    # EmbeddingTrait
    │   │   └── onnex_embedding/onnex_embedding.rs # NomicOnnxEmbedder (ort + tokenizers)
    │   └── vector_store/
    │       ├── interface.rs                    # VectorStore trait & VectorChunk / RetrievedChunk
    │       └── qdrant_db/vector_store.rs       # QdrantStore gRPC implementation
    ├── tools.rs                                # Tools module exports
    └── tools/
        ├── interface.rs                        # Segregated AiTool & DomRenderer traits (ISP + DIP)
        ├── shared.rs                           # Shared clamp_output, HTTP client, blocking cmd & HTML cleaner
        ├── factory.rs                          # ToolFactory DI registry & alias resolver
        ├── archive/mod.rs                      # .zip / .tar.gz list, safe extract, create
        ├── browser/{mod.rs, cdp.rs}            # Headless Chrome DOM dump & CDP WebSocket client
        ├── cargo/mod.rs                        # Workspace cargo check/test/clippy/fmt
        ├── clipboard/mod.rs                    # System clipboard read/write
        ├── code_search/mod.rs                  # Regex code search
        ├── command/mod.rs                      # Allowlisted shell command execution
        ├── conversation_loader/mod.rs          # Saved session list & loader
        ├── datetime_calc/{mod.rs, parser.rs}   # Local/UTC time, math parser/eval, date diff
        ├── device_diagnose/{mod.rs, health.rs, disk.rs} # Health, disk usage, battery, services, logs, ports
        ├── device_explorer/mod.rs              # Bounded filesystem explorer
        ├── device_info/mod.rs                  # Hardware/OS/GPU/process inspector
        ├── file_editor/mod.rs                  # Scoped file write & patch
        ├── git/mod.rs                          # Read-only git inspector
        ├── http_request/mod.rs                 # HTTP/JSON API client
        ├── memory_note/mod.rs                  # Save/recall long-term facts in Qdrant
        ├── net_diag/mod.rs                     # DNS, TCP port check, ping, Wi-Fi, IP
        ├── notify/mod.rs                       # Linux desktop notifications (notify-send)
        ├── opencv/{mod.rs, run_camera.rs, capture_video_camera.rs} # Webcam photo & MP4/AVI video capture
        ├── package/mod.rs                      # Read-only pacman / dpkg package & cache inspector
        ├── pdf_reader/mod.rs                   # Local PDF text/metadata extractor (pdftotext/pdfinfo)
        ├── process/mod.rs                      # Process inspection & systemd unit logs
        ├── rag_ingest/mod.rs                   # Index files/text into Qdrant RAG
        ├── scraper/mod.rs                      # Web page fetch + injected DomRenderer JS fallback
        ├── todo_sqlite/mod.rs                  # Persistent SQLite todo list & KV store
        └── web_search/{mod.rs, parsers.rs}     # Concurrent Google & Bing search + parsers
```

---

## Prerequisites

- **Rust toolchain**: `rustc >= 1.88` (Rust 2024 edition; required by `mistralrs 0.8.1`)
- **C/C++ compiler & CMake**: Required for native dependencies (`aws-lc-sys`, `esaxx-rs`, etc.)
- **Disk space**: At least **10 GB** free for release compilation artifacts (`target/`)
- **Local GGUF Model**: A quantized GGUF model file (default config expects `Qwen3-4B-Q4_K_M.gguf`)
- **Local ONNX Embedding Model *(for RAG)***: `nomic-embed-text-v1.5` ONNX files (`model-int8.onnx`, `tokenizer.json`) + `libonnxruntime.so` (1.31.x, loaded dynamically via `ort`)
- **Docker** *(optional)*: For running a local Qdrant vector database

---

## Installation & Compilation

First, clone the repository on any OS:

```bash
git clone git@github.com:Ahmedfargh/ai-agent-local.git
cd ai-agent-local
```
*(Or via HTTPS: `git clone https://github.com/Ahmedfargh/ai-agent-local.git`)*

---

### Linux — Arch Linux

1. **Install build dependencies and Rust**:
   ```bash
   sudo pacman -S --needed base-devel cmake pkgconf openssl git rustup
   rustup default stable
   ```
   *(Optional: `sudo pacman -S cuda` for NVIDIA GPU acceleration, or `docker` for Qdrant.)*

2. **Compile & run (optimized for your CPU's AVX2/FMA instructions)**:
   ```bash
   make build
   make run
   ```
   Or directly with Cargo:
   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   RUSTFLAGS="-C target-cpu=native" cargo run --release
   ```

---

### Linux — Ubuntu / Debian

1. **Install build dependencies**:
   ```bash
   sudo apt update
   sudo apt install -y build-essential cmake pkg-config libssl-dev curl git
   ```

2. **Install Rust (via `rustup`)**:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   rustup update stable
   ```

3. **Compile & run**:
   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   RUSTFLAGS="-C target-cpu=native" cargo run --release
   ```
   *(Or `make build && make run`.)*

---

### Linux — Fedora

1. **Install build dependencies**:
   ```bash
   sudo dnf install -y gcc gcc-c++ make cmake pkgconf-pkg-config openssl-devel perl curl git
   ```

2. **Install Rust (via `rustup`)**:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   rustup update stable
   ```

3. **Compile & run**:
   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   RUSTFLAGS="-C target-cpu=native" cargo run --release
   ```
   *(Or `make build && make run`.)*

---

### Windows

1. **Install prerequisites**:
   - Install **Visual Studio Build Tools** with the **"Desktop development with C++"** workload (provides MSVC `cl.exe` and Windows SDK).
   - Install **CMake** (`winget install Kitware.CMake`) and **Git** (`winget install Git.Git`).
   - Install **Rust** from [rustup.rs](https://rustup.rs/) (`winget install Rustlang.Rustup`) and ensure `stable-x86_64-pc-windows-msvc` is active:
     ```powershell
     rustup default stable
     rustc --version
     ```
   - *(Optional, NVIDIA GPU)*: Install the **CUDA Toolkit** if enabling `mistralrs` CUDA features.

2. **Compile & run (PowerShell)**:
   ```powershell
   $env:RUSTFLAGS="-C target-cpu=native"
   cargo build --release
   cargo run --release
   ```

3. **Update model path in `agent_settings.json`**:
   Change `model.model_dir` to a Windows path (using forward slashes or escaped backslashes), e.g.:
   ```json
   "model_dir": "C:/Users/YourName/Downloads"
   ```

---

### macOS (Apple Silicon & Intel)

1. **Install prerequisites**:
   ```bash
   xcode-select --install
   brew install cmake pkg-config
   ```

2. **Install Rust**:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   rustup update stable
   ```

3. **Enable Apple GPU / Accelerate *(recommended on Apple Silicon)***:
   In `Cargo.toml`, update `mistralrs` to enable Metal (M1/M2/M3/M4) or Accelerate:
   ```toml
   # Apple Silicon (Metal GPU)
   mistralrs = { version = "0.8.1", features = ["metal"] }

   # Or macOS CPU Accelerate framework
   # mistralrs = { version = "0.8.1", features = ["accelerate"] }
   ```
   And set `"force_cpu": false` in `agent_settings.json` when using Metal.

4. **Compile & run**:
   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   RUSTFLAGS="-C target-cpu=native" cargo run --release
   ```
   *(Or `make build && make run`.)*

---

## Optional Hardware Acceleration (`Cargo.toml`)

`mistralrs 0.8.1` supports the following accelerator features in `Cargo.toml`:

| Platform / Hardware | Feature in `Cargo.toml` | Notes |
|---|---|---|
| NVIDIA GPU (Linux/Windows) | `features = ["cuda"]` (or `["cuda", "flash-attn"]`) | Requires CUDA Toolkit; set `"force_cpu": false` |
| Apple Silicon (macOS) | `features = ["metal"]` | Uses Metal GPU; set `"force_cpu": false` |
| macOS CPU | `features = ["accelerate"]` | Uses Apple Accelerate BLAS |
| Intel CPU (Linux/Windows) | `features = ["mkl"]` | Uses Intel oneMKL for faster CPU matmuls |

---

## Model Setup & Configuration

1. **Download a quantized GGUF model** (e.g., `Qwen3-4B-Q4_K_M.gguf` from Hugging Face) into a local folder such as `~/Downloads` or `./models`.
2. **Edit [`agent_settings.json`](./agent_settings.json)** to match your environment:
   - `model.model_dir` & `model.model_files` — directory and filename(s) of your `.gguf` model.
   - `model.context_window` & `model.max_output_tokens` — token window and generation cap (`prompt.token_budget` must sum to ≤ `context_window`).
   - `model.lazy_load` — load weights on first prompt (`true`) or immediately at startup (`false`).
   - `thinking.enabled` / `thinking.stream_reasoning` — toggle adaptive Qwen3 `<think>` reasoning (runs on tool-result analysis while keeping Step 0 tool picking fast) and live reasoning streaming.
   - `sampling.*` — tuned for reliable JSON tool plans (`temperature: 0.3`, `min_p: 0.05`, `presence_penalty: 0.1`).
   - `prompt.system_prompt_file` / `prompt.initial_prompt` — external markdown prompt ([`AGENT.md`](./AGENT.md)) or inline fallback system prompt, plus `token_budget` allocation.
   - `embedding.*` — local ONNX embedding paths (`model_dir`, `model_file`, `tokenizer_file`, `onnx_runtime_lib`), `dimensions` (`768`), prefixes (`search_query: ` / `search_document: `), and thread count.
   - `memory.*` — Qdrant endpoint (`http://localhost:6334`), `collection_name`, `vector_size` (must match `embedding.dimensions`), `top_k`, `score_threshold`, and chunking settings.
   - `tools.*` — `enabled` list (24 tools), command allowlist/blocklist, HTTP scraper limits, and filesystem explorer bounds.
3. **Debug Tool Outputs**:
   Every tool call writes untruncated timestamps, params, duration, status, and output to `data/logs/tools.log` and `data/logs/<tool_name>.log`.
4. **Validate your config**:
   ```bash
   cargo test config::tests
   ```

---

## Running Qdrant (Optional, for RAG)

Start a local Qdrant instance backed by `./qdrant_storage`:

```bash
make qdrant-up
```

Stop it when finished:

```bash
make qdrant-down
```

---

## Useful Makefile Commands

Run `make help` to see all shortcuts:

| Command | Description |
|---|---|
| `make run` | Build and run CLI in `--release` mode with `-C target-cpu=native` |
| `make run-web` | Build and run Vue 3 + WebSocket Web UI on `http://127.0.0.1:3000` |
| `make build` | Compile optimized release binary |
| `make check` | Fast type & borrow check without linking |
| `make test` | Run all unit tests |
| `make test-config` | Validate `agent_settings.json` against `src/config.rs` |
| `make fmt` / `make lint` | Run `cargo fmt` and `cargo clippy` |
| `make disk` / `make clean` | Inspect disk usage or clean `target/` |
| `make qdrant-up` / `qdrant-down` | Start / stop local Qdrant Docker container |

If your primary drive is low on disk space, redirect `target/` to another drive:

```bash
make run TARGET_DIR="/path/to/external/rust-ai-target"
```

---

## Extending Each Layer (SOLID Guide)

Every subsystem is decoupled behind a Rust trait, so you can swap or add implementations without modifying the rest of the agent.

### 1. Add a New Tool (`AiTool`)

1. **Create a new tool folder** under `src/tools/` (for example `src/tools/my_tool/mod.rs`) implementing [`AiTool`](./src/tools/interface.rs):
   ```rust
   use crate::tools::interface::{AiTool, ToolFuture};

   pub struct MyTool {
       max_chars: usize,
   }

   impl AiTool for MyTool {
       fn name(&self) -> &str {
           "my_tool"
       }

       fn schema(&self) -> String {
           "my_tool(input: string) — concise 1-line description for the LLM".to_string()
       }

       fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
           Box::pin(async move {
               // Parse JSON params or plain string, run logic, and truncate output
               let result = format!("Processed: {params}");
               Ok(result.chars().take(self.max_chars).collect())
           })
       }
   }
   ```
2. **Export it** in [`src/tools.rs`](./src/tools.rs): `pub mod my_tool;`.
3. **Register it** in [`ToolFactory::from_settings`](./src/tools/factory.rs) (or call `factory.register(Arc::new(MyTool { ... }))` in `main.rs`):
   ```rust
   if enabled("my_tool") {
       factory.register(Arc::new(MyTool { max_chars }));
   }
   ```
4. **Enable it** by adding `"my_tool"` to `tools.enabled` in [`agent_settings.json`](./agent_settings.json).

> **Tip**: Keep `schema()` concise (~1 line) and cap output with `max_tool_output_chars` so small local models stay within `context_window`.

---

### 2. Add a New Inference Engine (`InterfenceEngine`)

Swap out `LlamaCppEngine` / `MistralEngine` (for example, to plug in `llama-server`, `vLLM`, or an OpenAI-compatible endpoint):

1. **Create a new module** under `src/interference_engines/` (e.g. `src/interference_engines/vllm_engine.rs`) and export it in [`src/interference_engines.rs`](./src/interference_engines.rs).
2. **Implement [`InterfenceEngine`](./src/interference_engines/interfernce_interface.rs)**:
   ```rust
   use crate::interference_engines::interfernce_interface::{
       BoxStream, InferenceRequest, InterfenceEngine, StreamDelta,
   };

   pub struct CustomEngine { /* client, URL, model state */ }

   impl InterfenceEngine for CustomEngine {
       type Error = String;

       async fn load_model(&mut self) -> Result<bool, Self::Error> {
           // Initialize local weights or verify remote server health
           Ok(true)
       }

       async fn infer(&self, data: RequestBuilder) -> Result<BoxStream<'_, Response>, Self::Error> {
           // Convert request & stream Response::Chunk items via Box::pin(...)
           todo!()
       }
   }
   ```
3. **Wire it in [`src/main.rs`](./src/main.rs)** in place of `MistralEngine::from_config(&settings.model)` — `AgentCore` requires no changes.

---

### 3. Add a New Embedding Model (`EmbeddingTrait`)

Replace or add alongside `NomicOnnxEmbedder` (e.g., `bge-small`, `fastembed`, or an HTTP embedding endpoint):

1. **Create a module** under `src/rag/embedding/` and export it in [`src/rag/embedding.rs`](./src/rag/embedding.rs).
2. **Implement [`EmbeddingTrait`](./src/rag/embedding/interface/embedding_trait.rs)**:
   ```rust
   use crate::rag::embedding::interface::embedding_trait::EmbeddingTrait;

   pub struct CustomEmbedder;

   impl EmbeddingTrait for CustomEmbedder {
       fn embed_query(&self, query: &str) -> Result<Vec<f32>, String> {
           todo!()
       }

       fn embed_document(&self, doc: &str) -> Result<Vec<f32>, String> {
           todo!()
       }
   }
   ```
3. **Sync dimensions**: Ensure `embedding.dimensions` equals `memory.vector_size` in [`agent_settings.json`](./agent_settings.json) (enforced by `AgentSettings::validate()`), and pass your embedder into `RagPipeline::new(embedder, store, settings.memory.clone())`.

---

### 4. Add a New Vector Database (`VectorStore`)

Swap Qdrant for an embedded or remote store (e.g., SQLite-vec, LanceDB, pgvector, or an in-memory store):

1. **Create a module** under `src/rag/vector_store/` and export it in [`src/rag/vector_store.rs`](./src/rag/vector_store.rs).
2. **Implement [`VectorStore`](./src/rag/vector_store/interface.rs)**:
   ```rust
   use crate::rag::vector_store::interface::{RetrievedChunk, VectorChunk, VectorStore};

   pub struct CustomStore;

   impl VectorStore for CustomStore {
       async fn ensure_collection(&self, vector_size: u64) -> Result<(), String> { Ok(()) }
       async fn upsert(&self, chunks: Vec<VectorChunk>) -> Result<(), String> { Ok(()) }
       async fn search(
           &self,
           vector: Vec<f32>,
           top_k: usize,
           score_threshold: f32,
       ) -> Result<Vec<RetrievedChunk>, String> {
           Ok(Vec::new())
       }
       async fn delete_by_source(&self, source: &str) -> Result<(), String> { Ok(()) }
   }
   ```
3. **Pass it to [`RagPipeline::new`](./src/rag/pipeline.rs)** — `RagIngestTool`, `MemoryNoteTool`, and `AgentCore` all work automatically via generics.

---

### 5. Extend or Replace the Agent Core (`AgentInterface`)

- **Extend `AgentCore`**: Edit [`src/agent/core.rs`](./src/agent/core.rs) to customize prompt assembly (`build_system_prompt`), output parsing (`parse_output`), rolling conversation persistence, or multi-step planning.
- **Swap `AgentCore` or expose an API**: Implement [`AgentInterface`](./src/agent/interface.rs) (`process_input` and `execute_plans`) on a new orchestrator, or wrap `AgentCore::run_streaming` inside an `axum` HTTP/SSE endpoint instead of the CLI REPL in [`src/main.rs`](./src/main.rs).

---

### 6. Add New Configuration Fields (`AgentSettings`)

[`AgentSettings`](./src/config.rs) uses `#[serde(deny_unknown_fields)]` so typos fail fast at startup:

1. Add your field/struct to [`src/config.rs`](./src/config.rs) (with `#[derive(Debug, Clone, Serialize, Deserialize)]`).
2. Add range/consistency checks inside `AgentSettings::validate()`.
3. Add the matching JSON key to [`agent_settings.json`](./agent_settings.json).
4. Verify with `make test-config`.

---

## Troubleshooting

- **Model loading or inference is extremely slow**: Always compile and run with **`--release`** (`make run`). Debug builds (`cargo run`) disable SIMD/AVX2 optimizations and can be 20–50× slower on CPU.
- **Linker fails with `SIGBUS` (`signal 7 [Bus error]`)**: Usually caused by running out of free disk space during linking. Free space with `make clean` or set `TARGET_DIR` / `CARGO_TARGET_DIR` to a drive with ≥ 10 GB free.
- **Config parse/validation error on startup**: `AgentSettings` uses `#[serde(deny_unknown_fields)]` and validates token budgets and sampling ranges. Run `make test-config` to pinpoint the exact field.
