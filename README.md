# ai-agent-local (`rust-ai`)

A local-first AI agent written in **Rust**, powered by quantized GGUF models via [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs), designed for **RAG memory (Qdrant)**, **streaming responses**, and **extensible tool execution** — with zero cloud API dependencies.

---

## Features

- **Local Quantized LLM Inference** — Runs quantized `.gguf` models (e.g. `Qwen3-4B-Q4_K_M.gguf`) directly in-process via `mistralrs` behind the `InterfenceEngine` trait (`MistralEngine`).
- **Local ONNX Embeddings (`nomic-embed-text-v1.5`)** — Runs `model-int8.onnx` locally via `ort 2.0` (`load-dynamic`) + `tokenizers`, with masked mean pooling, LayerNorm, and L2 normalization behind `EmbeddingTrait`.
- **Qdrant RAG Pipeline** — `RagPipeline` composes `EmbeddingTrait` + `VectorStore` (`QdrantStore` via gRPC) for document chunking/ingestion and token-budgeted context retrieval (`rag_ctx`), with graceful fallback when Qdrant is offline.
- **SOLID Agent Core & Tool Loop** — `AgentCore` implements `AgentInterface`, orchestrating lazy loading, RAG retrieval, streaming inference (`[TTFT]` timing), and multi-step tool execution via `ToolFactory` (`AiTool`).
- **Built-in Tools (13 async `AiTool` modules via `ToolFactory`)**:
  - **System & Device**: `device_info` (OS, motherboard, CPU, RAM/swap, disks, network, sensors, GPUs, top processes), `device_explorer` (bounded list/stat/read/find), `command_tools` (allowlisted shell execution), `clipboard_tool` (system clipboard read/write).
  - **Web & HTTP**: `web_search` (DuckDuckGo search), `scraper` (fetch URL + HTML-to-text extraction), `http_request` (GET/POST/PUT/DELETE JSON client).
  - **Knowledge & Memory**: `rag_ingest` (index local files/directories or text into Qdrant), `memory_note` (save/recall long-term facts in Qdrant), `conversation_loader` (list/load saved sessions).
  - **Developer & Files**: `file_editor` (scoped write/patch inside `working_dir`), `code_search` (regex search across files), `git_tool` (read-only `status`, `diff`, `log`, `branch`).
- **Typed JSON Configuration** — Centralized, validated settings in [`agent_settings.json`](./agent_settings.json).
- **Architecture Diagrams** — Component rationale, UML structure, prompt pipeline, and RAG/embedding flows documented in [`Untitled Diagram.drawio`](./Untitled%20Diagram.drawio).

---

## Project Structure

```text
rust-ai/
├── Cargo.toml                                  # Crate manifest & dependencies
├── Makefile                                    # Build, test, run, and Qdrant targets
├── agent_settings.json                         # Runtime config (model, prompt, embedding, RAG, tools)
├── Untitled Diagram.drawio                     # 4-page architecture & pipeline diagrams
└── src/
    ├── main.rs                                 # CLI REPL entrypoint & streaming output
    ├── config.rs                               # Strongly-typed config loader & validator
    ├── agent.rs                                # Agent module exports
    ├── agent/
    │   ├── interface.rs                        # AgentInterface trait & PlanStep / AgentOutput
    │   └── core.rs                             # AgentCore orchestrator & tool-plan loop
    ├── interference_engines.rs                 # Inference module exports
    ├── interference_engines/
    │   ├── interfernce_interface.rs            # InterfenceEngine trait & BoxStream alias
    │   └── mistralrs_engine/
    │       └── mistral_engine.rs               # GGUF mistral.rs implementation
    ├── rag.rs                                  # RAG module exports
    ├── rag/
    │   ├── pipeline.rs                         # RagPipeline (chunking, ingest, retrieve, pack)
    │   ├── embedding/
    │   │   ├── interface/embedding_trait.rs    # EmbeddingTrait
    │   │   └── onnex_embedding/onnex_embedding.rs # NomicOnnxEmbedder (ort + tokenizers)
    │   └── vector_store/
    │       ├── interface.rs                    # VectorStore trait & VectorChunk / RetrievedChunk
    │       └── qdrant_db/vector_store.rs       # QdrantStore gRPC implementation
    ├── tools.rs                                # Tools module exports
    └── tools/
        ├── interface.rs                        # Async AiTool trait & ToolFuture alias
        ├── factory.rs                          # ToolFactory registry
        ├── command_tool.rs                     # Allowlisted shell command execution
        ├── conversation_loader_tool.rs         # Saved session list & loader
        ├── scraper_tool.rs                     # Web page fetch & HTML-to-text extractor
        ├── web_search_tool.rs                  # DuckDuckGo web search
        ├── http_request_tool.rs                # HTTP/JSON API client
        ├── rag_ingest_tool.rs                  # Index files/text into Qdrant RAG
        ├── memory_note_tool.rs                 # Save/recall long-term facts in Qdrant
        ├── file_editor_tool.rs                 # Scoped file write & patch
        ├── code_search_tool.rs                 # Regex code search
        ├── git_tool.rs                         # Read-only git inspector
        ├── clipboard_tool.rs                   # System clipboard read/write
        ├── device_info_tool.rs                 # Hardware/OS/GPU/process inspector
        └── device_explorer_tool.rs             # Bounded filesystem explorer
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
   - `thinking.enabled` / `thinking.stream_reasoning` — toggle Qwen3 `<think>` reasoning and live streaming.
   - `prompt.initial_prompt` — system prompt injected at the start of every request.
   - `embedding.*` — local ONNX embedding paths (`model_dir`, `model_file`, `tokenizer_file`, `onnx_runtime_lib`), `dimensions` (`768`), prefixes (`search_query: ` / `search_document: `), and thread count.
   - `memory.*` — Qdrant endpoint (`http://localhost:6334`), `collection_name`, `vector_size` (must match `embedding.dimensions`), `top_k`, `score_threshold`, and chunking settings.
   - `tools.*` — enabled tools (`command_tools`, `conversation_loader`, `scraper`, `web_search`, `http_request`, `rag_ingest`, `memory_note`, `file_editor`, `code_search`, `git_tool`, `clipboard_tool`, `device_info`, `device_explorer`), command allowlist/blocklist, HTTP scraper limits, and filesystem explorer bounds.
3. **Validate your config**:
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
| `make run` | Build and run in `--release` mode with `-C target-cpu=native` |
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

## Troubleshooting

- **Model loading or inference is extremely slow**: Always compile and run with **`--release`** (`make run`). Debug builds (`cargo run`) disable SIMD/AVX2 optimizations and can be 20–50× slower on CPU.
- **Linker fails with `SIGBUS` (`signal 7 [Bus error]`)**: Usually caused by running out of free disk space during linking. Free space with `make clean` or set `TARGET_DIR` / `CARGO_TARGET_DIR` to a drive with ≥ 10 GB free.
- **Config parse/validation error on startup**: `AgentSettings` uses `#[serde(deny_unknown_fields)]` and validates token budgets and sampling ranges. Run `make test-config` to pinpoint the exact field.
