# ai-agent-local (`rust-ai`)

A local-first AI agent written in **Rust**, powered by quantized GGUF models via [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs), designed for **RAG memory (Qdrant)**, **streaming responses**, and **extensible tool execution** — with zero cloud API dependencies.

---

## Features

- **Local Quantized LLM Inference** — Runs quantized `.gguf` models (e.g. `Qwen3-4B-Q4_K_M.gguf`) directly in-process via `mistralrs`.
- **Swappable Inference Trait** — Decoupled behind `InterfenceEngine` (`MistralEngine` implementation included).
- **Live Token Streaming & Thinking Control** — Streams both answer tokens and optional chain-of-thought (`reasoning_content`), with `[TTFT]` timing and lazy model loading.
- **Typed JSON Configuration** — Centralized, validated settings in [`agent_settings.json`](./agent_settings.json) covering initial prompt, token window & budget, thinking, sampling, RAG/Qdrant, and tool guardrails.
- **Architecture Diagrams** — System rationale, UML class/trait structure, and prompt pipeline documented in [`Untitled Diagram.drawio`](./Untitled%20Diagram.drawio).

---

## Project Structure

```text
rust-ai/
├── Cargo.toml                         # Crate manifest & dependencies
├── Makefile                           # Common build, test, run, and Qdrant targets
├── agent_settings.json                # Runtime configuration (model, prompt, RAG, tools)
├── Untitled Diagram.drawio            # Architecture & prompt pipeline diagrams
└── src/
    ├── main.rs                        # CLI REPL entrypoint & streaming output
    ├── config.rs                      # Strongly-typed config loader & validator
    └── interference_engines/
        ├── interfernce_interface.rs   # Inference engine trait & BoxStream alias
        └── mistralrs_engine/
            └── mistral_engine.rs      # GGUF mistral.rs implementation
```

---

## Prerequisites

- **Rust toolchain**: `rustc >= 1.88` (Rust 2024 edition; required by `mistralrs 0.8.1`)
- **C/C++ compiler & CMake**: Required for native dependencies (`aws-lc-sys`, `esaxx-rs`, etc.)
- **Disk space**: At least **10 GB** free for release compilation artifacts (`target/`)
- **Local GGUF Model**: A quantized GGUF model file (default config expects `Qwen3-4B-Q4_K_M.gguf`)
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
   - `memory.*` — Qdrant endpoint (`http://localhost:6334`), collection, embedding model, and chunking settings.
   - `tools.*` — enabled tools, command allowlist/blocklist, and scraper limits.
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
