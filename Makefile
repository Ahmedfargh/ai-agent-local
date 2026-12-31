.DEFAULT_GOAL := help

CARGO       ?= cargo
RUSTFLAGS   ?= -C target-cpu=native -C link-arg=-fuse-ld=lld
TARGET_DIR  ?= target
CPU_THREADS ?= $(shell lscpu -p=Core 2>/dev/null | awk -F, '/^[0-9]/{c[$$1]=1} END{print length(c)}')
QDRANT_NAME ?= rust-ai-qdrant
QDRANT_IMG  ?= qdrant/qdrant:latest
QDRANT_DATA ?= $(CURDIR)/qdrant_storage

.PHONY: help run run-web run-dev build build-dev check test test-release test-config fmt lint clean disk qdrant-up qdrant-down

help: ## Show available targets
	@echo "rust-ai Makefile targets:"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

run: ## Run agent in optimized release mode (native CPU AVX2/FMA, pinned physical cores)
	RAYON_NUM_THREADS="$(if $(filter-out 0,$(CPU_THREADS)),$(CPU_THREADS),4)" CARGO_TARGET_DIR="$(TARGET_DIR)" RUSTFLAGS="$(RUSTFLAGS)" $(CARGO) run --release

run-web: ## Run agent Web UI on http://127.0.0.1:3000
	RAYON_NUM_THREADS="$(if $(filter-out 0,$(CPU_THREADS)),$(CPU_THREADS),4)" CARGO_TARGET_DIR="$(TARGET_DIR)" RUSTFLAGS="$(RUSTFLAGS)" $(CARGO) run --release -- --web --port 3000

run-dev: ## Run agent in debug mode (slow CPU inference; for quick smoke tests)
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) run

build: ## Build optimized release binary (native CPU)
	CARGO_TARGET_DIR="$(TARGET_DIR)" RUSTFLAGS="$(RUSTFLAGS)" $(CARGO) build --release

build-dev: ## Build debug binary
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) build

check: ## Fast type & borrow check without linking
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) check

test: ## Run all unit & integration tests
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) test

test-release: ## Run all unit & integration tests in optimized release mode
	CARGO_TARGET_DIR="$(TARGET_DIR)" RUSTFLAGS="$(RUSTFLAGS)" $(CARGO) test --release

test-config: ## Validate agent_settings.json against src/config.rs
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) test config::tests

fmt: ## Format Rust source code
	$(CARGO) fmt

lint: ## Run Clippy linter
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) clippy --all-targets

clean: ## Remove build artifacts to free disk space
	CARGO_TARGET_DIR="$(TARGET_DIR)" $(CARGO) clean

disk: ## Show /home free space and target directory size
	@df -h /home
	@du -sh "$(TARGET_DIR)" 2>/dev/null || echo "No $(TARGET_DIR) directory"

qdrant-up: ## Start local Qdrant vector DB mounted to ./qdrant_storage
	@mkdir -p "$(QDRANT_DATA)"
	docker run -d --rm --name $(QDRANT_NAME) \
		-p 6333:6333 -p 6334:6334 \
		-v "$(QDRANT_DATA):/qdrant/storage" \
		$(QDRANT_IMG)

qdrant-down: ## Stop local Qdrant container
	docker stop $(QDRANT_NAME)
