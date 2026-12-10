# Changelog — Migration from CLI Prototype to Async Backend

This document records everything kept, refactored, added, and removed during the architectural migration documented in [AUDIT.md](AUDIT.md).

## Added
- **Vanilla ES-Module Dashboard (`frontend/`)**: Added zero-build dark-theme UI served from FastAPI at `/` (`index.html`, `css/styles.css`, `js/api.js`, `js/state.js`, `js/ui.js`, `js/main.js`) featuring provider health badges, project creation with example presets, live 7-stage pipeline stepper with Debugger retry counter, deduplicated SSE event stream with agent filter & auto-scroll toggle, sanitized Markdown/Mermaid/Highlight.js artifact preview, single-file & `.tar` bundle download, and URL-based mid-run reload restoration.
- **FastAPI + Async SQLite Backend (`app/main.py`, `app/db/`, `app/models/`)**: Replaced single-run `state.json` with persistent SQLAlchemy models (`Project`, `Run`, `Artifact`, `RunEventRecord`) and REST endpoints (`/api/projects`, `/api/runs`, `/api/health`).
- **Live SSE Streaming (`app/core/events.py`, `GET /api/runs/{id}/stream`)**: Added async pub/sub `EventBus` emitting `started`, `tool_call`, `output`, `finished`, and `error` events with DB replay for late subscribers.
- **LiteLLM Free-Tier Wrapper (`app/core/llm_client.py`)**: Implemented automatic fallback chain **Groq -> Gemini -> OpenRouter (`:free`) -> Ollama** skipping missing keys, exponential backoff retries, per-provider 429 cooldowns, request timeouts, and SHA-256 on-disk response caching (`.llm_cache/`).
- **Pydantic v2 Settings & Structured Agent Contracts (`app/config.py`, `app/models/schemas.py`)**: Added strongly-typed configuration via `.env` and strict Pydantic schema validation on every stage output.
- **Strict Shell Allowlist (`app/tools/shell_tool.py`)**: Replaced denylist-only shell filtering with an explicit binary allowlist, chaining token rejection, and `shell=False` (`asyncio.create_subprocess_exec`).
- **Standalone Prompts (`app/prompts/*.md`)**, **Demo Script (`scripts/run_demo.py`)**, **`Makefile`**, **`AUDIT.md`**, and **`docs/architecture.md`** (with Mermaid diagrams).

## Refactored / Adapted from Original Codebase
- **Workspace Path Sandboxing & File Tools**: Adapted `agent/safety.py::resolve_workspace_path` and `agent/tools/filesystem.py` into async `app/tools/file_tools.py` (`list_files`, `read_file`, `write_file`, `patch_file`, `grep_search`).
- **Scoped Pytest Discovery & Execution**: Adapted `agent/tools/execution.py` and `factory/agents/_common.py` (`--import-mode=importlib`, `--rootdir`, count parsing) into async `app/tools/test_runner.py`.
- **AST Quality Validators & Fallback JSON Parsing**: Adapted placeholder/relative-import checks (`CoderAgent`), AST real-test validation (`TesterAgent`), bounded debug repair loops (`DebuggerAgent`), lint/verdict checks (`ReviewerAgent`), `<think>` stripping, `parse_fallback_tool_call`, and `redact_secrets`.

## Removed
- Removed duplicated synchronous CLI and custom HTTP provider packages (`agent/`, `factory/`, `factory.py`, `config.yaml`, root `state.json`, stale `docs/REQUIREMENTS.md` and `docs/DESIGN.md`, and legacy CLI-coupled tests in `tests/`) after migrating all reusable safety, AST validation, and testing capabilities into `app/`.
