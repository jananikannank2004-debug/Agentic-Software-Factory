# Agentic Software Factory — Codebase Audit (`AUDIT.md`)

**Date:** 2026-12-09  
**Python Environment:** Python 3.12.10 (`fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `sqlalchemy`, `aiosqlite`, `httpx`, `pytest`, `pyyaml`, `python-dotenv`, `rich` pre-installed; `litellm` not yet installed).

---

## 1. Executive Summary of Existing Repository

The repository currently implements a **synchronous CLI-driven multi-agent pipeline** (`factory.py` -> `factory/`) built on top of a single-agent coding core (`agent/`). While it has strong sandboxing, filesystem/execution tools, AST validators, and prompt specialization, it lacks the required **async FastAPI backend, SQLite persistence, LiteLLM free-tier fallback chain, response caching, rate-limit backoff, SSE live streaming, structured Pydantic agent outputs, and command allowlist**.

---

## 2. Baseline Execution & Test Results

| Check | Command | Result | Notes |
|---|---|---|---|
| CLI status | `python factory.py status` | Exit `0` | Shows `state.json` stuck at `requirements: done`, `design: done`, `develop: running` (`retries: 1`). |
| Full test suite | `python -m pytest tests/ -v --tb=short` | **139 passed, 2 failed** (141 collected, 30.39s) | Failing tests: `TestTesterAgentPaths::test_user_msg_no_output_prefix` and `TestPromptsRoutingAndPermissions::test_agents_route_to_their_configured_provider_and_model` because `TesterAgent.run()` raises `ContractViolation` when a no-op mock loop creates no test file. |
| Generated demo (`todo_live_demo`) | `Push-Location output\todo_live_demo; python -m pytest tests -v` | **Collection error (1 error)** | `output/todo_live_demo/cli.py` uses invalid top-level relative import `from .utils import some_utility_function` -> `ImportError: attempted relative import with no known parent package`. |
| `.env` presence | Inspected keys (values withheld) | Present | Contains `OPENAI_API_KEY` and `GEMINI_API_KEY` only (no Groq or OpenRouter keys configured yet). |

---

## 3. File-by-File Inventory & Assessment

### 3.1 What Exists & Works Well
- **`agent/safety.py`**: Strong workspace sandboxing (`resolve_workspace_path` blocking null bytes and `../` traversal via `Path.resolve().is_relative_to`), head+tail `truncate_output`, and regex command classification.
- **`agent/tools/filesystem.py`**: Solid workspace-scoped `list_dir`, `read_file` (line-numbered), `write_file`, `edit_file` (with duplicate-line disambiguation), and `grep_search`.
- **`agent/tools/execution.py`**: Scoped pytest discovery (`discover_target_test_files`), `--import-mode=importlib` argument construction (`build_pytest_args`), and subprocess timeout enforcement.
- **`agent/llm.py` (`parse_fallback_tool_call`, `split_thought_and_text`)**: Resilient `<think>` block stripping and fenced/balanced-JSON tool-call extraction.
- **`agent/memory.py`**: Token estimation (`estimate_tokens`) and bounded conversation history compaction.
- **`factory/design_spec.py`**: Extracts structured file lists, layout mode (`root` vs `package`), and interface expectations from `DESIGN.md`.
- **`factory/agents/developer.py` & `tester.py` & `reviewer.py` validators**: AST-based checks rejecting empty stubs/`pass`/`TODO` placeholders, broken imports, trivial assertions (`assert True`), plus `_run_linter` (`ruff`/`flake8`/`pyflakes`/AST) and `PASS`/`FAIL` verdict parsing.
- **`factory/prompts/system_prompts.py`**: Clear, domain-specific system prompts for all 7 SDLC roles.
- **`factory/providers/base.py` (`redact_secrets`)**: Reliable masking of API keys and bearer tokens in logs and error strings.

### 3.2 What Is Broken
1. **2 Failing Tests in `tests/`**: `TesterAgent.run()` raises `ContractViolation` directly on empty test directories, breaking two existing mock-LLM tests (`test_user_msg_no_output_prefix` and `test_agents_route_to_their_configured_provider_and_model`).
2. **Broken Generated Output (`output/todo_live_demo/`)**: Stalled at `develop: running` in `state.json`; `cli.py` contains `from .utils import some_utility_function` causing immediate `ImportError`.
3. **Outdated Root `README.md`**: Still describes the original 23-test dummy prototype (`examples/`, Ollama-only `qwen3:8b`).
4. **Root `docs/REQUIREMENTS.md` & `docs/DESIGN.md`**: Hold sample Todo app outputs rather than AgentFactory's own architecture documentation.

### 3.3 What Is Duplicated
1. **Two Separate Agent Frameworks (`agent/` vs `factory/`)**: Overlapping config (`agent/config.py` & `factory/config.py`), logging (`agent/logger.py` & `factory/logger.py`), and prompt builders (`agent/prompts.py` & `factory/prompts/system_prompts.py`).
2. **Four Hand-Rolled HTTP LLM Clients**: `agent/llm.py::OllamaClient`, `factory/providers/ollama_provider.py`, `factory/providers/openai_provider.py`, and `factory/providers/gemini_provider.py` duplicate HTTP request/error handling, tool schema conversion, and JSON parsing instead of using a single `LiteLLM` client wrapper.
3. **Multiple Pytest Wrappers**: Pytest invocation and count parsing exist separately in `agent/tools/execution.py` and `factory/agents/_common.py` (with `_run_pytest` shims in `tester.py` and `debugger.py`).
4. **Redundant Output & Log Artifacts**: Multiple stale run directories under `logs/` and `output/` (including nested duplicate folders like `output/todo/output/todo/`).

### 3.4 What Is Missing (Relative to Target Backend Spec)
1. **Async FastAPI Web API (`app/main.py`, `app/api/*`)**: No HTTP endpoints (`/api/projects`, `/api/projects/{id}/runs`, `/api/runs/{id}`, `/api/runs/{id}/stream`, `/api/runs/{id}/artifacts`, `/api/health`).
2. **Async Runtime**: LLM calls (`requests.post`), agent loops, and subprocess execution are synchronous and blocking.
3. **Database Persistence (`app/db/`, `app/models/`)**: No SQLAlchemy + SQLite (`aiosqlite`) models for projects, runs, stage outputs, events, or artifacts; currently relies on a single global `state.json`.
4. **Live SSE Streaming (`app/core/events.py`, `routes_runs.py`)**: Events only write to JSONL files / terminal console; no pub/sub event bus feeding Server-Sent Events.
5. **LiteLLM Free-Tier Fallback Chain & Cache (`app/core/llm_client.py`)**: No `litellm` integration, no automatic **Groq -> Gemini -> OpenRouter (`:free`) -> Ollama** fallback chain skipping missing API keys, no exponential backoff for rate limits, and no SHA-256 on-disk response cache.
6. **Pydantic v2 Schemas & Settings (`app/config.py`, `app/models/`, agent outputs)**: No `pydantic-settings` configuration and no structured JSON output validation per agent via Pydantic v2.
7. **Command Allowlist in Shell Tool (`app/tools/shell_tool.py`)**: `agent/safety.py` uses a regex denylist rather than an explicit command allowlist.
8. **Prompt Files (`app/prompts/*.md`)**, **`scripts/run_demo.py`**, **`Makefile`**, **`docs/architecture.md`**, and **`CHANGELOG.md`**.

---

## 4. Migration Plan

| Existing File / Directory | Action | Target / Rationale |
|---|---|---|
| `agent/safety.py`, `agent/tools/filesystem.py`, `agent/tools/execution.py` | **Adapt & Move** | Refactor path-sandboxing, file ops (read/write/list/patch), allowlisted async shell execution, and structured pytest runner into `app/tools/file_tools.py`, `app/tools/shell_tool.py`, `app/tools/test_runner.py`. |
| `agent/llm.py`, `agent/memory.py`, `agent/loop.py` | **Adapt & Rewrite** | Extract fallback JSON tool parsing and `<think>` stripping into `app/core/llm_client.py` (backed by `litellm`, fallback chain, retries, backoff, disk cache) and async ReAct loop into `app/core/agent_base.py` + `app/core/memory.py`. |
| `factory/orchestrator.py`, `factory/state.py`, `factory/contracts.py`, `factory/design_spec.py` | **Adapt & Rewrite** | Refactor into async SDLC state machine `app/core/orchestrator.py`, SSE event bus `app/core/events.py`, DB-backed memory `app/core/memory.py`, and Pydantic v2 structured output contracts. Preserve AST validators and placeholder/trivial-test checks. |
| `factory/agents/*.py` | **Adapt & Move** | Refactor into async `app/agents/{requirements,architect,coder,tester,debugger,reviewer,docs}_agent.py` extending `BaseAgent` with Pydantic output schemas. |
| `factory/prompts/system_prompts.py` | **Split & Move** | Extract and refine each stage prompt into standalone files under `app/prompts/*.md`. |
| `factory/providers/*`, `factory/cli.py`, `factory/preflight.py`, `factory/logger.py`, `factory/config.py`, `factory/tools.py`, `factory.py`, `agent/*` | **Remove after migration** | Superseded by `app/core/llm_client.py` (LiteLLM), `app/config.py`, `app/main.py`, and Python standard logging. |
| `.env.example`, `.gitignore`, `requirements.txt`, `README.md` | **Update** | Add `litellm`, FastAPI/SQLAlchemy stack, Groq/Gemini/OpenRouter/Ollama env vars, `workspaces/` gitignore, and concise setup/API docs. |
| `docs/REQUIREMENTS.md`, `docs/DESIGN.md`, `state.json` | **Clean / Replace** | Replace stray demo outputs in `docs/` with `docs/architecture.md` (with Mermaid diagrams) and remove root `state.json`. (Existing `.env` secrets preserved untouched.) |
| `tests/*` | **Rewrite & Expand** | Replace CLI-coupled tests with fast offline unit tests (mocked LLM) for all tools, cache/fallback/retries, agents, DB/API endpoints, and SSE streaming, plus an end-to-end test generating a runnable project. |
| New deliverables | **Create** | `app/main.py`, `app/db/*`, `app/models/*`, `app/api/*`, `scripts/run_demo.py`, `Makefile`, `CHANGELOG.md`, `workspaces/.gitkeep`. |
