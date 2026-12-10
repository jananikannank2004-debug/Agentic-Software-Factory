# Agentic Software Factory

An asynchronous **FastAPI + SQLAlchemy + LiteLLM** multi-agent software factory that takes a plain-English software idea and runs an automated **7-stage SDLC pipeline** inside an isolated workspace directory.

```text
requirements -> architect -> coder -> tester -> debugger (max 5 loops) -> reviewer -> docs
```

---

## Quick Start (Under 5 Commands)

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Configure free-tier keys (optional if using local Ollama)
cp .env.example .env

# 3. Run unit + end-to-end tests offline (mocked LLM)
python -m pytest tests/ -v --timeout=30 --tb=short

# 4. Run the one-command demo (add --mock for offline smoke run)
python scripts/run_demo.py --idea "a CLI todo app in Python" --mock

# 5. Start the live server (Dashboard at http://127.0.0.1:8000/, Swagger at /docs)
python -m uvicorn app.main:app --port 8000
```

---

## Live Web Dashboard

The frontend lives in `frontend/` (pure HTML + CSS + ES modules with no Node/build step) and is mounted at `/` directly from FastAPI:

- Open **http://127.0.0.1:8000/** for the interactive dark-theme SDLC dashboard (project creation with 3 example templates, live 7-stage stepper with Debugger retry badge, filterable SSE event log, and Markdown/Mermaid/syntax-highlighted artifact preview + `.tar` bundle download).
- Open **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

### Screenshots

> _Placeholder — add screenshots of the Live SDLC Pipeline Stepper, SSE Event Log, and Artifact Preview panel here (`docs/screenshots/dashboard.png`)._

---

## Architecture Overview

- **FastAPI Backend (`app/main.py`, `app/api/`)**: Async REST + Server-Sent Events (SSE) API backed by async SQLite (`aiosqlite`).
- **Free-Tier LiteLLM Fallback (`app/core/llm_client.py`)**: Routes completions cleanly through **Groq -> Google Gemini (free tier) -> OpenRouter (`:free` models) -> Ollama (local)**, automatically skipping providers without API keys, handling rate-limit cooldowns with exponential backoff, enforcing request timeouts, and caching `(model, messages, tools)` hashes in `.llm_cache/`.
- **Bounded ReAct Agents (`app/core/agent_base.py`, `app/agents/`)**: Each specialist loads its prompt from `app/prompts/*.md`, operates only within allowed workspace-sandboxed tools (`app/tools/`), validates outputs using **Pydantic v2**, and streams real-time SSE events (`started`, `tool_call`, `output`, `finished`, `error`).
- **Workspace Sandboxing (`app/tools/`)**: File operations block `../` traversal and outside paths; shell execution enforces an explicit binary allowlist with `shell=False` and hard timeouts; pytest runs strictly inside `workspaces/<project>_<run_id>/`.

See [docs/architecture.md](docs/architecture.md) for system, sequence, and agent loop Mermaid diagrams.

---

## API Reference

| Method & Path | Description |
|---|---|
| `GET /api/health` | Check SQLite database health and free-tier LLM provider availability |
| `POST /api/projects` | Create project (`{"name": "...", "idea": "..."}`) |
| `GET /api/projects` | List all projects |
| `GET /api/projects/{id}` | Get project details and runs |
| `POST /api/projects/{id}/runs` | Start an isolated background SDLC pipeline run (`202 Accepted`) |
| `GET /api/runs/{id}` | Get run status, current stage, error details, and stage summaries |
| `GET /api/runs/{id}/stream` | Live Server-Sent Events (`text/event-stream`) stream with DB history replay |
| `GET /api/runs/{id}/artifacts` | List all generated artifacts (`docs/`, source files, tests, `README.md`) |
| `GET /api/runs/{id}/artifacts/{path}` | Download a specific workspace artifact securely |
