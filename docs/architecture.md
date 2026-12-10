# Architecture Overview

Agentic Software Factory is an asynchronous, database-backed multi-agent backend built with **FastAPI**, **SQLAlchemy (async + SQLite)**, **Pydantic v2**, and **LiteLLM**.

## 1. System Architecture

```mermaid
flowchart TB
    Client["HTTP / SSE Client"]
    API["FastAPI App (app/main.py)\n/api/projects | /api/runs | /api/health"]
    DB[("SQLite via Async SQLAlchemy\nprojects, runs, artifacts, events")]
    Bus["EventBus (app/core/events.py)\nSSE Pub/Sub + DB Replay"]
    Orch["PipelineOrchestrator\n(app/core/orchestrator.py)"]
    LLM["LiteLLM Wrapper (app/core/llm_client.py)\nCache -> Backoff -> Fallback Chain"]
    Cache[("On-Disk Cache\n.llm_cache/<sha256>.json")]
    WS["Isolated Run Workspace\nworkspaces/<slug>_<run_id>/"]

    Client -->|"REST POST/GET"| API
    Client <-->|"SSE Stream"| Bus
    API --> DB
    API -->|"create_task"| Orch
    API --> Bus
    Orch --> Bus
    Orch --> DB
    Orch --> LLM
    Orch -->|"Sandboxed Tools"| WS
    LLM <--> Cache
    LLM -->|"1. Groq (free)"| Groq["Groq API"]
    LLM -->|"2. Gemini (free)"| Gem["Google Gemini API"]
    LLM -->|"3. OpenRouter (:free)"| OR["OpenRouter API"]
    LLM -->|"4. Local"| Ol["Ollama Local Server"]
```

---

## 2. Pipeline Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI Routes
    participant DB as SQLite DB
    participant Orch as PipelineOrchestrator
    participant LLM as LiteLLM Fallback Chain
    participant SSE as EventBus (/stream)
    participant WS as Run Workspace

    User->>API: POST /api/projects {name, idea}
    API->>DB: Insert Project
    API-->>User: 201 ProjectRead
    User->>API: POST /api/projects/{id}/runs
    API->>DB: Insert Run (status=pending)
    API->>Orch: asyncio.create_task(execute_run)
    API-->>User: 202 RunRead
    User->>SSE: GET /api/runs/{id}/stream

    Orch->>SSE: emit(run_started)
    loop Stages: Requirements -> Architect -> Coder -> Tester -> [Debugger x5] -> Reviewer -> Docs
        Orch->>LLM: chat(messages, tools)
        alt Cache Hit
            LLM-->>Orch: Cached LLMResponse
        else Primary Rate-Limited / Failed
            LLM->>LLM: Exponential backoff -> Next provider in chain
            LLM-->>Orch: Fallback LLMResponse
        end
        Orch->>WS: Execute sandboxed file / pytest / shell tool
        Orch->>DB: Save Artifact & Run progress
        Orch->>SSE: emit(started | tool_call | output | finished)
        SSE-->>User: data: {"stage": ..., "event_type": ...}
    end
    Orch->>DB: Update Run (status=completed)
    Orch->>SSE: emit(run_finished)
```

---

## 3. Bounded ReAct Agent Loop

```mermaid
flowchart TD
    Start["BaseAgent.run(memory)"] --> EmitStart["Emit 'started' SSE event"]
    EmitStart --> Prompt["Build system prompt (app/prompts/*.md)\n+ Pydantic output schema + history"]
    Prompt --> Step{"step <= max_iterations?"}
    Step -- "No" --> Fail["Emit 'error' & raise StageExecutionError"]
    Step -- "Yes" --> CallLLM["await LLMClient.chat(messages, tools)"]
    CallLLM --> HasTools{"Has native or fallback\nJSON tool calls?"}
    HasTools -- "Yes" --> ExecTools["Execute sandboxed tools\nEmit 'tool_call' events"]
    ExecTools --> AppendTool["Append tool observations to history"]
    AppendTool --> Step
    HasTools -- "No" --> ParseJSON["Extract JSON & validate with\nPydantic v2 output_schema"]
    ParseJSON -- "Invalid JSON / Schema" --> Repair["Feed ValidationError back to LLM"]
    Repair --> Step
    ParseJSON -- "Valid" --> Post["await post_process(output, memory)\n(AST checks / authoritative pytest / DB artifact sync)"]
    Post --> EmitDone["Emit 'output' & 'finished' events"]
    EmitDone --> Return["Return validated Pydantic output"]
```

---

## 4. Security Boundaries

1. **Workspace Containment (`app/tools/file_tools.py`)**: Every relative and absolute file path is resolved against `workspaces/<slug>_<run_id>` with `Path.resolve().is_relative_to(...)`; traversal (`../`), null bytes, and outside targets raise `PathSandboxError`.
2. **Allowlisted Shell (`app/tools/shell_tool.py`)**: Only approved dev executables (`python`, `pytest`, `ruff`, `flake8`, `ls`, `dir`, `pwd`, `cat`, `head`, `tail`, `echo`, `find` without `-delete`/`-exec`) may execute, with `shell=False`, chaining token rejection (`;`, `&&`, `|`, `>`), and hard timeouts.
3. **Test Isolation (`app/tools/test_runner.py`)**: Pytest executes using `--import-mode=importlib` and `--rootdir <workspace>` so generated tests only import workspace modules and never leak into the backend's own `tests/`.

---

## 5. Frontend Architecture (Zero-Build ES Modules)

Served directly from FastAPI (`app/main.py` mounts `frontend/` at `/` after API routers so `/api/*`, `/docs`, and `/openapi.json` retain priority).

```mermaid
flowchart LR
    Browser["Browser (frontend/index.html)"]
    Main["js/main.js\nController + URL Sync (?project=&run=)"]
    State["js/state.js\nIn-Memory Store + Dedupe + Stepper State"]
    API["js/api.js\nfetch('/api/...') + EventSource"]
    UI["js/ui.js\nDOM Render + DOMPurify + Marked + HLJS + Mermaid"]
    FastAPI["FastAPI StaticFiles ('/') + Routers ('/api', '/docs')"]

    Browser --> Main
    Main --> API
    API <-->|"REST & SSE"| FastAPI
    API -->|"Events"| Main
    Main -->|"Updates"| State
    State -->|"Notifies"| UI
    UI -->|"Sanitized DOM"| Browser
```

