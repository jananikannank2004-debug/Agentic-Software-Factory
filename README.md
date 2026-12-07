# AgentFactory

A multi-agent software factory built on top of the existing single-agent `agent/` core (loop, llm, tools, safety). No LangChain or CrewAI — pure Python with local Ollama.

## Structure

```
agent/          # Existing single-agent core (untouched)
factory/
  __init__.py
  state.py        # JSON blackboard (PipelineState)
  orchestrator.py # Pipeline runner
  contracts.py    # BaseAgent ABC
  agents/         # Dummy agent stubs (one per stage)
  prompts/        # Stage prompt templates (future)
  cli.py          # Rich CLI
factory.py        # Root entry-point shim
tests/
  test_factory.py
examples/
docs/
config.yaml
```

## Pipeline Stages

`requirements → design → develop → test → debug → review → document`

## Usage

```bash
# Run full pipeline
python factory.py run --task "Build a REST API"

# Resume from a specific stage
python factory.py run --task "Build a REST API" --from-stage develop

# Check current status
python factory.py status

# Reset state
python factory.py reset
```

## Configuration

Each agent can be configured per-stage in `config.yaml`. The LLM defaults to `qwen3:8b` via local Ollama.

## Tests

```bash
pytest tests/ -v
```

All 23 tests run without a live LLM (dummy agents + mock run functions).
