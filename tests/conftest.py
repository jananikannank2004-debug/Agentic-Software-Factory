"""Shared pytest fixtures for isolated DB, workspaces, and mock LLM helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.core.llm_client import LLMClient
from app.main import create_app


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings pointing DB, workspaces, and cache into tmp_path."""
    return Settings(
        groq_api_key="test-groq-key",
        gemini_api_key="test-gemini-key",
        openrouter_api_key="test-openrouter-key",
        ollama_enabled=True,
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
        workspaces_dir=tmp_path / "workspaces",
        cache_dir=tmp_path / "cache",
        cache_enabled=False,
        retry_base_delay_s=0.0,
        provider_cooldown_s=5.0,
        max_retries_per_provider=1,
        request_timeout=10,
        ollama_timeout=10,
        debug_max_loops=3,
        agent_max_iterations=12,
    )


def make_tool_response(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    """Build a LiteLLM-style completion payload containing a single tool call."""
    return {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ]
    }


def make_json_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Build a LiteLLM-style final text JSON completion payload."""
    return {"choices": [{"message": {"content": json.dumps(payload), "tool_calls": []}}]}


@pytest.fixture
def mock_factory_app(isolated_settings: Settings):
    """Build FastAPI app wired to a deterministic offline 7-stage Todo CLI generator."""
    todo_models = (
        '"""Todo task model."""\n\n'
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Task:\n"
        '    """Single todo task."""\n\n'
        "    id: int\n"
        "    title: str\n"
        "    done: bool = False\n"
    )
    todo_cli = (
        '"""Todo CLI service with JSON persistence."""\n\n'
        "import json\n"
        "from pathlib import Path\n"
        "from models import Task\n\n\n"
        "class TodoApp:\n"
        '    """Manages persisted tasks."""\n\n'
        "    def __init__(self, db_path: str | Path = 'todos.json') -> None:\n"
        "        self.db_path = Path(db_path)\n\n"
        "    def list_tasks(self) -> list[Task]:\n"
        "        if not self.db_path.exists():\n"
        "            return []\n"
        "        raw = json.loads(self.db_path.read_text(encoding='utf-8'))\n"
        "        return [Task(**row) for row in raw]\n\n"
        "    def add_task(self, title: str) -> Task:\n"
        "        clean = title.strip()\n"
        "        if not clean:\n"
        "            raise ValueError('Title required')\n"
        "        tasks = self.list_tasks()\n"
        "        item = Task(id=len(tasks) + 1, title=clean)\n"
        "        tasks.append(item)\n"
        "        self.db_path.write_text(\n"
        "            json.dumps([{'id': t.id, 'title': t.title, 'done': t.done} for t in tasks]),\n"
        "            encoding='utf-8',\n"
        "        )\n"
        "        return item\n"
    )
    todo_test = (
        "import pytest\n"
        "from cli import TodoApp\n\n"
        "def test_add_and_list(tmp_path):\n"
        "    app = TodoApp(tmp_path / 'todos.json')\n"
        "    created = app.add_task('Write tests')\n"
        "    assert created.id == 1\n"
        "    assert [t.title for t in app.list_tasks()] == ['Write tests']\n\n"
        "def test_empty_title_rejected(tmp_path):\n"
        "    app = TodoApp(tmp_path / 'todos.json')\n"
        "    with pytest.raises(ValueError):\n"
        "        app.add_task('   ')\n"
    )

    async def completion_fn(**kwargs: Any) -> dict[str, Any]:
        msgs = kwargs.get("messages", [])
        sys_msg = msgs[0]["content"] if msgs else ""
        tool_count = sum(1 for m in msgs if m.get("role") == "tool")

        if "RequirementsOutput" in sys_msg:
            return make_json_response({
                "summary": "Todo CLI requirements specified.",
                "user_roles": ["End User"],
                "functional_requirements": ["Add todo", "List todos", "Persist to JSON"],
                "non_functional_requirements": ["Modular Python", "Input validation"],
                "acceptance_criteria": ["Adding and listing persist to JSON"],
                "artifact_path": "docs/REQUIREMENTS.md",
            })
        if "ArchitectOutput" in sys_msg:
            return make_json_response({
                "summary": "2-module Todo architecture.",
                "architecture_overview": "Task model + TodoApp persistence service.",
                "components": [{"name": "TodoApp", "module": "cli.py", "responsibility": "CLI store"}],
                "file_structure": ["__init__.py", "models.py", "cli.py", "tests/test_acceptance.py"],
                "entry_point": "cli.py",
                "mermaid_diagram": "flowchart TD\n  cli --> models",
                "artifact_path": "docs/DESIGN.md",
            })
        if "CoderOutput" in sys_msg:
            if tool_count == 0:
                return make_tool_response("write_file", {"path": "__init__.py", "content": '"""Todo app."""\n'}, "c1")
            if tool_count == 1:
                return make_tool_response("write_file", {"path": "models.py", "content": todo_models}, "c2")
            if tool_count == 2:
                return make_tool_response("write_file", {"path": "cli.py", "content": todo_cli}, "c3")
            return make_json_response({
                "summary": "Implemented models.py and cli.py.",
                "files_created": ["__init__.py", "models.py", "cli.py"],
                "entry_point": "cli.py",
            })
        if "TesterOutput" in sys_msg:
            if tool_count == 0:
                return make_tool_response("write_file", {"path": "tests/test_acceptance.py", "content": todo_test}, "t1")
            if tool_count == 1:
                return make_tool_response("run_pytest", {}, "t2")
            return make_json_response({
                "summary": "All 2 tests passed.",
                "test_files": ["tests/test_acceptance.py"],
                "passed": 2,
                "failed": 0,
                "errors": 0,
                "total": 2,
                "all_passed": True,
                "output": "2 passed",
            })
        if "ReviewerOutput" in sys_msg:
            return make_json_response({
                "summary": "Code passes all checks.",
                "verdict": "PASS",
                "lint_summary": "clean",
                "requirements_met": ["Add todo", "List todos", "Persistence"],
                "gaps": [],
                "artifact_path": "docs/REVIEW.md",
            })
        if "DocsOutput" in sys_msg:
            return make_json_response({
                "summary": "README written.",
                "artifact_path": "README.md",
                "sections_included": ["Overview", "Features", "Installation", "Usage", "Testing"],
            })
        return make_json_response({"summary": "done"})

    llm = LLMClient(settings=isolated_settings, completion_fn=completion_fn)
    return create_app(settings=isolated_settings, llm_client=llm)
