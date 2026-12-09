"""One-command end-to-end demo runner for Agentic Software Factory."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure repository root is importable when invoked as `python scripts/run_demo.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from httpx import ASGITransport, AsyncClient

from app.config import Settings, get_settings
from app.core.llm_client import LLMClient
from app.main import create_app
from app.tools.test_runner import run_pytest

logger = logging.getLogger("run_demo")


def _build_mock_demo_completion():
    """Deterministic offline completion for `--mock` smoke demos without network/API keys."""
    todo_models = (
        '"""Task data model and validators."""\n\n'
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Task:\n"
        '    """Represents one todo item."""\n\n'
        "    id: int\n"
        "    title: str\n"
        "    completed: bool = False\n"
    )
    todo_cli = (
        '"""Simple JSON-backed CLI Todo app."""\n\n'
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "from models import Task\n\n\n"
        "class TodoStore:\n"
        '    """Stores tasks in a local JSON file."""\n\n'
        "    def __init__(self, path: str | Path = 'todos.json') -> None:\n"
        "        self.path = Path(path)\n\n"
        "    def load(self) -> list[Task]:\n"
        "        if not self.path.exists():\n"
        "            return []\n"
        "        data = json.loads(self.path.read_text(encoding='utf-8'))\n"
        "        return [Task(**item) for item in data]\n\n"
        "    def save(self, tasks: list[Task]) -> None:\n"
        "        payload = [{'id': t.id, 'title': t.title, 'completed': t.completed} for t in tasks]\n"
        "        self.path.write_text(json.dumps(payload, indent=2), encoding='utf-8')\n\n"
        "    def add(self, title: str) -> Task:\n"
        "        clean = title.strip()\n"
        "        if not clean:\n"
        "            raise ValueError('Title must not be empty.')\n"
        "        tasks = self.load()\n"
        "        next_id = max((t.id for t in tasks), default=0) + 1\n"
        "        task = Task(id=next_id, title=clean)\n"
        "        tasks.append(task)\n"
        "        self.save(tasks)\n"
        "        return task\n\n"
        "    def complete(self, task_id: int) -> Task:\n"
        "        tasks = self.load()\n"
        "        for t in tasks:\n"
        "            if t.id == task_id:\n"
        "                t.completed = True\n"
        "                self.save(tasks)\n"
        "                return t\n"
        "        raise KeyError(f'Task {task_id} not found')\n\n"
        "    def delete(self, task_id: int) -> Task:\n"
        "        tasks = self.load()\n"
        "        for idx, t in enumerate(tasks):\n"
        "            if t.id == task_id:\n"
        "                removed = tasks.pop(idx)\n"
        "                self.save(tasks)\n"
        "                return removed\n"
        "        raise KeyError(f'Task {task_id} not found')\n\n\n"
        "def build_parser() -> argparse.ArgumentParser:\n"
        "    p = argparse.ArgumentParser(description='CLI Todo App')\n"
        "    sub = p.add_subparsers(dest='cmd')\n"
        "    add_p = sub.add_parser('add')\n"
        "    add_p.add_argument('title')\n"
        "    sub.add_parser('list')\n"
        "    comp_p = sub.add_parser('complete')\n"
        "    comp_p.add_argument('task_id', type=int)\n"
        "    del_p = sub.add_parser('delete')\n"
        "    del_p.add_argument('task_id', type=int)\n"
        "    return p\n"
    )
    todo_tests = (
        "import pytest\n"
        "from cli import TodoStore\n\n"
        "def test_add_complete_delete(tmp_path):\n"
        "    store = TodoStore(tmp_path / 'todos.json')\n"
        "    t1 = store.add('Buy milk')\n"
        "    assert t1.id == 1\n"
        "    assert not t1.completed\n"
        "    done = store.complete(1)\n"
        "    assert done.completed is True\n"
        "    removed = store.delete(1)\n"
        "    assert removed.id == 1\n"
        "    assert store.load() == []\n\n"
        "def test_invalid_inputs(tmp_path):\n"
        "    store = TodoStore(tmp_path / 'todos.json')\n"
        "    with pytest.raises(ValueError):\n"
        "        store.add('   ')\n"
        "    with pytest.raises(KeyError):\n"
        "        store.complete(999)\n"
    )

    state = {"step": 0}

    async def fake_completion(**kwargs: Any) -> dict[str, Any]:
        msgs = kwargs.get("messages", [])
        sys_msg = msgs[0]["content"] if msgs else ""
        last_role = msgs[-1]["role"] if msgs else ""
        state["step"] += 1

        def tc(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": f"call_{state['step']}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }],
                    }
                }]
            }

        def final_json(obj: dict[str, Any]) -> dict[str, Any]:
            return {"choices": [{"message": {"content": json.dumps(obj), "tool_calls": []}}]}

        if "RequirementsOutput" in sys_msg:
            return final_json({
                "summary": "Defined CLI todo app requirements.",
                "user_roles": ["CLI User"],
                "functional_requirements": ["Add tasks", "List tasks", "Complete tasks", "Delete tasks", "JSON persistence"],
                "non_functional_requirements": ["Modular Python 3.11+", "Fast local persistence"],
                "acceptance_criteria": ["add/list/complete/delete work cleanly with pytest verification"],
                "artifact_path": "docs/REQUIREMENTS.md",
            })
        if "ArchitectOutput" in sys_msg:
            return final_json({
                "summary": "Modular 2-file CLI todo architecture.",
                "architecture_overview": "Task dataclass in models.py paired with JSON TodoStore & CLI in cli.py.",
                "components": [
                    {"name": "Task", "module": "models.py", "responsibility": "Task entity"},
                    {"name": "TodoStore", "module": "cli.py", "responsibility": "Persistence & CLI"},
                ],
                "file_structure": ["__init__.py", "models.py", "cli.py", "tests/test_acceptance.py", "README.md"],
                "entry_point": "cli.py",
                "mermaid_diagram": "flowchart TD\n  cli --> TodoStore\n  TodoStore --> Task",
                "artifact_path": "docs/DESIGN.md",
            })
        if "CoderOutput" in sys_msg:
            if last_role == "user":
                return tc("write_file", {"path": "__init__.py", "content": '"""CLI Todo package."""\n'})
            tool_count = sum(1 for m in msgs if m.get("role") == "tool")
            if tool_count == 1:
                return tc("write_file", {"path": "models.py", "content": todo_models})
            if tool_count == 2:
                return tc("write_file", {"path": "cli.py", "content": todo_cli})
            return final_json({
                "summary": "Implemented todo CLI modules.",
                "files_created": ["__init__.py", "models.py", "cli.py"],
                "entry_point": "cli.py",
            })
        if "TesterOutput" in sys_msg:
            tool_count = sum(1 for m in msgs if m.get("role") == "tool")
            if tool_count == 0:
                return tc("write_file", {"path": "tests/test_acceptance.py", "content": todo_tests})
            if tool_count == 1:
                return tc("run_pytest", {})
            return final_json({
                "summary": "Acceptance tests passed.",
                "test_files": ["tests/test_acceptance.py"],
                "passed": 2,
                "failed": 0,
                "errors": 0,
                "total": 2,
                "all_passed": True,
                "output": "2 passed",
            })
        if "ReviewerOutput" in sys_msg:
            return final_json({
                "summary": "All requirements satisfied cleanly.",
                "verdict": "PASS",
                "lint_summary": "0 syntax errors",
                "requirements_met": ["Add", "List", "Complete", "Delete", "JSON persistence"],
                "gaps": [],
                "artifact_path": "docs/REVIEW.md",
            })
        if "DocsOutput" in sys_msg:
            return final_json({
                "summary": "Generated project README.",
                "artifact_path": "README.md",
                "sections_included": ["Overview", "Features", "Installation", "Usage", "Testing"],
            })
        return final_json({"summary": "done"})

    return fake_completion


async def run_demo(idea: str, name: str, use_mock: bool = False) -> int:
    """Execute the full FastAPI pipeline for `idea`, wait for completion, and verify tests."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    settings = get_settings()
    if use_mock:
        settings = Settings(
            groq_api_key="mock-key",
            gemini_api_key=None,
            openrouter_api_key=None,
            ollama_enabled=False,
            cache_enabled=False,
        )
        llm_client = LLMClient(settings=settings, completion_fn=_build_mock_demo_completion())
    else:
        llm_client = LLMClient(settings=settings)

    app = create_app(settings=settings, llm_client=llm_client)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = (await client.get("/api/health")).json()
            logger.info("Health: %s | Providers: %s", health["status"], health["providers"])

            proj_resp = await client.post("/api/projects", json={"name": name, "idea": idea})
            proj_resp.raise_for_status()
            project = proj_resp.json()
            logger.info("Created project id=%s name=%s", project["id"], project["name"])

            run_resp = await client.post(f"/api/projects/{project['id']}/runs")
            run_resp.raise_for_status()
            run_data = run_resp.json()
            run_id = run_data["id"]
            logger.info("Started pipeline run id=%s workspace=%s", run_id, run_data["workspace_path"])

            # Poll run status until completed/failed (while printing current stage)
            last_stage = None
            while run_data["status"] in ("pending", "running"):
                await asyncio.sleep(0.25)
                run_data = (await client.get(f"/api/runs/{run_id}")).json()
                if run_data["current_stage"] != last_stage:
                    last_stage = run_data["current_stage"]
                    logger.info("Stage transition -> %s (status=%s)", last_stage, run_data["status"])

            artifacts = (await client.get(f"/api/runs/{run_id}/artifacts")).json()
            logger.info("Final run status: %s | Artifacts generated: %d", run_data["status"], len(artifacts["artifacts"]))
            for art in artifacts["artifacts"]:
                logger.info("  - %s (%d bytes, stage=%s)", art["path"], art["size_bytes"], art["stage"])

            if run_data["status"] != "completed":
                logger.error("Demo run failed: %s", run_data.get("error_message"))
                return 1

            ws_path = Path(run_data["workspace_path"])
            test_result = await run_pytest(ws_path)
            logger.info(
                "Workspace pytest verification: exit=%d passed=%d/%d\n%s",
                test_result.exit_code,
                test_result.passed,
                test_result.total,
                test_result.output,
            )
            return 0 if test_result.all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agentic Software Factory end-to-end demo")
    parser.add_argument("--idea", default="a CLI todo app in Python", help="Software project idea")
    parser.add_argument("--name", default="todo-cli-demo", help="Project name")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline mock LLM")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_demo(idea=args.idea, name=args.name, use_mock=args.mock)))


if __name__ == "__main__":
    main()
