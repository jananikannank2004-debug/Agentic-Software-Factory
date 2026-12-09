"""Unit tests for agents, debugger repair loop, validators, and orchestrator error handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.agents.coder_agent import validate_generated_python_code
from app.agents.debugger_agent import DebuggerAgent
from app.agents.tester_agent import validate_test_files
from app.config import Settings
from app.core.agent_base import StageExecutionError
from app.core.events import EventBus
from app.core.llm_client import LLMClient
from app.core.memory import RunMemory
from app.core.orchestrator import PipelineOrchestrator
from app.db.init import init_db
from app.db.session import build_engine, build_session_factory
from app.models.db_models import Project, Run
from tests.conftest import make_json_response, make_tool_response


class TestValidatorsAndDebuggerLoop:
    def test_coder_validator_rejects_placeholders_and_relative_imports(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        (ws / "bad_stub.py").write_text("def todo():\n    pass\n", encoding="utf-8")

        with pytest.raises(StageExecutionError, match="Placeholder stub"):
            validate_generated_python_code(ws)

        (ws / "bad_stub.py").write_text("from .other import foo\n\ndef ok():\n    return 1\n", encoding="utf-8")
        with pytest.raises(StageExecutionError, match="relative import"):
            validate_generated_python_code(ws)

    def test_tester_validator_rejects_trivial_tests_and_accepts_class_tests(self, tmp_path: Path) -> None:
        trivial = tmp_path / "test_bad.py"
        trivial.write_text("import app\n\ndef test_t():\n    assert True\n", encoding="utf-8")
        with pytest.raises(StageExecutionError, match="trivial"):
            validate_test_files([trivial])

        class_test = tmp_path / "test_good.py"
        class_test.write_text(
            "import pytest\nfrom app import add\n\nclass TestSuite:\n    @pytest.mark.parametrize('a', [1])\n    def test_add(self, a):\n        assert add(a, 1) == 2\n",
            encoding="utf-8",
        )
        validate_test_files([class_test])

    async def test_debugger_repairs_failing_code_across_loop(self, tmp_path: Path, isolated_settings: Settings) -> None:
        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        # Buggy implementation (`a - b` instead of `a + b`)
        (ws / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
        (ws / "tests" / "test_calc.py").write_text(
            "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )

        async def fix_completion(**kwargs: Any) -> dict[str, Any]:
            msgs = kwargs["messages"]
            if sum(1 for m in msgs if m.get("role") == "tool") == 0:
                return make_tool_response(
                    "patch_file",
                    {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
                )
            return make_json_response({
                "summary": "Fixed operator in calc.add.",
                "loops_used": 1,
                "files_modified": ["calc.py"],
                "passed": 1,
                "failed": 0,
                "errors": 0,
                "total": 1,
                "all_passed": True,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=fix_completion)
        agent = DebuggerAgent(llm=llm, events=EventBus(), max_debug_loops=3)
        mem = RunMemory("p1", "r1", "calc", "add", workspace=ws)

        result = await agent.run(mem)
        assert result.all_passed is True
        assert result.passed == 1
        assert result.loops_used == 1
        assert "return a + b" in (ws / "calc.py").read_text(encoding="utf-8")

    async def test_debugger_raises_honestly_after_exhausting_max_loops(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
        (ws / "tests" / "test_calc.py").write_text(
            "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )

        async def noop_completion(**kwargs: Any) -> dict[str, Any]:
            return make_json_response({
                "summary": "Tried fixing.",
                "loops_used": 1,
                "files_modified": [],
                "passed": 1,  # Deliberately dishonest LLM claim; real pytest must override!
                "all_passed": True,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=noop_completion)
        agent = DebuggerAgent(llm=llm, events=EventBus(), max_debug_loops=2)
        mem = RunMemory("p1", "r1", "calc", "add", workspace=ws)

        with pytest.raises(StageExecutionError, match="exhausted 2 loops"):
            await agent.run(mem)


class TestOrchestratorFailureHandling:
    async def test_stage_failure_marks_run_failed_gracefully(self, tmp_path: Path, isolated_settings: Settings) -> None:
        engine = build_engine(isolated_settings.database_url)
        await init_db(engine)
        session_factory = build_session_factory(engine)
        events = EventBus(session_factory=session_factory)

        async def failing_completion(**kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("simulated provider outage")

        llm = LLMClient(settings=isolated_settings, completion_fn=failing_completion)
        orch = PipelineOrchestrator(
            settings=isolated_settings,
            session_factory=session_factory,
            events=events,
            llm_client=llm,
        )

        ws = tmp_path / "workspaces" / "fail_run"
        ws.mkdir(parents=True)
        async with session_factory() as session:
            proj = Project(id="proj1", name="fail", idea="broken test")
            run = Run(id="run1", project_id="proj1", status="pending", workspace_path=str(ws))
            session.add_all([proj, run])
            await session.commit()

        # Must never crash caller; updates DB run row cleanly to status="failed"
        await orch.execute_run("run1")

        async with session_factory() as session:
            saved = await session.get(Run, "run1")
            assert saved is not None
            assert saved.status == "failed"
            assert saved.error_message and "All configured LLM providers failed" in saved.error_message

        await engine.dispose()

    async def test_tester_agent_uses_real_pytest_counts(self, tmp_path: Path, isolated_settings: Settings) -> None:
        from app.agents.tester_agent import TesterAgent

        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "app.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")

        async def test_completion(**kwargs: Any) -> dict[str, Any]:
            msgs = kwargs["messages"]
            if sum(1 for m in msgs if m.get("role") == "tool") == 0:
                return make_tool_response(
                    "write_file",
                    {
                        "path": "tests/test_mul.py",
                        "content": "from app import mul\n\ndef test_ok():\n    assert mul(2, 4) == 8\n\ndef test_fail():\n    assert mul(2, 4) == 9\n",
                    },
                )
            return make_json_response({
                "summary": "Claimed passed",
                "test_files": ["tests/test_mul.py"],
                "passed": 2,
                "failed": 0,
                "total": 2,
                "all_passed": True,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=test_completion)
        agent = TesterAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "app", "mul", workspace=ws)

        out = await agent.run(mem)
        assert out.passed == 1
        assert out.failed == 1
        assert out.total == 2
        assert out.all_passed is False
