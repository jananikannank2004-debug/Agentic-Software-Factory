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

    async def test_debugger_exhausting_loops_returns_done_with_warnings(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
        (ws / "tests" / "test_calc.py").write_text(
            "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        seen_prompts: list[str] = []

        async def noop_completion(**kwargs: Any) -> dict[str, Any]:
            seen_prompts.append(kwargs["messages"][0]["content"] + "\n" + kwargs["messages"][-1]["content"])
            return make_json_response({
                "summary": "Tried fixing.",
                "loops_used": 1,
                "files_modified": [],
                "passed": 1,  # Deliberately dishonest LLM claim; real pytest must override!
                "all_passed": True,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=noop_completion)
        agent = DebuggerAgent(llm=llm, events=EventBus(), max_debug_loops=2)
        mem = RunMemory("p1", "r1", "calc", "add two numbers", workspace=ws)

        result = await agent.run(mem)
        assert result.status == "done_with_warnings"
        assert result.all_passed is False
        assert result.passed == 0
        assert result.total == 1
        assert result.loops_used == 2
        assert "0/1 passed" in (ws / "docs" / "TEST_REPORT.md").read_text(encoding="utf-8")
        assert any("Compare the expected value against the idea" in p for p in seen_prompts)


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

    async def test_infinite_write_file_loop_finishes_within_max_iterations(
        self, tmp_path: Path, isolated_settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.agents.requirements_agent import RequirementsAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        call_count = 0
        seen_tools_per_call: list[bool] = []

        async def forever_write_completion(**kwargs: Any) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            seen_tools_per_call.append(bool(kwargs.get("tools")))
            return make_tool_response(
                "write_file",
                {
                    "path": "docs/REQUIREMENTS.md",
                    "content": (
                        "# Requirements\n\n"
                        "## Functional Requirements\n- Add items\n- List items\n\n"
                        "## Non-Functional Requirements\n- Fast local CLI\n\n"
                        "## Acceptance Criteria\n- Tests pass\n"
                    ),
                },
                call_id=f"c_{call_count}",
            )

        llm = LLMClient(settings=isolated_settings, completion_fn=forever_write_completion)
        agent = RequirementsAgent(llm=llm, events=EventBus())
        assert agent.max_iterations == 6
        assert Settings().agent_max_iterations == 6

        mem = RunMemory("p1", "r1", "todo", "CLI todo app", workspace=ws)
        with caplog.at_level("WARNING"):
            out = await agent.run(mem)

        assert call_count <= 6
        assert False in seen_tools_per_call  # tools disabled on final JSON prompt
        assert (ws / "docs" / "REQUIREMENTS.md").exists()
        assert out.functional_requirements
        assert "synthes" in caplog.text.lower() or "repeated tool call" in caplog.text.lower()

    async def test_loop_detection_prompts_and_parses_fenced_json(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.requirements_agent import RequirementsAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        calls: list[dict[str, Any]] = []

        async def looping_then_json(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            if len(calls) <= 2:
                return make_tool_response(
                    "write_file",
                    {
                        "path": "docs/REQUIREMENTS.md",
                        "content": "## Functional Requirements\n- FR1\n\n## Non-Functional Requirements\n- NFR1\n",
                    },
                    call_id=f"w_{len(calls)}",
                )
            # Final call with tools disabled returns prose + ```json fence
            return {
                "choices": [{
                    "message": {
                        "content": (
                            "Here is the final output:\n```json\n"
                            + json.dumps({
                                "summary": "Completed requirements",
                                "user_roles": ["User"],
                                "functional_requirements": ["FR1"],
                                "non_functional_requirements": ["NFR1"],
                                "acceptance_criteria": ["AC1"],
                                "artifact_path": "docs/REQUIREMENTS.md",
                            })
                            + "\n```"
                        ),
                        "tool_calls": [],
                    }
                }]
            }

        llm = LLMClient(settings=isolated_settings, completion_fn=looping_then_json)
        agent = RequirementsAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "todo", "CLI todo app", workspace=ws)
        out = await agent.run(mem)

        assert len(calls) == 3
        assert not calls[2].get("tools")
        assert "You already wrote the file. Reply now with the final JSON result only." in calls[2]["messages"][-1]["content"]
        assert out.summary == "Completed requirements"

    async def test_coder_writes_10_different_files_and_logs_iterations(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        step_counter = {"n": 0}
        emitted: list[dict[str, Any]] = []

        class CapturingBus(EventBus):
            async def emit(self, run_id: str, stage: str, event_type: str, **data: Any):
                emitted.append({"stage": stage, "event_type": event_type, "data": data})
                return await super().emit(run_id, stage, event_type, **data)

        async def write_10_files_then_finish(**kwargs: Any) -> dict[str, Any]:
            step_counter["n"] += 1
            idx = step_counter["n"]
            if idx <= 10:
                if idx == 1:
                    path, content = "__init__.py", '"""Package root."""\n'
                else:
                    path = f"mod_{idx}.py"
                    content = f"def fn_{idx}(x: int) -> int:\n    return x + {idx}\n"
                return make_tool_response("write_file", {"path": path, "content": content}, call_id=f"f_{idx}")
            return make_json_response({
                "summary": "Wrote all 10 modules.",
                "files_created": ["__init__.py", *[f"mod_{i}.py" for i in range(2, 11)]],
                "entry_point": "mod_2.py",
            })

        cfg = Settings()
        assert cfg.stage_max_iterations == {
            "requirements": 6,
            "architect": 6,
            "coder": 25,
            "tester": 15,
            "debugger": 15,
            "reviewer": 8,
            "docs": 8,
        }

        llm = LLMClient(settings=isolated_settings, completion_fn=write_10_files_then_finish)
        agent = CoderAgent(llm=llm, events=CapturingBus())
        assert agent.max_iterations == 25

        mem = RunMemory("p1", "r1", "app", "multi-module app", workspace=ws)
        out = await agent.run(mem)

        assert len(out.files_created) == 10
        assert step_counter["n"] == 11
        iterations = [e["data"].get("iteration") for e in emitted if e["data"].get("iteration")]
        assert "coder 7/25" in iterations
        assert "coder 11/25" in iterations

    async def test_same_file_different_content_does_not_trigger_loop_and_partial_coder_finishes(
        self, tmp_path: Path, isolated_settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        turn = {"n": 0}

        async def rewrite_different_content_until_limit(**kwargs: Any) -> dict[str, Any]:
            turn["n"] += 1
            # Rewrites cli.py with different content each time until max_iterations=3,
            # then refuses JSON on final call to verify partial-coder fallback.
            if turn["n"] <= 3:
                return make_tool_response(
                    "write_file",
                    {
                        "path": "cli.py",
                        "content": f"def main() -> int:\n    return {turn['n']}\n",
                    },
                    call_id=f"u_{turn['n']}",
                )
            return {"choices": [{"message": {"content": "not json", "tool_calls": []}}]}

        llm = LLMClient(settings=isolated_settings, completion_fn=rewrite_different_content_until_limit)
        agent = CoderAgent(llm=llm, events=EventBus(), max_iterations=3)
        mem = RunMemory("p1", "r1", "app", "cli app", workspace=ws)
        mem.record_stage_output(
            "architect",
            {
                "file_structure": ["__init__.py", "cli.py", "missing_helper.py"],
                "entry_point": "cli.py",
            },
        )

        with caplog.at_level("WARNING"):
            out = await agent.run(mem)

        # All 3 turns ran cleanly (content changed each turn, so loop detection stayed silent)
        assert turn["n"] >= 3
        assert "cli.py" in out.files_created
        assert "missing_helper.py" in out.notes
        assert "fell back to workspace synthesis" in caplog.text.lower()

    async def test_coder_premature_json_after_init_only_prompts_recovery_and_succeeds(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        seen_prompts: list[str] = []
        turn = {"n": 0}

        async def init_only_then_premature_json_then_real_code(**kwargs: Any) -> dict[str, Any]:
            turn["n"] += 1
            seen_prompts.append(kwargs["messages"][-1]["content"])
            if turn["n"] == 1:
                return make_tool_response("write_file", {"path": "__init__.py", "content": ""}, call_id="c1")
            if turn["n"] == 2:
                # Reproduces qwen2.5-coder:7b returning final JSON prematurely after only __init__.py
                return make_json_response({
                    "summary": "Claimed done too early",
                    "files_created": ["__init__.py"],
                    "entry_point": "cli.py",
                })
            if turn["n"] == 3:
                return make_tool_response(
                    "write_file",
                    {"path": "cli.py", "content": "def main() -> int:\n    return 0\n"},
                    call_id="c3",
                )
            return make_json_response({
                "summary": "Implemented cli.py",
                "files_created": ["__init__.py", "cli.py"],
                "entry_point": "cli.py",
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=init_only_then_premature_json_then_real_code)
        agent = CoderAgent(llm=llm, events=EventBus(), max_iterations=6)
        mem = RunMemory("p1", "r1", "expense", "cli expense tracker", workspace=ws)
        mem.record_stage_output(
            "architect",
            {"file_structure": ["__init__.py", "cli.py"], "entry_point": "cli.py"},
        )

        out = await agent.run(mem)
        assert turn["n"] == 4
        assert "cli.py" in out.files_created
        assert any("Completion rejected: Coder produced no application Python modules." in p for p in seen_prompts)
        assert any("cli.py" in p for p in seen_prompts)

    def test_coder_validator_catches_missing_sibling_import(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        (ws / "models.py").write_text("class Expense:\n    def __init__(self, amount: float):\n        self.amount = amount\n", encoding="utf-8")
        (ws / "cli.py").write_text("def add():\n    return Expense(10.0)\n", encoding="utf-8")

        with pytest.raises(StageExecutionError, match="from models import Expense"):
            validate_generated_python_code(ws)

    async def test_tester_receives_code_context_and_fixes_test_nameerror(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.tester_agent import TesterAgent

        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "models.py").write_text(
            "class Expense:\n    def __init__(self, amount: float, category: str):\n        self.amount = amount\n        self.category = category\n",
            encoding="utf-8",
        )
        # Simulate broken test left by Coder missing `from models import Expense`
        (ws / "tests" / "test_acceptance.py").write_text(
            "import pytest\nimport models\n\ndef test_expense():\n    e = Expense(10.0, 'Food')\n    assert e.amount == 10.0\n",
            encoding="utf-8",
        )

        calls: list[str] = []

        async def fix_test_completion(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs["messages"][-1]["content"])
            if len(calls) == 1:
                # First tries finishing without fixing -> rejected by NameError check!
                return make_json_response({
                    "summary": "Tests ready",
                    "test_files": ["tests/test_acceptance.py"],
                })
            if len(calls) == 2:
                return make_tool_response(
                    "write_file",
                    {
                        "path": "tests/test_acceptance.py",
                        "content": "from models import Expense\n\ndef test_expense():\n    e = Expense(10.0, 'Food')\n    assert e.amount == 10.0\n",
                    },
                )
            return make_json_response({
                "summary": "Tests fixed and passing",
                "test_files": ["tests/test_acceptance.py"],
                "passed": 1,
                "failed": 0,
                "total": 1,
                "all_passed": True,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=fix_test_completion)
        agent = TesterAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "expense", "cli expense tracker", workspace=ws)

        out = await agent.run(mem)
        assert out.all_passed is True
        assert out.passed == 1
        assert "class Expense:" in calls[0]
        assert any("NameError" in c for c in calls[1:])

    async def test_debugger_receives_exact_workspace_files_in_prompt(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "models.py").write_text("def calc(x):\n    return x - 1\n", encoding="utf-8")
        (ws / "tests" / "test_app.py").write_text("from models import calc\n\ndef test_calc():\n    assert calc(2) == 3\n", encoding="utf-8")

        prompts: list[str] = []

        async def debug_completion(**kwargs: Any) -> dict[str, Any]:
            prompts.append(kwargs["messages"][-1]["content"])
            if sum(1 for m in kwargs["messages"] if m.get("role") == "tool") == 0:
                return make_tool_response("patch_file", {"path": "models.py", "old_text": "return x - 1", "new_text": "return x + 1"})
            return make_json_response({"summary": "fixed", "loops_used": 1, "files_modified": ["models.py"], "all_passed": True})

        llm = LLMClient(settings=isolated_settings, completion_fn=debug_completion)
        agent = DebuggerAgent(llm=llm, events=EventBus(), max_debug_loops=2)
        mem = RunMemory("p1", "r1", "app", "calc", workspace=ws)

        out = await agent.run(mem)
        assert out.all_passed is True
        assert "### models.py" in prompts[0]
        assert "def calc(x):" in prompts[0]

    async def test_repeated_failed_patch_file_steers_to_write_file_instead_of_false_loop_exit(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws"
        ws.mkdir()
        turn = {"n": 0}
        seen_prompts: list[str] = []

        async def stub_then_failed_patches_then_write_file(**kwargs: Any) -> dict[str, Any]:
            turn["n"] += 1
            seen_prompts.append(kwargs["messages"][-1]["content"])
            if turn["n"] == 1:
                return make_tool_response(
                    "write_file",
                    {
                        "path": "services.py",
                        "content": (
                            "class Svc:\n"
                            "    def a(self):\n        raise NotImplementedError\n"
                            "    def b(self):\n        raise NotImplementedError\n"
                        ),
                    },
                    call_id="c1",
                )
            if turn["n"] in (2, 3):
                # Identical failing patch_file (old_text matches twice -> ERROR) repeated twice in a row
                return make_tool_response(
                    "patch_file",
                    {
                        "path": "services.py",
                        "old_text": "raise NotImplementedError",
                        "new_text": "return 1",
                    },
                    call_id=f"p{turn['n']}",
                )
            if turn["n"] == 4:
                # Must keep tools enabled and rewrite cleanly via write_file
                assert kwargs.get("tools"), "Tools should remain enabled after repeated failed patch_file"
                return make_tool_response(
                    "write_file",
                    {
                        "path": "services.py",
                        "content": "class Svc:\n    def a(self):\n        return 1\n    def b(self):\n        return 2\n",
                    },
                    call_id="w4",
                )
            return make_json_response({
                "summary": "Implemented Svc without stubs.",
                "files_created": ["services.py"],
                "entry_point": "services.py",
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=stub_then_failed_patches_then_write_file)
        agent = CoderAgent(llm=llm, events=EventBus(), max_iterations=10)
        mem = RunMemory("p1", "r1", "svc", "service app", workspace=ws)

        out = await agent.run(mem)
        assert "services.py" in out.files_created
        assert "raise NotImplementedError" not in (ws / "services.py").read_text(encoding="utf-8")
        assert any("write_file" in p for p in seen_prompts[2:])

    def test_ast_placeholder_detector_allows_custom_exception_pass(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        (ws / "errors.py").write_text(
            "class ValidationError(Exception):\n    pass\n\ndef check(x: int) -> int:\n    return x\n",
            encoding="utf-8",
        )
        files = validate_generated_python_code(ws)
        assert "errors.py" in files

    async def test_tester_fixture_setup_typeerror_is_passed_to_debugger_not_collection_crash(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.tester_agent import TesterAgent

        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "storage.py").write_text(
            "class StorageManager:\n    def __init__(self, filepath: str = 'x.json'):\n        self.filepath = filepath\n",
            encoding="utf-8",
        )
        (ws / "tests" / "test_storage.py").write_text(
            "import pytest\nfrom storage import StorageManager\n\n"
            "@pytest.fixture\ndef store(tmp_path):\n    return StorageManager(file_path=str(tmp_path / 'a.json'))\n\n"
            "def test_ok():\n    assert StorageManager().filepath == 'x.json'\n\n"
            "def test_err(store):\n    assert store.filepath\n",
            encoding="utf-8",
        )

        async def finish_tester(**kwargs: Any) -> dict[str, Any]:
            return make_json_response({
                "summary": "Ran tests",
                "test_files": ["tests/test_storage.py"],
                "passed": 1,
                "failed": 0,
                "errors": 1,
                "total": 2,
                "all_passed": False,
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=finish_tester)
        agent = TesterAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "app", "storage app", workspace=ws)

        out = await agent.run(mem)
        assert out.passed == 1
        assert out.errors == 1
        assert out.all_passed is False

    async def test_debugger_always_fails_reviewer_and_docs_still_run(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        engine = build_engine(isolated_settings.database_url)
        await init_db(engine)
        session_factory = build_session_factory(engine)
        events = EventBus(session_factory=session_factory)
        stages_visited: list[str] = []

        async def always_failing_debugger_pipeline(**kwargs: Any) -> dict[str, Any]:
            msgs = kwargs.get("messages", [])
            sys_msg = msgs[0]["content"] if msgs else ""
            tool_count = sum(1 for m in msgs if m.get("role") == "tool")

            if "RequirementsOutput" in sys_msg:
                stages_visited.append("requirements")
                return make_json_response({
                    "summary": "Converter requirements",
                    "user_roles": ["User"],
                    "functional_requirements": ["Convert Celsius to Fahrenheit"],
                    "non_functional_requirements": ["Modular Python"],
                    "acceptance_criteria": ["c_to_f(0) == 32"],
                    "artifact_path": "docs/REQUIREMENTS.md",
                })
            if "ArchitectOutput" in sys_msg:
                stages_visited.append("architect")
                return make_json_response({
                    "summary": "Converter design",
                    "architecture_overview": "Single module converter",
                    "components": [],
                    "file_structure": ["__init__.py", "converter.py", "tests/test_acceptance.py"],
                    "entry_point": "converter.py",
                    "mermaid_diagram": "flowchart TD\n  CLI --> Converter",
                    "artifact_path": "docs/DESIGN.md",
                })
            if "CoderOutput" in sys_msg:
                stages_visited.append("coder")
                if tool_count == 0:
                    return make_tool_response("write_file", {"path": "__init__.py", "content": '"""pkg"""\n'}, "c1")
                if tool_count == 1:
                    return make_tool_response(
                        "write_file",
                        {"path": "converter.py", "content": "def c_to_f(c: float) -> float:\n    return (c * 9 / 5) + 32\n"},
                        "c2",
                    )
                return make_json_response({
                    "summary": "Wrote converter.py",
                    "files_created": ["__init__.py", "converter.py"],
                    "entry_point": "converter.py",
                })
            if "TesterOutput" in sys_msg:
                stages_visited.append("tester")
                if tool_count == 0:
                    return make_tool_response(
                        "write_file",
                        {
                            "path": "tests/test_acceptance.py",
                            "content": (
                                "from converter import c_to_f\n\n"
                                "def test_freezing():\n    assert c_to_f(0) == 32\n\n"
                                "def test_boiling():\n    assert c_to_f(100) == 212\n\n"
                                "def test_wrong_expectation():\n    assert c_to_f(0) == 999\n"
                            ),
                        },
                        "t1",
                    )
                return make_json_response({
                    "summary": "2 passed, 1 failed",
                    "test_files": ["tests/test_acceptance.py"],
                    "passed": 2,
                    "failed": 1,
                    "total": 3,
                    "all_passed": False,
                })
            if "DebuggerOutput" in sys_msg:
                stages_visited.append("debugger")
                # Never fixes tests -> forces Debugger to exhaust loops with 2/3 still passing
                return make_json_response({
                    "summary": "Attempted debug without resolving failure.",
                    "loops_used": 1,
                    "files_modified": [],
                    "passed": 2,
                    "failed": 1,
                    "total": 3,
                    "all_passed": False,
                })
            if "ReviewerOutput" in sys_msg:
                stages_visited.append("reviewer")
                return make_json_response({
                    "summary": "Reviewed with failing test warning.",
                    "verdict": "FAIL",
                    "lint_summary": "0 syntax errors",
                    "requirements_met": ["Celsius conversion"],
                    "gaps": ["1 acceptance test still failing (2/3 passed)."],
                    "artifact_path": "docs/REVIEW.md",
                })
            if "DocsOutput" in sys_msg:
                stages_visited.append("docs")
                return make_json_response({
                    "summary": "Generated README despite partial test failures.",
                    "artifact_path": "README.md",
                    "sections_included": ["Overview", "Testing"],
                })
            return make_json_response({"summary": "done"})

        cfg = isolated_settings.model_copy(update={"debug_max_loops": 2})
        llm = LLMClient(settings=cfg, completion_fn=always_failing_debugger_pipeline)
        orch = PipelineOrchestrator(
            settings=cfg,
            session_factory=session_factory,
            events=events,
            llm_client=llm,
        )
        ws = tmp_path / "ws_warn"
        ws.mkdir()

        async with session_factory() as session:
            session.add(Project(id="p_warn", name="tempconv", idea="Celsius to Fahrenheit converter"))
            session.add(Run(id="r_warn", project_id="p_warn", status="pending", workspace_path=str(ws)))
            await session.commit()

        await orch.execute_run("r_warn")

        async with session_factory() as session:
            saved = await session.get(Run, "r_warn")
            assert saved is not None
            assert saved.status == "completed_with_warnings"
            outputs = json.loads(saved.stage_outputs_json)

        assert outputs["debugger"]["status"] == "done_with_warnings"
        assert outputs["debugger"]["passed"] == 2
        assert outputs["debugger"]["total"] == 3
        assert "reviewer" in outputs
        assert "docs" in outputs
        assert "reviewer" in stages_visited
        assert "docs" in stages_visited
        assert (ws / "docs" / "REVIEW.md").exists()
        assert (ws / "README.md").exists()

        await engine.dispose()

    async def test_coder_same_file_same_content_forever_ends_early_without_failing(
        self, tmp_path: Path, isolated_settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws_coder_loop"
        ws.mkdir()
        call_count = 0

        async def forever_same_coder_write(**kwargs: Any) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            return make_tool_response(
                "write_file",
                {"path": "cli.py", "content": "def main() -> int:\n    return 0\n"},
                call_id=f"c_{call_count}",
            )

        llm = LLMClient(settings=isolated_settings, completion_fn=forever_same_coder_write)
        agent = CoderAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "app", "cli app", workspace=ws)
        mem.record_stage_output(
            "architect",
            {"file_structure": ["__init__.py", "cli.py", "helper.py"], "entry_point": "cli.py"},
        )

        with caplog.at_level("WARNING"):
            out = await agent.run(mem)

        assert call_count < agent.max_iterations
        assert "cli.py" in out.files_created
        assert "helper.py" in out.notes

    async def test_coder_parallel_tool_calls_writes_multiple_files_per_turn(
        self, tmp_path: Path, isolated_settings: Settings
    ) -> None:
        from app.agents.coder_agent import CoderAgent

        ws = tmp_path / "ws_parallel"
        ws.mkdir()
        turn = {"n": 0}

        async def parallel_writes(**kwargs: Any) -> dict[str, Any]:
            turn["n"] += 1
            if turn["n"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "p1",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "__init__.py", "content": '"""pkg"""\n'}),
                                        },
                                    },
                                    {
                                        "id": "p2",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "models.py", "content": "class Item:\n    pass_x = 1\n"}),
                                        },
                                    },
                                    {
                                        "id": "p3",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "cli.py", "content": "from models import Item\n\ndef run() -> int:\n    return Item.pass_x\n"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                }
            return make_json_response({
                "summary": "Wrote 3 files in parallel.",
                "files_created": ["__init__.py", "models.py", "cli.py"],
                "entry_point": "cli.py",
            })

        llm = LLMClient(settings=isolated_settings, completion_fn=parallel_writes)
        agent = CoderAgent(llm=llm, events=EventBus())
        mem = RunMemory("p1", "r1", "app", "parallel app", workspace=ws)
        out = await agent.run(mem)

        assert turn["n"] == 2
        assert set(out.files_created) == {"__init__.py", "cli.py", "models.py"}
