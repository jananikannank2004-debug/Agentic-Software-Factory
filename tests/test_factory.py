"""Tests for AgentFactory: state, orchestrator, contracts, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.state import STAGES, STATUS_DONE, STATUS_FAILED, STATUS_PENDING, PipelineState
from factory.orchestrator import Orchestrator, PipelineError, MAX_STAGE_RETRIES
from factory.agents import AGENT_REGISTRY
from factory.contracts import (
    BaseAgent,
    ContractViolation,
    OutputContract,
    MAX_VALIDATION_RETRIES,
)


# ─────────────────────────────────────────── helpers

@pytest.fixture()
def tmp_state(tmp_path: Path) -> PipelineState:
    return PipelineState(tmp_path / "state.json")


def _stub_configs(tmp_path: Path) -> dict[str, dict]:
    """Inject run_fn for every stage so no Ollama call is made."""
    return {
        stage: {"run_fn": lambda _s, _st=stage: f"{_st} completed (stub)"}
        for stage in STAGES
    }


# ─────────────────────────────────────────── PipelineState

class TestPipelineState:
    def test_initial_state(self, tmp_state: PipelineState) -> None:
        assert tmp_state.current_stage == STAGES[0]
        for s in STAGES:
            assert tmp_state.get_stage(s)["status"] == STATUS_PENDING

    def test_save_and_reload(self, tmp_path: Path) -> None:
        p = tmp_path / "state.json"
        s = PipelineState(p)
        s.set_stage_status("design", STATUS_DONE)
        s.save()

        s2 = PipelineState(p)
        assert s2.get_stage("design")["status"] == STATUS_DONE

    def test_set_artifact(self, tmp_state: PipelineState) -> None:
        tmp_state.set_artifact("requirements", "spec.md")
        assert tmp_state.get_artifact("requirements") == "spec.md"

    def test_increment_retry(self, tmp_state: PipelineState) -> None:
        assert tmp_state.increment_retry("develop") == 1
        assert tmp_state.increment_retry("develop") == 2

    def test_reset_clears_state(self, tmp_state: PipelineState) -> None:
        tmp_state.set_stage_status("design", STATUS_DONE)
        tmp_state.reset()
        assert tmp_state.get_stage("design")["status"] == STATUS_PENDING

    def test_reset_from_stage(self, tmp_state: PipelineState) -> None:
        tmp_state.reset(from_stage="develop")
        assert tmp_state.current_stage == "develop"
        assert tmp_state.get_stage("requirements")["status"] == STATUS_DONE
        assert tmp_state.get_stage("design")["status"] == STATUS_DONE
        assert tmp_state.get_stage("develop")["status"] == STATUS_PENDING

    def test_reset_invalid_stage(self, tmp_state: PipelineState) -> None:
        with pytest.raises(ValueError, match="Unknown stage"):
            tmp_state.reset(from_stage="nonexistent")

    def test_summary_keys(self, tmp_state: PipelineState) -> None:
        summary = tmp_state.summary()
        assert set(summary.keys()) == set(STAGES)

    def test_corrupted_json_falls_back_to_fresh(self, tmp_path: Path) -> None:
        p = tmp_path / "state.json"
        p.write_text("NOT JSON", encoding="utf-8")
        s = PipelineState(p)
        assert s.current_stage == STAGES[0]


# ─────────────────────────────────────────── Orchestrator (mock agents)

def _make_configs(run_fns: dict[str, object]) -> dict[str, dict]:
    """Wrap run callables into agent config dicts."""
    return {stage: {"run_fn": fn} for stage, fn in run_fns.items()}


class TestOrchestrator:
    def test_full_pipeline_success(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        orch = Orchestrator(tmp_state, agent_configs=_stub_configs(tmp_path))
        summary = orch.run()
        assert all(v == STATUS_DONE for v in summary.values())

    def test_artifacts_stored(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        orch = Orchestrator(tmp_state, agent_configs=_stub_configs(tmp_path))
        orch.run()
        for stage in STAGES:
            assert tmp_state.get_artifact(stage) is not None

    def test_resume_from_stage_skips_done(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        tmp_state.reset(from_stage="develop")
        started: list[str] = []
        orch = Orchestrator(
            tmp_state,
            agent_configs=_stub_configs(tmp_path),
            on_stage_start=lambda s: started.append(s),
        )
        orch.run()
        assert "requirements" not in started
        assert "design" not in started
        assert "develop" in started

    def test_stage_failure_retries_then_raises(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        calls: list[int] = [0]

        def boom(_state: PipelineState) -> str:
            calls[0] += 1
            raise RuntimeError("mock failure")

        configs = {**_stub_configs(tmp_path), **_make_configs({"requirements": boom})}
        orch = Orchestrator(tmp_state, agent_configs=configs)
        with pytest.raises(PipelineError, match="requirements"):
            orch.run()

        assert calls[0] == MAX_STAGE_RETRIES
        assert tmp_state.get_stage("requirements")["status"] == STATUS_FAILED
        assert tmp_state.get_stage("requirements")["retries"] == MAX_STAGE_RETRIES

    def test_callbacks_called(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        started: list[str] = []
        done: list[str] = []
        orch = Orchestrator(
            tmp_state,
            agent_configs=_stub_configs(tmp_path),
            on_stage_start=lambda s: started.append(s),
            on_stage_done=lambda s, _a: done.append(s),
        )
        orch.run()
        assert started == STAGES
        assert done == STAGES

    def test_state_persisted_after_each_stage(self, tmp_path: Path) -> None:
        p = tmp_path / "state.json"
        state = PipelineState(p)
        Orchestrator(state, agent_configs=_stub_configs(tmp_path)).run()
        reloaded = PipelineState(p)
        assert all(v == STATUS_DONE for v in reloaded.summary().values())

    def test_custom_artifact_from_run_fn(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        configs = {
            **_stub_configs(tmp_path),
            **_make_configs({"requirements": lambda _s: "custom-artifact"}),
        }
        Orchestrator(tmp_state, agent_configs=configs).run()
        assert tmp_state.get_artifact("requirements") == "custom-artifact"


# ─────────────────────────────────────────── Agent registry

class TestAgentRegistry:
    def test_all_stages_registered(self) -> None:
        assert set(AGENT_REGISTRY.keys()) == set(STAGES)

    def test_agents_run_without_llm(self, tmp_state: PipelineState) -> None:
        """All agents must work when run_fn is injected (no Ollama needed)."""
        for stage, cls in AGENT_REGISTRY.items():
            agent = cls(tmp_state, config={"run_fn": lambda _s, _st=stage: f"{_st} completed (stub)"})
            result = agent.run_validated()
            assert isinstance(result, str)
            assert stage in result


# ─────────────────────────────────────────── OutputContract

class TestOutputContract:
    def test_passes_when_file_exists_with_sections(self, tmp_path: Path) -> None:
        f = tmp_path / "out.md"
        f.write_text("## Functional Requirements\n## Non-Functional Requirements\n", encoding="utf-8")
        c = OutputContract(output_path=f, required_sections=["## Functional Requirements", "## Non-Functional Requirements"])
        c.validate()  # must not raise

    def test_fails_when_file_missing(self, tmp_path: Path) -> None:
        c = OutputContract(output_path=tmp_path / "missing.md")
        with pytest.raises(ContractViolation, match="not found"):
            c.validate()

    def test_fails_when_file_empty(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.md"
        f.write_text("   \n", encoding="utf-8")
        c = OutputContract(output_path=f)
        with pytest.raises(ContractViolation, match="empty"):
            c.validate()

    def test_fails_when_section_missing(self, tmp_path: Path) -> None:
        f = tmp_path / "partial.md"
        f.write_text("## Functional Requirements\n", encoding="utf-8")
        c = OutputContract(output_path=f, required_sections=["## Non-Functional Requirements"])
        with pytest.raises(ContractViolation, match="missing required sections"):
            c.validate()

    def test_reprompt_injected_on_retry(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        """run_validated must inject _reprompt into config on retry attempts."""
        reprompts: list[str] = []
        output_file = tmp_path / "out.md"

        class FixingAgent(BaseAgent):
            name = "requirements"

            def contract(self) -> OutputContract:
                return OutputContract(output_path=output_file, required_sections=["## Done"])

            def run(self) -> str:
                reprompts.append(self.config.get("_reprompt", ""))
                # Write valid output only on the second attempt
                if len(reprompts) >= 2:
                    output_file.write_text("## Done\n", encoding="utf-8")
                return "done"

        agent = FixingAgent(tmp_state)
        result = agent.run_validated()
        assert result == "done"
        assert len(reprompts) == 2
        assert "failed validation" in reprompts[1]

    def test_raises_after_max_retries(self, tmp_state: PipelineState, tmp_path: Path) -> None:
        """run_validated must raise ContractViolation after MAX_VALIDATION_RETRIES."""
        output_file = tmp_path / "never.md"

        class AlwaysFailAgent(BaseAgent):
            name = "requirements"

            def contract(self) -> OutputContract:
                return OutputContract(output_path=output_file)

            def run(self) -> str:
                return "noop"

        agent = AlwaysFailAgent(tmp_state)
        with pytest.raises(ContractViolation, match="failed contract"):
            agent.run_validated()

    def test_requirements_agent_contract_sections(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """RequirementsAgent contract requires both standard sections."""
        from factory.agents.requirements import RequirementsAgent, REQUIRED_SECTIONS
        agent = RequirementsAgent(tmp_state, config={"workspace": str(tmp_path)})
        c = agent.contract()
        assert c.output_path == tmp_path / "docs" / "REQUIREMENTS.md"
        assert set(REQUIRED_SECTIONS).issubset(set(c.required_sections))

    def test_design_agent_contract_sections(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """DesignAgent contract requires architecture, components, and mermaid."""
        from factory.agents.design import DesignAgent, REQUIRED_SECTIONS
        agent = DesignAgent(tmp_state, config={"workspace": str(tmp_path)})
        c = agent.contract()
        assert c.output_path == tmp_path / "docs" / "DESIGN.md"
        assert "```mermaid" in c.required_sections

    def test_developer_agent_contract_path(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """DeveloperAgent contract points to output/<project>/__init__.py."""
        from factory.agents.developer import DeveloperAgent
        agent = DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        c = agent.contract()
        assert c.output_path == tmp_path / "output" / "myapp" / "__init__.py"


class TestDeveloperAgentPaths:
    """Verify files land directly in output/<project>/, not nested deeper."""

    def test_system_prompt_has_no_output_dir_placeholder(self) -> None:
        from factory.agents.developer import SYSTEM_PROMPT
        assert "{output_dir}" not in SYSTEM_PROMPT

    def test_system_prompt_instructs_relative_paths(self) -> None:
        from factory.agents.developer import SYSTEM_PROMPT
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "relative" in prompt_lower or "__init__.py" in SYSTEM_PROMPT
        lines_with_output = [
            ln for ln in SYSTEM_PROMPT.splitlines()
            if "output/" in ln
            and not ln.strip().startswith("Do NOT")
            and not ln.strip().startswith("-")
            and not ln.strip().startswith("#")
        ]
        assert lines_with_output == [], (
            f"SYSTEM_PROMPT contains bare 'output/' outside a prohibition: {lines_with_output}"
        )

    def test_default_max_steps_is_configurable(self) -> None:
        from factory.agents.developer import DEFAULT_MAX_STEPS
        assert DEFAULT_MAX_STEPS >= 40

    def test_system_prompt_requires_docstring_not_placeholder(self) -> None:
        """SYSTEM_PROMPT must instruct a real docstring."""
        from factory.agents.developer import SYSTEM_PROMPT
        assert "docstring" in SYSTEM_PROMPT.lower()

    def test_contract_rejects_init_only_project(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """DeveloperContract must reject a project that has only __init__.py."""
        from factory.agents.developer import DeveloperAgent
        output_dir = tmp_path / "output" / "myapp"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        agent = DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        with pytest.raises(ContractViolation, match="application source module"):
            agent.contract().validate()

    def test_contract_passes_with_app_module(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """DeveloperContract must pass when __init__.py and at least one real app module exist."""
        from factory.agents.developer import DeveloperAgent
        output_dir = tmp_path / "output" / "myapp"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        # Real implementation — not a placeholder
        (output_dir / "cli.py").write_text(
            """def main():
    print(\"Hello\")

def add(a, b):
    return a + b
""",
            encoding="utf-8",
        )
        agent = DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        agent.contract().validate()  # must not raise

    def test_run_does_not_delete_existing_files_on_retry(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """Files written in a previous attempt must survive into the next run() call."""
        from factory.agents.developer import DeveloperAgent
        from unittest.mock import MagicMock

        output_dir = tmp_path / "output" / "todo"
        output_dir.mkdir(parents=True, exist_ok=True)
        # Simulate a file written by attempt 1
        (output_dir / "__init__.py").write_text('"""todo"""\n', encoding="utf-8")
        (output_dir / "cli.py").write_text("def main(): pass\n", encoding="utf-8")

        class NoopLoop:
            def run(self, task: str, memory=None):
                r = MagicMock()
                r.status = "finished"
                return r

        import factory.agents.developer as dev_mod
        original = dev_mod.AgentLoop
        dev_mod.AgentLoop = lambda **kw: NoopLoop()
        try:
            agent = DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": "todo"})
            agent.run()
        finally:
            dev_mod.AgentLoop = original

        # Both files must still exist after run()
        assert (output_dir / "__init__.py").exists(), "__init__.py was deleted by run()"
        assert (output_dir / "cli.py").exists(), "cli.py was deleted by run()"

    def test_existing_files_listed_in_user_msg_on_retry(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """When files already exist, user_msg must mention them so the LLM can continue."""
        from factory.agents.developer import DeveloperAgent
        from unittest.mock import MagicMock

        output_dir = tmp_path / "output" / "todo"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "__init__.py").write_text('"""todo"""\n', encoding="utf-8")

        captured: list[str] = []

        class CapturingLoop:
            def run(self, task: str, memory=None):
                captured.append(task)
                r = MagicMock()
                r.status = "finished"
                return r

        import factory.agents.developer as dev_mod
        original = dev_mod.AgentLoop
        dev_mod.AgentLoop = lambda **kw: CapturingLoop()
        try:
            agent = DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": "todo"})
            agent.run()
        finally:
            dev_mod.AgentLoop = original

        assert captured, "AgentLoop.run was never called"
        assert "__init__.py" in captured[0], (
            f"user_msg does not mention existing files: {captured[0]!r}"
        )

    def test_run_fn_isolation(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """run_fn injection must bypass the LLM entirely."""
        from factory.agents.developer import DeveloperAgent
        agent = DeveloperAgent(tmp_state, config={
            "run_fn": lambda _s: "develop completed (stub)",
        })
        result = agent.run_validated()
        assert result == "develop completed (stub)"


class TestTesterAgentPaths:
    """Verify TesterAgent uses relative paths, not output/<project>/tests/."""

    def test_system_prompt_uses_relative_test_path(self) -> None:
        from factory.agents.tester import SYSTEM_PROMPT
        assert "tests/test_acceptance.py" in SYSTEM_PROMPT
        assert "output/" not in SYSTEM_PROMPT or "Do NOT" in SYSTEM_PROMPT

    def test_system_prompt_no_bare_output_prefix(self) -> None:
        from factory.agents.tester import SYSTEM_PROMPT
        lines_with_output = [
            ln for ln in SYSTEM_PROMPT.splitlines()
            if "output/" in ln and not ln.strip().startswith("Do NOT")
            and not ln.strip().startswith("-")
        ]
        assert lines_with_output == [], (
            f"SYSTEM_PROMPT has bare 'output/' outside a prohibition: {lines_with_output}"
        )

    def test_user_msg_no_output_prefix(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """user_msg must not tell the LLM to write into output/<project>/tests/."""
        from factory.agents.tester import TesterAgent
        from unittest.mock import MagicMock

        captured: list[str] = []

        class CapturingLoop:
            def run(self, task: str, memory=None):
                captured.append(task)
                r = MagicMock()
                r.status = "finished"
                return r

        (tmp_path / "output" / "myapp").mkdir(parents=True, exist_ok=True)
        agent = TesterAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})

        import factory.agents.tester as tester_mod
        original = tester_mod.AgentLoop
        tester_mod.AgentLoop = lambda **kw: CapturingLoop()
        try:
            agent.run()
        finally:
            tester_mod.AgentLoop = original

        assert captured, "AgentLoop.run was never called"
        assert "output/myapp" not in captured[0], (
            f"user_msg still references 'output/myapp': {captured[0]!r}"
        )

    def test_contract_path_is_under_output_project(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """Contract output_path must be output/<project>/tests/test_acceptance.py."""
        from factory.agents.tester import TesterAgent
        agent = TesterAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        c = agent.contract()
        assert c.output_path == tmp_path / "output" / "myapp" / "tests" / "test_acceptance.py"

    def test_mock_llm_writes_test_file_at_relative_path(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """A mock LLM writing tests/test_acceptance.py must land in
        output/<project>/tests/test_acceptance.py, not nested deeper."""
        from factory.agents.tester import TesterAgent
        from agent.llm import LLMResponse, ToolCall
        from unittest.mock import MagicMock

        project = "myapp"
        output_dir = tmp_path / "output" / project
        output_dir.mkdir(parents=True, exist_ok=True)

        call_count = 0

        # Write a real app module so the import check passes
        (output_dir / "app.py").write_text(
            "def greet(name):\n    return f'Hello {name}'\n",
            encoding="utf-8",
        )

        def fake_chat(messages, tools=None, fallback_instructions=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(
                        name="write_file",
                        arguments={
                            "path": "tests/test_acceptance.py",
                            # Real assert importing the app module
                            "content": (
                                "import pytest\n"
                                "from app import greet\n"
                                "\n"
                                "def test_greet():\n"
                                "    assert greet('world') == 'Hello world'\n"
                            ),
                        },
                    )],
                )
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(name="finish", arguments={"summary": "done"})],
            )

        mock_llm = MagicMock()
        mock_llm.native_tools_supported = False
        mock_llm.chat = fake_chat

        agent = TesterAgent(tmp_state, config={
            "workspace": str(tmp_path),
            "project": project,
            "llm": mock_llm,
        })
        agent.run()

        expected = output_dir / "tests" / "test_acceptance.py"
        assert expected.exists(), f"Test file not found at {expected}"
        nested = output_dir / "output" / project / "tests" / "test_acceptance.py"
        assert not nested.exists(), f"Nested duplicate path exists: {nested}"


class TestDocumenterAgent:
    """Verify DocumenterAgent path handling, contract, and mock-LLM behaviour."""

    def test_contract_path(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        from factory.agents.documenter import DocumenterAgent
        agent = DocumenterAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        assert agent.contract().output_path == tmp_path / "output" / "myapp" / "README.md"

    def test_required_sections_present(self) -> None:
        from factory.agents.documenter import REQUIRED_SECTIONS
        for section in ("## Overview", "## Features", "## Installation", "## Usage", "## Testing"):
            assert section in REQUIRED_SECTIONS

    def test_default_max_steps_configurable(self) -> None:
        from factory.agents.documenter import DEFAULT_MAX_STEPS
        assert DEFAULT_MAX_STEPS >= 10

    def test_system_prompt_uses_relative_path(self) -> None:
        from factory.agents.documenter import SYSTEM_PROMPT
        assert 'path="README.md"' in SYSTEM_PROMPT or "README.md" in SYSTEM_PROMPT
        # Must not instruct the LLM to use an absolute or output-prefixed path
        lines_with_output = [
            ln for ln in SYSTEM_PROMPT.splitlines()
            if "output/" in ln and not ln.strip().startswith("Do NOT")
        ]
        assert lines_with_output == [], (
            f"SYSTEM_PROMPT has bare 'output/' outside a prohibition: {lines_with_output}"
        )

    def test_run_fn_isolation(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        """run_fn injection must bypass the LLM entirely."""
        from factory.agents.documenter import DocumenterAgent
        agent = DocumenterAgent(tmp_state, config={
            "run_fn": lambda _s: "document completed (stub)",
        })
        result = agent.run_validated()
        assert result == "document completed (stub)"

    def test_mock_llm_writes_readme_at_relative_path(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """A mock LLM writing README.md with a plain relative path must produce
        output/<project>/README.md, not a nested or missing file."""
        from factory.agents.documenter import DocumenterAgent
        from agent.llm import LLMResponse, ToolCall
        from unittest.mock import MagicMock

        project = "myapp"
        output_dir = tmp_path / "output" / project
        output_dir.mkdir(parents=True, exist_ok=True)

        call_count = 0
        readme_content = (
            "## Overview\nA project.\n"
            "## Features\n- feature\n"
            "## Installation\npip install .\n"
            "## Usage\npython -m myapp\n"
            "## Testing\npytest\n"
        )

        def fake_chat(messages, tools=None, fallback_instructions=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(
                        name="write_file",
                        arguments={"path": "README.md", "content": readme_content},
                    )],
                )
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(name="finish", arguments={"summary": "done"})],
            )

        mock_llm = MagicMock()
        mock_llm.native_tools_supported = False
        mock_llm.chat = fake_chat

        agent = DocumenterAgent(tmp_state, config={
            "workspace": str(tmp_path),
            "project": project,
            "llm": mock_llm,
        })
        agent.run()

        expected = output_dir / "README.md"
        assert expected.exists(), f"README.md not found at {expected}"
        assert expected.read_text(encoding="utf-8").strip(), "README.md is empty"
        # Must not be nested
        nested = output_dir / "output" / project / "README.md"
        assert not nested.exists(), f"Nested duplicate path exists: {nested}"

    def test_run_raises_contract_violation_when_readme_missing(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """run() must raise ContractViolation immediately if README.md is not written."""
        from factory.agents.documenter import DocumenterAgent
        from factory.contracts import ContractViolation
        from agent.llm import LLMResponse, ToolCall
        from unittest.mock import MagicMock

        output_dir = tmp_path / "output" / "myapp"
        output_dir.mkdir(parents=True, exist_ok=True)

        def fake_chat(messages, tools=None, fallback_instructions=None):
            # LLM never calls write_file — just finishes immediately
            return LLMResponse(
                content="done",
                tool_calls=[ToolCall(name="finish", arguments={"summary": "done"})],
            )

        mock_llm = MagicMock()
        mock_llm.native_tools_supported = False
        mock_llm.chat = fake_chat

        agent = DocumenterAgent(tmp_state, config={
            "workspace": str(tmp_path),
            "project": "myapp",
            "llm": mock_llm,
        })
        with pytest.raises(ContractViolation, match="README.md was not written"):
            agent.run()


class TestCLI:
    def test_run_command_exits_zero(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from factory.cli import build_parser, cmd_run
        monkeypatch.chdir(tmp_path)
        # Patch Orchestrator.run to avoid real agent execution
        monkeypatch.setattr(Orchestrator, "run", lambda self: {s: STATUS_DONE for s in STAGES})
        parser = build_parser()
        args = parser.parse_args(["--state-file", str(tmp_path / "s.json"), "run"])
        rc = cmd_run(args)
        assert rc == 0

    def test_status_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from factory.cli import build_parser, cmd_status
        monkeypatch.chdir(tmp_path)
        parser = build_parser()
        args = parser.parse_args(["--state-file", str(tmp_path / "s.json"), "status"])
        rc = cmd_status(args)
        assert rc == 0

    def test_reset_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from factory.cli import build_parser, cmd_reset
        monkeypatch.chdir(tmp_path)
        parser = build_parser()
        args = parser.parse_args(["--state-file", str(tmp_path / "s.json"), "reset"])
        rc = cmd_reset(args)
        assert rc == 0

    def test_from_stage_flag(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from factory.cli import build_parser, cmd_run
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Orchestrator, "run", lambda self: {s: STATUS_DONE for s in STAGES})
        parser = build_parser()
        args = parser.parse_args([
            "--state-file", str(tmp_path / "s.json"),
            "run", "--from-stage", "develop",
        ])
        assert args.from_stage == "develop"
        rc = cmd_run(args)
        assert rc == 0

    def test_pipeline_failure_returns_nonzero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from factory.cli import build_parser, cmd_run

        def mock_run(self):  # noqa: ANN001
            raise PipelineError("forced failure")

        monkeypatch.setattr(Orchestrator, "run", mock_run)
        monkeypatch.chdir(tmp_path)
        parser = build_parser()
        args = parser.parse_args(["--state-file", str(tmp_path / "s.json"), "run"])
        rc = cmd_run(args)
        assert rc == 1


# ─────────────────────────────────────────── RunLogger

class TestRunLogger:
    def test_log_event_creates_jsonl(self, tmp_path: Path) -> None:
        from factory.logger import RunLogger
        logger = RunLogger(log_dir=tmp_path / "logs", run_id="abc123")
        logger.log_event("requirements", "start", task="build")
        log_file = tmp_path / "logs" / "abc123" / "requirements.jsonl"
        assert log_file.exists()
        record = json.loads(log_file.read_text(encoding="utf-8").strip())
        assert record["event"] == "start"
        assert record["agent"] == "requirements"
        assert record["run_id"] == "abc123"

    def test_multiple_events_appended(self, tmp_path: Path) -> None:
        from factory.logger import RunLogger
        logger = RunLogger(log_dir=tmp_path / "logs", run_id="xyz")
        logger.log_event("design", "start")
        logger.log_event("design", "done", artifact="DESIGN.md")
        lines = (tmp_path / "logs" / "xyz" / "design.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[1])["event"] == "done"

    def test_summary_table_shape(self, tmp_path: Path) -> None:
        from factory.logger import RunLogger
        logger = RunLogger(log_dir=tmp_path / "logs", run_id="r1")
        stats = [{"stage": s, "status": "done", "elapsed_s": 1.5, "retries": 0, "test_pass_rate": "3/3"} for s in STAGES]
        rows = logger.summary_table(stats)
        assert len(rows) == len(STAGES)
        assert rows[0]["stage"] == STAGES[0]
        assert rows[0]["elapsed_s"] == "1.5s"

    def test_new_run_id_unique(self) -> None:
        from factory.logger import new_run_id
        ids = {new_run_id() for _ in range(20)}
        assert len(ids) == 20

    def test_orchestrator_logs_events(self, tmp_path: Path) -> None:
        from factory.logger import RunLogger
        state = PipelineState(tmp_path / "state.json")
        logger = RunLogger(log_dir=tmp_path / "logs", run_id="test_run")
        Orchestrator(state, agent_configs=_stub_configs(tmp_path), logger=logger).run()
        # Every stage should have a JSONL file
        log_dir = tmp_path / "logs" / "test_run"
        for stage in STAGES:
            assert (log_dir / f"{stage}.jsonl").exists()


# ─────────────────────────────────────────── New agent contracts

class TestNewAgentContracts:
    def test_tester_contract_path(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        from factory.agents.tester import TesterAgent
        agent = TesterAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        c = agent.contract()
        assert c.output_path == tmp_path / "output" / "myapp" / "tests" / "test_acceptance.py"
        assert "import pytest" in c.required_sections
        assert "def test_" in c.required_sections

    def test_debugger_skips_when_no_test_file(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        from factory.agents.debugger import DebuggerAgent
        agent = DebuggerAgent(tmp_state, config={
            "workspace": str(tmp_path), "project": "myapp",
            "run_fn": None,  # force real run() path
        })
        # No test file exists → should return skip message without calling Ollama
        result = agent.run()
        assert "skipped" in result

    def test_reviewer_contract_sections(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        from factory.agents.reviewer import ReviewerAgent, REQUIRED_SECTIONS
        agent = ReviewerAgent(tmp_state, config={"workspace": str(tmp_path)})
        c = agent.contract()
        assert c.output_path == tmp_path / "docs" / "REVIEW.md"
        assert set(REQUIRED_SECTIONS).issubset(set(c.required_sections))

    def test_documenter_contract_sections(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        from factory.agents.documenter import DocumenterAgent, REQUIRED_SECTIONS
        agent = DocumenterAgent(tmp_state, config={"workspace": str(tmp_path), "project": "myapp"})
        c = agent.contract()
        assert c.output_path == tmp_path / "output" / "myapp" / "README.md"
        assert set(REQUIRED_SECTIONS).issubset(set(c.required_sections))
        assert "## Installation" in c.required_sections
        assert "## Usage" in c.required_sections


# ─────────────────────────────────────────── ReviewGap loop-back

class TestReviewGapLoopback:
    def test_review_gap_triggers_repair_cycle(self, tmp_path: Path) -> None:
        """When reviewer raises ReviewGap, orchestrator resets develop/test/debug/review
        and re-runs them. On second FAIL it raises PipelineError."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        review_calls: list[int] = [0]
        develop_calls: list[int] = [0]

        def develop_fn(_s: PipelineState) -> str:
            develop_calls[0] += 1
            return "develop done"

        def review_fn(_s: PipelineState) -> str:
            review_calls[0] += 1
            from factory.contracts import ReviewGap
            raise ReviewGap(["missing auth endpoint"])

        configs = {
            **_stub_configs(tmp_path),
            "develop": {"run_fn": develop_fn},
            "review": {"run_fn": review_fn},
        }
        orch = Orchestrator(state, agent_configs=configs)
        with pytest.raises(PipelineError, match="repair loops"):
            orch.run()
        # develop re-ran once per review loop; review ran MAX_REVIEW_LOOPS times
        assert review_calls[0] == MAX_REVIEW_LOOPS
        assert develop_calls[0] == MAX_REVIEW_LOOPS
        assert state.get_stage("review")["status"] == STATUS_FAILED

    def test_review_gap_exceeds_max_loops_raises(self, tmp_path: Path) -> None:
        """After MAX_REVIEW_LOOPS FAIL verdicts the orchestrator raises PipelineError."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        review_calls: list[int] = [0]

        def always_gap(_s: PipelineState) -> str:
            review_calls[0] += 1
            from factory.contracts import ReviewGap
            raise ReviewGap(["gap forever"])

        configs = {**_stub_configs(tmp_path), **{"review": {"run_fn": always_gap}}}
        orch = Orchestrator(state, agent_configs=configs)
        with pytest.raises(PipelineError, match="repair loops"):
            orch.run()
        assert review_calls[0] == MAX_REVIEW_LOOPS
        assert state.get_stage("review")["status"] == STATUS_FAILED

    def test_review_gap_injects_gaps_into_develop_config(self, tmp_path: Path) -> None:
        """After a ReviewGap, develop is re-run with _review_gaps injected in its config."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        gaps_seen: list[list] = []

        def develop_fn(_s: PipelineState) -> str:
            # Capture whatever gaps were injected into the develop config
            gaps_seen.append(list(orch.agent_configs.get("develop", {}).get("_review_gaps", [])))
            return "develop done"

        def review_fn(_s: PipelineState) -> str:
            from factory.contracts import ReviewGap
            raise ReviewGap(["missing endpoint"])

        configs: dict = {
            **_stub_configs(tmp_path),
            "develop": {"run_fn": develop_fn},
            "review": {"run_fn": review_fn},
        }
        orch = Orchestrator(state, agent_configs=configs)
        with pytest.raises(PipelineError):
            orch.run()
        # develop ran more than once (repair loop) and gaps were injected on the second run
        assert len(gaps_seen) == MAX_REVIEW_LOOPS
        assert "missing endpoint" in gaps_seen[1]


# ─────────────────────────────────────────── State timing + pass rate

class TestStateTiming:
    def test_set_stage_started_and_elapsed(self, tmp_state: PipelineState) -> None:
        import time
        tmp_state.set_stage_started("requirements")
        time.sleep(0.05)
        tmp_state.set_stage_elapsed("requirements")
        assert tmp_state.get_stage("requirements")["elapsed_s"] > 0

    def test_set_test_pass_rate(self, tmp_state: PipelineState) -> None:
        tmp_state.set_test_pass_rate("test", "5/6")
        assert tmp_state.get_stage("test")["test_pass_rate"] == "5/6"

    def test_stage_stats_returns_all_stages(self, tmp_state: PipelineState) -> None:
        rows = tmp_state.stage_stats()
        assert len(rows) == len(STAGES)
        assert rows[0]["stage"] == STAGES[0]
        assert "elapsed_s" in rows[0]
        assert "retries" in rows[0]

    def test_orchestrator_records_elapsed(self, tmp_path: Path) -> None:
        state = PipelineState(tmp_path / "state.json")
        Orchestrator(state, agent_configs=_stub_configs(tmp_path)).run()
        for stage in STAGES:
            assert state.get_stage(stage)["elapsed_s"] >= 0


# ─────────────────────────────────────────── Reviewer gap extraction

class TestReviewerGapExtraction:
    def test_extract_gaps_from_fail_verdict(self, tmp_path: Path) -> None:
        from factory.agents.reviewer import _extract_gaps
        review_md = tmp_path / "REVIEW.md"
        review_md.write_text(
            "## Lint Results\nclean\n## Requirements Coverage\nok\n## Verdict\nFAIL: missing auth, missing pagination\n",
            encoding="utf-8",
        )
        gaps = _extract_gaps(review_md)
        assert "missing auth" in gaps
        assert "missing pagination" in gaps

    def test_extract_gaps_empty_on_pass(self, tmp_path: Path) -> None:
        from factory.agents.reviewer import _extract_gaps
        review_md = tmp_path / "REVIEW.md"
        review_md.write_text(
            "## Lint Results\nclean\n## Requirements Coverage\nall met\n## Verdict\nPASS\n",
            encoding="utf-8",
        )
        assert _extract_gaps(review_md) == []


# ─────────────────────────────────────────── CLI final summary table

class TestCLISummaryTable:
    def test_final_summary_table_printed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from factory.cli import build_parser, cmd_run
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Orchestrator, "run", lambda self: {s: STATUS_DONE for s in STAGES})
        parser = build_parser()
        args = parser.parse_args([
            "--state-file", str(tmp_path / "s.json"),
            "run", "--workspace", str(tmp_path),
        ])
        rc = cmd_run(args)
        assert rc == 0
        assert (tmp_path / "logs").exists()


# ─────────────────────────────────────────── Task 1: Developer placeholder rejection

class TestDeveloperPlaceholderRejection:
    """DeveloperContract must reject placeholder-only application modules."""

    def _make_agent(self, tmp_path: Path, tmp_state: PipelineState, project: str = "myapp"):
        from factory.agents.developer import DeveloperAgent
        return DeveloperAgent(tmp_state, config={"workspace": str(tmp_path), "project": project})

    def _output_dir(self, tmp_path: Path, project: str = "myapp") -> Path:
        d = tmp_path / "output" / project
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").write_text('"""pkg"""\n', encoding="utf-8")
        return d

    def test_rejects_pass_only_function(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        d = self._output_dir(tmp_path)
        (d / "cli.py").write_text("def main():\n    pass\n", encoding="utf-8")
        with pytest.raises(ContractViolation, match="placeholder"):
            self._make_agent(tmp_path, tmp_state).contract().validate()

    def test_rejects_todo_comment(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        d = self._output_dir(tmp_path)
        (d / "app.py").write_text(
            "def run():\n    # TODO: implement\n    pass\n", encoding="utf-8"
        )
        with pytest.raises(ContractViolation, match="placeholder"):
            self._make_agent(tmp_path, tmp_state).contract().validate()

    def test_rejects_not_implemented_error(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        d = self._output_dir(tmp_path)
        (d / "models.py").write_text(
            "class Task:\n    def save(self):\n        raise NotImplementedError\n",
            encoding="utf-8",
        )
        with pytest.raises(ContractViolation, match="placeholder"):
            self._make_agent(tmp_path, tmp_state).contract().validate()

    def test_accepts_real_implementation(self, tmp_path: Path, tmp_state: PipelineState) -> None:
        d = self._output_dir(tmp_path)
        (d / "models.py").write_text(
            "class Task:\n    def __init__(self, title):\n        self.title = title\n        self.done = False\n\n    def complete(self):\n        self.done = True\n        return self\n",
            encoding="utf-8",
        )
        self._make_agent(tmp_path, tmp_state).contract().validate()  # must not raise

    def test_system_prompt_forbids_pass(self) -> None:
        from factory.agents.developer import SYSTEM_PROMPT
        assert "pass" in SYSTEM_PROMPT.lower() and "FORBIDDEN" in SYSTEM_PROMPT

    def test_system_prompt_forbids_todo(self) -> None:
        from factory.agents.developer import SYSTEM_PROMPT
        assert "TODO" in SYSTEM_PROMPT


# ─────────────────────────────────────────── Task 2: Tester trivial-assertion rejection

class TestTesterTrivialRejection:
    """TesterAgent must reject tests that only contain assert True / assert False."""

    def _write_test(self, tmp_path: Path, project: str, content: str) -> Path:
        test_dir = tmp_path / "output" / project / "tests"
        test_dir.mkdir(parents=True, exist_ok=True)
        f = test_dir / "test_acceptance.py"
        f.write_text(content, encoding="utf-8")
        return f

    def test_rejects_assert_true_only(self, tmp_path: Path) -> None:
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\ndef test_add():\n    assert True\n")
        with pytest.raises(ContractViolation, match="trivial"):
            _validate_has_real_tests(f)

    def test_rejects_assert_false_only(self, tmp_path: Path) -> None:
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\ndef test_broken():\n    assert False\n")
        with pytest.raises(ContractViolation, match="trivial"):
            _validate_has_real_tests(f)

    def test_rejects_no_app_import(self, tmp_path: Path) -> None:
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\ndef test_add():\n    assert 1 + 1 == 2\n")
        with pytest.raises(ContractViolation, match="import"):
            _validate_has_real_tests(f)

    def test_accepts_real_test_with_import(self, tmp_path: Path) -> None:
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\nfrom models import Task\n\n"
            "def test_task_complete():\n    t = Task('buy milk')\n    t.complete()\n    assert t.done is True\n")
        _validate_has_real_tests(f)  # must not raise

    def test_accepts_mixed_real_and_trivial(self, tmp_path: Path) -> None:
        """A file with at least one real test alongside trivial ones should pass."""
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\nfrom models import Task\n\n"
            "def test_trivial():\n    assert True\n\n"
            "def test_real():\n    t = Task('x')\n    assert t.title == 'x'\n")
        _validate_has_real_tests(f)  # must not raise

    def test_rejects_no_test_functions(self, tmp_path: Path) -> None:
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\n# no test functions here\n")
        with pytest.raises(ContractViolation, match="no test functions"):
            _validate_has_real_tests(f)

    def test_accepts_indented_import_inside_test_function(self, tmp_path: Path) -> None:
        """An import nested inside a test function body must be recognised as an app import."""
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\n"
            "def test_add_task():\n"
            "    from cli import add_task\n"
            "    result = add_task('Buy groceries')\n"
            "    assert result == 'Buy groceries'\n")
        _validate_has_real_tests(f)  # must not raise

    def test_rejects_file_importing_only_pytest(self, tmp_path: Path) -> None:
        """A file that imports only pytest (no app module) must be rejected."""
        from factory.agents.tester import _validate_has_real_tests
        f = self._write_test(tmp_path, "myapp",
            "import pytest\n\n"
            "def test_something():\n"
            "    assert 1 + 1 == 2\n")
        with pytest.raises(ContractViolation, match="import"):
            _validate_has_real_tests(f)


# ─────────────────────────────────────────── Task 3: Reviewer PASS/FAIL enforcement

class TestReviewerVerdictEnforcement:
    """ReviewerAgent must raise ReviewGap on FAIL and return normally on PASS."""

    def _write_review(self, tmp_path: Path, verdict_line: str) -> Path:
        docs = tmp_path / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        f = docs / "REVIEW.md"
        f.write_text(
            f"## Lint Results\nclean\n## Requirements Coverage\nok\n## Verdict\n{verdict_line}\n",
            encoding="utf-8",
        )
        return f

    def test_extract_verdict_pass(self, tmp_path: Path) -> None:
        from factory.agents.reviewer import _extract_verdict
        f = self._write_review(tmp_path, "PASS")
        assert _extract_verdict(f) == "PASS"

    def test_extract_verdict_fail(self, tmp_path: Path) -> None:
        from factory.agents.reviewer import _extract_verdict
        f = self._write_review(tmp_path, "FAIL: missing add_task function")
        assert _extract_verdict(f) == "FAIL"

    def test_extract_verdict_unknown(self, tmp_path: Path) -> None:
        from factory.agents.reviewer import _extract_verdict
        f = self._write_review(tmp_path, "NEEDS WORK")
        assert _extract_verdict(f) == "UNKNOWN"

    def test_reviewer_run_raises_review_gap_on_fail(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """ReviewerAgent.run() must raise ReviewGap when REVIEW.md contains FAIL."""
        from factory.agents.reviewer import ReviewerAgent
        from factory.contracts import ReviewGap
        from agent.llm import LLMResponse, ToolCall
        from unittest.mock import MagicMock

        output_dir = tmp_path / "output" / "myapp"
        output_dir.mkdir(parents=True, exist_ok=True)
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        fail_content = (
            "## Lint Results\nclean\n"
            "## Requirements Coverage\nmissing add_task\n"
            "## Verdict\nFAIL: missing add_task, missing delete_task\n"
        )

        def fake_chat(messages, tools=None, fallback_instructions=None):
            (docs_dir / "REVIEW.md").write_text(fail_content, encoding="utf-8")
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(name="finish", arguments={"summary": "done"})],
            )

        mock_llm = MagicMock()
        mock_llm.native_tools_supported = False
        mock_llm.chat = fake_chat

        agent = ReviewerAgent(tmp_state, config={
            "workspace": str(tmp_path), "project": "myapp", "llm": mock_llm,
        })
        with pytest.raises(ReviewGap) as exc_info:
            agent.run()
        assert "missing add_task" in exc_info.value.gaps

    def test_reviewer_run_returns_normally_on_pass(
        self, tmp_path: Path, tmp_state: PipelineState
    ) -> None:
        """ReviewerAgent.run() must return a string (not raise) when verdict is PASS."""
        from factory.agents.reviewer import ReviewerAgent
        from agent.llm import LLMResponse, ToolCall
        from unittest.mock import MagicMock

        output_dir = tmp_path / "output" / "myapp"
        output_dir.mkdir(parents=True, exist_ok=True)
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        pass_content = (
            "## Lint Results\nclean\n"
            "## Requirements Coverage\nall met\n"
            "## Verdict\nPASS\n"
        )

        def fake_chat(messages, tools=None, fallback_instructions=None):
            (docs_dir / "REVIEW.md").write_text(pass_content, encoding="utf-8")
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(name="finish", arguments={"summary": "done"})],
            )

        mock_llm = MagicMock()
        mock_llm.native_tools_supported = False
        mock_llm.chat = fake_chat

        agent = ReviewerAgent(tmp_state, config={
            "workspace": str(tmp_path), "project": "myapp", "llm": mock_llm,
        })
        result = agent.run()
        assert "PASS" in result


# ─────────────────────────────────────────── Task 4: Orchestrator review enforcement

class TestOrchestratorReviewEnforcement:
    """Orchestrator must enforce review loop-back and block documenter on FAIL."""

    def test_pass_review_allows_documenter(self, tmp_path: Path) -> None:
        """When review passes, documenter must run."""
        state = PipelineState(tmp_path / "state.json")
        doc_calls: list[int] = [0]

        def doc_fn(_s: PipelineState) -> str:
            doc_calls[0] += 1
            return "document done"

        configs = {
            **_stub_configs(tmp_path),
            "document": {"run_fn": doc_fn},
        }
        summary = Orchestrator(state, agent_configs=configs).run()
        assert summary["document"] == STATUS_DONE
        assert doc_calls[0] == 1

    def test_fail_review_blocks_documenter(self, tmp_path: Path) -> None:
        """When review always FAILs, documenter must NOT run."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        doc_calls: list[int] = [0]

        def review_fn(_s: PipelineState) -> str:
            from factory.contracts import ReviewGap
            raise ReviewGap(["missing feature"])

        def doc_fn(_s: PipelineState) -> str:
            doc_calls[0] += 1
            return "document done"

        configs = {
            **_stub_configs(tmp_path),
            "review": {"run_fn": review_fn},
            "document": {"run_fn": doc_fn},
        }
        with pytest.raises(PipelineError):
            Orchestrator(state, agent_configs=configs).run()
        assert doc_calls[0] == 0, "Documenter ran despite FAIL review"

    def test_fail_review_marks_pipeline_failed(self, tmp_path: Path) -> None:
        """After exhausting review loops, review stage status must be STATUS_FAILED."""
        state = PipelineState(tmp_path / "state.json")

        def review_fn(_s: PipelineState) -> str:
            from factory.contracts import ReviewGap
            raise ReviewGap(["gap"])

        configs = {**_stub_configs(tmp_path), "review": {"run_fn": review_fn}}
        with pytest.raises(PipelineError):
            Orchestrator(state, agent_configs=configs).run()
        assert state.get_stage("review")["status"] == STATUS_FAILED

    def test_repair_cycle_reruns_develop_test_debug_review(self, tmp_path: Path) -> None:
        """After a FAIL, develop/test/debug/review must all be re-run."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        calls: dict[str, int] = {"develop": 0, "test": 0, "debug": 0, "review": 0}

        def counting_fn(stage: str):
            def fn(_s: PipelineState) -> str:
                calls[stage] += 1
                if stage == "review":
                    from factory.contracts import ReviewGap
                    raise ReviewGap(["gap"])
                return f"{stage} done"
            return fn

        configs = {
            **_stub_configs(tmp_path),
            "develop": {"run_fn": counting_fn("develop")},
            "test": {"run_fn": counting_fn("test")},
            "debug": {"run_fn": counting_fn("debug")},
            "review": {"run_fn": counting_fn("review")},
        }
        with pytest.raises(PipelineError):
            Orchestrator(state, agent_configs=configs).run()

        assert calls["review"] == MAX_REVIEW_LOOPS
        assert calls["develop"] == MAX_REVIEW_LOOPS
        assert calls["test"] == MAX_REVIEW_LOOPS
        assert calls["debug"] == MAX_REVIEW_LOOPS

    def test_review_gaps_injected_into_develop_config(self, tmp_path: Path) -> None:
        """Gaps from FAIL verdict must appear in develop agent config on repair run."""
        from factory.orchestrator import MAX_REVIEW_LOOPS
        state = PipelineState(tmp_path / "state.json")
        gaps_received: list[list] = []

        def develop_fn(_s: PipelineState) -> str:
            gaps_received.append(
                list(orch.agent_configs.get("develop", {}).get("_review_gaps", []))
            )
            return "develop done"

        def review_fn(_s: PipelineState) -> str:
            from factory.contracts import ReviewGap
            raise ReviewGap(["missing_feature_x"])

        configs = {
            **_stub_configs(tmp_path),
            "develop": {"run_fn": develop_fn},
            "review": {"run_fn": review_fn},
        }
        orch = Orchestrator(state, agent_configs=configs)
        with pytest.raises(PipelineError):
            orch.run()

        # Second develop run must have received the gaps
        assert len(gaps_received) == MAX_REVIEW_LOOPS
        assert "missing_feature_x" in gaps_received[1]

    def test_repair_stages_reset_to_pending_before_rerun(self, tmp_path: Path) -> None:
        """After a FAIL, develop/test/debug/review must be reset to pending before re-run."""
        state = PipelineState(tmp_path / "state.json")
        statuses_at_develop: list[str] = []

        def develop_fn(_s: PipelineState) -> str:
            statuses_at_develop.append(state.get_stage("review")["status"])
            return "develop done"

        def review_fn(_s: PipelineState) -> str:
            from factory.contracts import ReviewGap
            raise ReviewGap(["gap"])

        configs = {
            **_stub_configs(tmp_path),
            "develop": {"run_fn": develop_fn},
            "review": {"run_fn": review_fn},
        }
        with pytest.raises(PipelineError):
            Orchestrator(state, agent_configs=configs).run()

        # On the second develop run, review must have been reset to pending
        assert statuses_at_develop[1] == STATUS_PENDING

    def test_successful_repair_allows_documenter(self, tmp_path: Path) -> None:
        """If review FAILs once but PASSes on repair, documenter must run."""
        state = PipelineState(tmp_path / "state.json")
        review_calls: list[int] = [0]
        doc_calls: list[int] = [0]

        def review_fn(_s: PipelineState) -> str:
            review_calls[0] += 1
            if review_calls[0] == 1:
                from factory.contracts import ReviewGap
                raise ReviewGap(["initial gap"])
            return "review passed"

        def doc_fn(_s: PipelineState) -> str:
            doc_calls[0] += 1
            return "document done"

        configs = {
            **_stub_configs(tmp_path),
            "review": {"run_fn": review_fn},
            "document": {"run_fn": doc_fn},
        }
        summary = Orchestrator(state, agent_configs=configs).run()
        assert summary["review"] == STATUS_DONE
        assert summary["document"] == STATUS_DONE
        assert doc_calls[0] == 1
