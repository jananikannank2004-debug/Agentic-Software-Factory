"""Debugger agent: runs tests -> reads failures -> patches code -> re-runs up to N loops."""

from __future__ import annotations

from app.core.agent_base import BaseAgent, StageExecutionError
from app.core.memory import RunMemory
from app.models.schemas import DebuggerOutput
from app.tools import test_runner


class DebuggerAgent(BaseAgent[DebuggerOutput]):
    """Iteratively repairs failing tests inside the isolated workspace."""

    stage_name = "debugger"
    prompt_file = "debugger.md"
    allowed_tools = ("list_files", "read_file", "write_file", "patch_file", "run_pytest", "run_shell")
    output_schema = DebuggerOutput

    def __init__(self, *args, max_debug_loops: int = 5, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.max_debug_loops = max(1, max_debug_loops)

    async def build_task_prompt(self, memory: RunMemory) -> str:
        # Context injected per-iteration by run() below
        return (
            f"Project: {memory.project_name}\n"
            "Fix failing tests in application source files and verify with `run_pytest`."
        )

    async def run(self, memory: RunMemory, extra_context: str = "") -> DebuggerOutput:
        """Run tests, and if failing, invoke bounded repair iterations until tests pass."""
        test_files = test_runner.discover_workspace_tests(memory.workspace)
        if not test_files:
            out = DebuggerOutput(
                summary="Debugger skipped — no test files found.",
                loops_used=0,
                all_passed=False,
            )
            memory.record_stage_output(self.stage_name, out.model_dump())
            return out

        initial = await test_runner.run_pytest(memory.workspace)
        if initial.all_passed:
            out = DebuggerOutput(
                summary=f"Debugger skipped — all {initial.total} tests already passing.",
                loops_used=0,
                passed=initial.passed,
                failed=initial.failed,
                errors=initial.errors,
                total=initial.total,
                all_passed=True,
                output=initial.output,
            )
            memory.record_stage_output(self.stage_name, out.model_dump())
            await self.events.emit(memory.run_id, self.stage_name, "finished", summary=out.summary)
            return out

        latest = initial
        modified_files: set[str] = set()

        for loop_idx in range(1, self.max_debug_loops + 1):
            loop_context = (
                f"Debug Loop {loop_idx}/{self.max_debug_loops}\n"
                f"Current Test Status: {latest.rate_str} passed (exit_code={latest.exit_code})\n"
                f"Pytest Failure Output:\n```\n{latest.output}\n```\n"
                "Inspect the failing code/traceback, fix the root cause in source files, "
                "re-run `run_pytest`, and return JSON matching DebuggerOutput."
            )
            llm_out = await super().run(memory, extra_context=loop_context)
            modified_files.update(llm_out.files_modified)

            latest = await test_runner.run_pytest(memory.workspace)
            if latest.all_passed:
                await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/",))
                final_out = DebuggerOutput(
                    summary=f"Resolved failures in {loop_idx} loop(s): {latest.rate_str} passing.",
                    loops_used=loop_idx,
                    files_modified=sorted(modified_files),
                    passed=latest.passed,
                    failed=latest.failed,
                    errors=latest.errors,
                    total=latest.total,
                    all_passed=True,
                    output=latest.output,
                )
                memory.record_stage_output(self.stage_name, final_out.model_dump())
                return final_out

        # Persist final failing report honestly and fail the stage
        report_md = (
            f"# Debug Report (Unresolved)\n\n"
            f"- Loops Used: {self.max_debug_loops}\n"
            f"- Final Result: {latest.passed}/{latest.total} passed, {latest.failed} failed, {latest.errors} errors\n\n"
            f"## Pytest Output\n```\n{latest.output}\n```\n"
        )
        await memory.save_artifact(
            self.stage_name,
            "docs/TEST_REPORT.md",
            report_md,
            content_type="text/markdown",
            write_to_disk=True,
        )
        raise StageExecutionError(
            f"Debugger exhausted {self.max_debug_loops} loops with failing tests ({latest.rate_str} passed)."
        )
