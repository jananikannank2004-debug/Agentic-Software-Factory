"""Debugger agent: runs tests -> reads failures -> patches code -> re-runs up to N loops."""

from __future__ import annotations

import logging

from app.core.agent_base import BaseAgent, StageExecutionError
from app.core.memory import RunMemory
from app.models.schemas import DebuggerOutput
from app.tools import test_runner
from app.tools.file_tools import format_workspace_code_context

logger = logging.getLogger(__name__)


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
            f"Idea: {memory.idea}\n"
            "Inspect failing tests vs the idea and fix the faulty code or faulty test, then verify with `run_pytest`."
        )

    async def run(self, memory: RunMemory, extra_context: str = "") -> DebuggerOutput:
        """Run tests, and if failing, invoke bounded repair iterations until tests pass."""
        test_files = test_runner.discover_workspace_tests(memory.workspace)
        if not test_files:
            out = DebuggerOutput(
                summary="Debugger skipped — no test files found.",
                status="done_with_warnings",
                loops_used=0,
                all_passed=False,
            )
            memory.record_stage_output(self.stage_name, out.model_dump())
            await self.events.emit(
                memory.run_id,
                self.stage_name,
                "finished",
                status=out.status,
                summary=out.summary,
            )
            return out

        initial = await test_runner.run_pytest(memory.workspace)
        if initial.all_passed:
            out = DebuggerOutput(
                summary=f"Debugger skipped — all {initial.total} tests already passing.",
                status="done",
                loops_used=0,
                passed=initial.passed,
                failed=initial.failed,
                errors=initial.errors,
                total=initial.total,
                all_passed=True,
                output=initial.output,
            )
            memory.record_stage_output(self.stage_name, out.model_dump())
            await self.events.emit(
                memory.run_id,
                self.stage_name,
                "finished",
                status=out.status,
                summary=out.summary,
            )
            return out

        latest = initial
        modified_files: set[str] = set()

        for loop_idx in range(1, self.max_debug_loops + 1):
            code_context = format_workspace_code_context(memory.workspace, max_total_chars=7000)
            loop_context = (
                f"Debug Loop {loop_idx}/{self.max_debug_loops}\n"
                f"Idea: {memory.idea}\n"
                f"Current Test Status: {latest.rate_str} passed (exit_code={latest.exit_code})\n"
                f"Pytest Failure Output:\n```\n{latest.output}\n```\n\n"
                f"## Current Workspace Files (edit ONLY these existing paths; NEVER invent new package folders)\n"
                f"{code_context}\n\n"
                "If a test fails, decide whether the test or the code is wrong. Compare the expected value "
                "against the idea. If the test expectation is wrong, fix the TEST, not the code. "
                "Apply a targeted fix with `patch_file` or `write_file` on the exact file paths listed above, "
                "run `run_pytest` to confirm, and return JSON matching DebuggerOutput."
            )
            try:
                llm_out = await super().run(memory, extra_context=loop_context)
                modified_files.update(llm_out.files_modified)
            except StageExecutionError as exc:
                logger.warning("Debugger loop %d/%d hit stage error: %s", loop_idx, self.max_debug_loops, exc)

            latest = await test_runner.run_pytest(memory.workspace)
            # Keep stage output synced to the authoritative latest pytest counts rather than raw LLM claims.
            live_out = DebuggerOutput(
                summary=(
                    f"Resolved failures in {loop_idx} loop(s): {latest.rate_str} passing."
                    if latest.all_passed
                    else f"Debug loop {loop_idx}/{self.max_debug_loops}: {latest.rate_str} passing."
                ),
                status="done" if latest.all_passed else "running",
                loops_used=loop_idx,
                files_modified=sorted(modified_files),
                passed=latest.passed,
                failed=latest.failed,
                errors=latest.errors,
                total=latest.total,
                all_passed=latest.all_passed,
                output=latest.output,
            )
            memory.record_stage_output(self.stage_name, live_out.model_dump())

            if latest.all_passed:
                await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/",))
                await self.events.emit(
                    memory.run_id,
                    self.stage_name,
                    "output",
                    output=live_out.model_dump(),
                )
                await self.events.emit(
                    memory.run_id,
                    self.stage_name,
                    "finished",
                    status="done",
                    summary=live_out.summary,
                )
                return live_out

        # Persist final failing report honestly and complete with warnings instead of failing the run.
        await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/",))
        report_md = (
            f"# Debug Report (Completed with Warnings)\n\n"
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
        warn_out = DebuggerOutput(
            summary=f"Debugger exhausted {self.max_debug_loops} loop(s) with failing tests ({latest.rate_str} passed).",
            status="done_with_warnings",
            loops_used=self.max_debug_loops,
            files_modified=sorted(modified_files),
            passed=latest.passed,
            failed=latest.failed,
            errors=latest.errors,
            total=latest.total,
            all_passed=False,
            output=latest.output,
        )
        memory.record_stage_output(self.stage_name, warn_out.model_dump())
        await self.events.emit(
            memory.run_id,
            self.stage_name,
            "output",
            output=warn_out.model_dump(),
        )
        await self.events.emit(
            memory.run_id,
            self.stage_name,
            "finished",
            status="done_with_warnings",
            summary=warn_out.summary,
        )
        return warn_out
