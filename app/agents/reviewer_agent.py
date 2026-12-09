"""Reviewer agent auditing code quality, requirements coverage, and lint results."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from pathlib import Path

from app.core.agent_base import BaseAgent
from app.core.memory import RunMemory
from app.models.schemas import ReviewerOutput
from app.tools.file_tools import IGNORED_DIRS


def run_static_checks(workspace: Path) -> str:
    """Run ruff/flake8 if available, else AST syntax verification across workspace."""
    for tool in ("ruff", "flake8"):
        exe = shutil.which(tool)
        if exe:
            cmd = [exe, "check", "."] if tool == "ruff" else [exe, "."]
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            out = (proc.stdout + proc.stderr).strip() or "No lint issues found."
            return f"[{tool}]\n{out}"

    py_files = [
        p
        for p in sorted(workspace.rglob("*.py"))
        if not any(part in IGNORED_DIRS for part in p.relative_to(workspace).parts)
    ]
    errors: list[str] = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:
            errors.append(f"{p.name}:{exc.lineno}: {exc.msg}")
    if errors:
        return "[ast]\n" + "\n".join(errors)
    return f"[ast] Verified {len(py_files)} Python file(s) using Python {sys.version.split()[0]}: 0 syntax errors."


class ReviewerAgent(BaseAgent[ReviewerOutput]):
    """Performs final review against requirements, test status, and lint findings."""

    stage_name = "reviewer"
    prompt_file = "reviewer.md"
    allowed_tools = ("list_files", "read_file", "write_file")
    output_schema = ReviewerOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        req_text = memory.read_workspace_artifact("docs/REQUIREMENTS.md", max_chars=2500)
        lint_out = run_static_checks(memory.workspace)
        test_info = memory.get_stage_output("debugger") or memory.get_stage_output("tester")
        return (
            f"Project: {memory.project_name}\n"
            f"Test Results: passed={test_info.get('passed', 0)}/{test_info.get('total', 0)}, "
            f"all_passed={test_info.get('all_passed', False)}\n"
            f"Static Lint Check:\n```\n{lint_out}\n```\n\n"
            f"## Requirements\n{req_text}\n\n"
            "Inspect source files if needed, write `docs/REVIEW.md`, and return JSON matching ReviewerOutput."
        )

    async def post_process(self, output: ReviewerOutput, memory: RunMemory) -> ReviewerOutput:
        test_info = memory.get_stage_output("debugger") or memory.get_stage_output("tester")
        if not test_info.get("all_passed", False) and output.verdict == "PASS":
            output = output.model_copy(
                update={
                    "verdict": "FAIL",
                    "gaps": [*output.gaps, "Tests have not passed cleanly."],
                }
            )

        content = memory.read_workspace_artifact(output.artifact_path, max_chars=50000)
        if not content:
            met = "\n".join(f"- {r}" for r in output.requirements_met) or "- Verified"
            gaps = "\n".join(f"- {g}" for g in output.gaps) or "- None"
            content = (
                f"# Code Review: {memory.project_name}\n\n"
                f"## Lint Results\n{output.lint_summary or run_static_checks(memory.workspace)}\n\n"
                f"## Requirements Coverage\n{met}\n\n"
                f"## Verdict\n{output.verdict}\n\n"
                f"### Gaps\n{gaps}\n"
            )
            await memory.save_artifact(
                self.stage_name,
                output.artifact_path,
                content,
                content_type="text/markdown",
                write_to_disk=True,
            )
        else:
            await memory.save_artifact(
                self.stage_name,
                output.artifact_path,
                content,
                content_type="text/markdown",
                write_to_disk=False,
            )
        return output
