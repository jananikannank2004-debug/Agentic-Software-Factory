"""Coder agent implementing modular Python source files in the isolated workspace."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from app.core.agent_base import BaseAgent, StageExecutionError
from app.core.memory import RunMemory
from app.models.schemas import CoderOutput
from app.tools.file_tools import IGNORED_DIRS

_PLACEHOLDER_PATTERNS = [
    re.compile(r"#\s*(TODO|FIXME|implement|add logic|placeholder)", re.IGNORECASE),
    re.compile(r"^\s*pass\s*$", re.MULTILINE),
    re.compile(r"raise\s+NotImplementedError"),
]


def validate_generated_python_code(workspace: Path) -> list[str]:
    """Validate all generated app Python files for syntax, placeholders, and broken relative imports."""
    py_files = [
        p
        for p in sorted(workspace.rglob("*.py"))
        if not any(part in IGNORED_DIRS for part in p.relative_to(workspace).parts)
        and p.relative_to(workspace).parts[0] not in {"tests", "test"}
    ]
    app_files = [p for p in py_files if p.name != "__init__.py"]
    if not app_files:
        raise StageExecutionError("Coder produced no application Python modules.")

    created_rels: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(workspace).as_posix()
        text = py_file.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            raise StageExecutionError(f"Syntax error in {rel} (line {exc.lineno}): {exc.msg}") from exc

        # Reject top-level relative imports (`from .x import ...`) that break pytest/module runs
        if py_file.parent == workspace and py_file.name != "__init__.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level > 0:
                    raise StageExecutionError(
                        f"Invalid top-level relative import in {rel}: use direct imports (`from {node.module or 'module'} import ...`)."
                    )

        if py_file.name != "__init__.py" and any(p.search(text) for p in _PLACEHOLDER_PATTERNS):
            raise StageExecutionError(
                f"Placeholder stub detected in {rel} (`pass`, `TODO`, or `NotImplementedError`)."
            )
        created_rels.append(rel)

    return created_rels


class CoderAgent(BaseAgent[CoderOutput]):
    """Implements application code in the run workspace from requirements & design."""

    stage_name = "coder"
    prompt_file = "coder.md"
    allowed_tools = ("list_files", "read_file", "write_file", "patch_file", "run_shell")
    output_schema = CoderOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        req_text = memory.read_workspace_artifact("docs/REQUIREMENTS.md", max_chars=2500)
        design_text = memory.read_workspace_artifact("docs/DESIGN.md", max_chars=4500)
        design_out = memory.get_stage_output("architect")
        files_hint = ", ".join(design_out.get("file_structure", []))
        return (
            f"Project Name: {memory.project_name}\n"
            f"Idea: {memory.idea}\n"
            f"Design File Structure: {files_hint or '(see DESIGN.md)'}\n\n"
            f"## Requirements\n{req_text}\n\n"
            f"## Design\n{design_text}\n\n"
            "Write all Python application modules cleanly using short relative paths "
            "(include `__init__.py` and real working implementations without stubs/TODOs). "
            "Then return JSON matching CoderOutput."
        )

    async def post_process(self, output: CoderOutput, memory: RunMemory) -> CoderOutput:
        actual_files = validate_generated_python_code(memory.workspace)
        await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/", "tests/"))
        return output.model_copy(update={"files_created": actual_files})
