"""Coder agent implementing modular Python source files in the isolated workspace."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from app.core.agent_base import BaseAgent, StageExecutionError
from app.core.memory import RunMemory
from app.models.schemas import CoderOutput
from app.tools.file_tools import IGNORED_DIRS

_COMMENT_PLACEHOLDER_RE = re.compile(
    r"#\s*(TODO|FIXME|implement|add logic|placeholder)", re.IGNORECASE
)


def _is_not_implemented_raise(node: ast.Raise) -> bool:
    """Return True if an `ast.Raise` explicitly raises `NotImplementedError`."""
    exc = node.exc
    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
        return True
    if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
        return True
    return False


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Return True when a function/class body contains only a docstring and `pass` or `...`."""
    stmts = body
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if len(stmts) != 1:
        return False
    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis:
        return True
    return False


def _is_exception_subclass(node: ast.ClassDef) -> bool:
    """Allow idiomatic `class CustomError(Exception): pass` definitions."""
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id.endswith(("Exception", "Error")):
            return True
        if isinstance(base, ast.Attribute) and base.attr.endswith(("Exception", "Error")):
            return True
    return False


def _find_placeholder_issue(text: str, tree: ast.AST, rel: str) -> str | None:
    """Detect stub functions/classes, `raise NotImplementedError`, or TODO comments."""
    if _COMMENT_PLACEHOLDER_RE.search(text):
        return f"Placeholder stub detected in {rel} (`pass`, `TODO`, or `NotImplementedError`)."
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and _is_not_implemented_raise(node):
            return f"Placeholder stub detected in {rel} (`pass`, `TODO`, or `NotImplementedError`)."
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_stub_body(node.body):
            return f"Placeholder stub detected in {rel} (`pass`, `TODO`, or `NotImplementedError`)."
        if isinstance(node, ast.ClassDef) and not _is_exception_subclass(node) and _is_stub_body(node.body):
            return f"Placeholder stub detected in {rel} (`pass`, `TODO`, or `NotImplementedError`)."
    return None


def _collect_exported_and_bound_names(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Return (top_level_exports, locally_bound_names, referenced_load_names)."""
    exports: set[str] = set()
    bound: set[str] = set()
    loaded: set[str] = set()

    if isinstance(tree, ast.Module):
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                exports.add(node.name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ):
                    bound.add(arg.arg)
                if node.args.vararg:
                    bound.add(node.args.vararg.arg)
                if node.args.kwarg:
                    bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
    return exports, bound, loaded


def validate_generated_python_code(workspace: Path) -> list[str]:
    """Validate generated app Python files for syntax, placeholders, imports, and missing sibling imports."""
    py_files = [
        p
        for p in sorted(workspace.rglob("*.py"))
        if not any(part in IGNORED_DIRS for part in p.relative_to(workspace).parts)
        and p.relative_to(workspace).parts[0] not in {"tests", "test"}
    ]
    app_files = [p for p in py_files if p.name != "__init__.py"]
    if not app_files:
        raise StageExecutionError("Coder produced no application Python modules.")

    parsed: list[tuple[Path, str, str, ast.AST]] = []
    exports_by_stem: dict[str, set[str]] = {}
    symbol_to_module: dict[str, str] = {}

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

        if py_file.name != "__init__.py":
            placeholder_err = _find_placeholder_issue(text, tree, rel)
            if placeholder_err:
                raise StageExecutionError(placeholder_err)

        exports, _, _ = _collect_exported_and_bound_names(tree)
        if py_file.name != "__init__.py":
            exports_by_stem[py_file.stem] = exports
            for sym in exports:
                symbol_to_module.setdefault(sym, py_file.stem)
        parsed.append((py_file, rel, text, tree))

    # Catch missing cross-module imports (e.g. cli.py using `Expense` without `from models import Expense`)
    for py_file, rel, _, tree in parsed:
        if py_file.name == "__init__.py":
            continue
        _, bound, loaded = _collect_exported_and_bound_names(tree)
        for name in sorted(loaded):
            if name in bound or name not in symbol_to_module:
                continue
            owner = symbol_to_module[name]
            if owner != py_file.stem:
                raise StageExecutionError(
                    f"Missing import in {rel}: '{name}' is defined in '{owner}.py' "
                    f"but not imported. Add `from {owner} import {name}`."
                )

    return [rel for _, rel, _, _ in parsed]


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
        file_list = [str(f) for f in design_out.get("file_structure", []) if str(f).endswith(".py") and not str(f).startswith(("tests/", "test/"))]
        checklist = "\n".join(f"  {i}. {f}" for i, f in enumerate(file_list, start=1)) or "  - __init__.py, cli.py (and supporting modules)"
        return (
            f"Project Name: {memory.project_name}\n"
            f"Idea: {memory.idea}\n\n"
            f"Required Python Files to Create via write_file:\n{checklist}\n\n"
            f"## Requirements\n{req_text}\n\n"
            f"## Design\n{design_text}\n\n"
            "Call `write_file` for EVERY application module listed above (beyond `__init__.py`) "
            "with real, complete working Python code on your VERY FIRST write (never write `pass`, "
            "`raise NotImplementedError`, or TODO skeleton methods). If a file has errors or stubs, "
            "rewrite the whole file cleanly using `write_file`. "
            "Make sure every cross-module class or function used in a file is explicitly imported "
            "(for example, `from models import ...`). Do NOT write `tests/` in this stage. "
            "Do NOT return the final CoderOutput JSON until all application `.py` files are complete."
        )

    async def post_process(self, output: CoderOutput, memory: RunMemory) -> CoderOutput:
        actual_files = validate_generated_python_code(memory.workspace)
        design_out = memory.get_stage_output("architect")
        expected_py = [
            str(f)
            for f in design_out.get("file_structure", [])
            if str(f).endswith(".py")
            and not str(f).startswith(("tests/", "test/"))
            and Path(str(f)).name != "__init__.py"
        ]
        missing = [f for f in expected_py if not (memory.workspace / f).exists()]
        if missing:
            raise StageExecutionError(
                f"Missing required design file(s) on disk: {missing}. "
                "Do not claim files exist unless you called write_file to create them."
            )
        await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/", "tests/"))
        return output.model_copy(update={"files_created": actual_files})
