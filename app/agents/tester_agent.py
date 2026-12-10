"""Tester agent generating real pytest suites and running them inside the workspace."""

from __future__ import annotations

import ast
from pathlib import Path

from app.core.agent_base import BaseAgent, StageExecutionError
from app.core.memory import RunMemory
from app.models.schemas import TesterOutput
from app.tools import test_runner
from app.tools.file_tools import format_workspace_code_context


def _collect_test_functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def _visit(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                found.append(node)
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                _visit(node.body)

    if isinstance(tree, ast.Module):
        _visit(tree.body)
    return found


def _has_real_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert) and not isinstance(node.test, ast.Constant):
            return True
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                ctx = item.context_expr
                if isinstance(ctx, ast.Call):
                    func = ctx.func
                    if (isinstance(func, ast.Attribute) and func.attr in {"raises", "warns"}) or (
                        isinstance(func, ast.Name) and func.id == "raises"
                    ):
                        return True
    return False


def validate_test_files(test_files: list[Path]) -> None:
    """Reject empty, syntactically invalid, trivial (`assert True`), or app-disconnected tests."""
    if not test_files:
        raise StageExecutionError("No pytest files found in workspace after Tester stage.")

    for tf in test_files:
        content = tf.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(content)
        except SyntaxError as exc:
            raise StageExecutionError(f"Syntax error in test file {tf.name}: {exc}") from exc

        fns = _collect_test_functions(tree)
        if not fns:
            raise StageExecutionError(f"Test file {tf.name} has no `test_*` functions.")
        if not any(_has_real_assertion(fn) for fn in fns):
            raise StageExecutionError(f"Test file {tf.name} contains only trivial assertions.")

        app_imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and (
                (isinstance(node, ast.Import) and any(a.name != "pytest" for a in node.names))
                or (isinstance(node, ast.ImportFrom) and node.module != "pytest")
            )
        ]
        if not app_imports:
            raise StageExecutionError(f"Test file {tf.name} does not import any application module.")


class TesterAgent(BaseAgent[TesterOutput]):
    """Writes pytest acceptance/unit tests and executes them against workspace code."""

    stage_name = "tester"
    prompt_file = "tester.md"
    allowed_tools = ("list_files", "read_file", "write_file", "patch_file", "run_pytest")
    output_schema = TesterOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        req_text = memory.read_workspace_artifact("docs/REQUIREMENTS.md", max_chars=2500)
        coder_out = memory.get_stage_output("coder")
        files_created = ", ".join(coder_out.get("files_created", [])) or "(see code below)"
        code_context = format_workspace_code_context(memory.workspace, max_total_chars=6000)
        return (
            f"Project Name: {memory.project_name}\n"
            f"Implemented Files: {files_created}\n\n"
            f"## Requirements & Acceptance Criteria\n{req_text}\n\n"
            f"## Exact Implemented Workspace Files\n{code_context}\n\n"
            "Write or fix `tests/test_acceptance.py` so every imported module, class, and argument "
            "matches the exact files above (never invent packages that do not exist). "
            "Run `run_pytest` and return JSON matching TesterOutput with exact test counts."
        )

    async def post_process(self, output: TesterOutput, memory: RunMemory) -> TesterOutput:
        test_files = test_runner.discover_workspace_tests(memory.workspace)
        validate_test_files(test_files)

        # Always run authoritative pytest rather than trusting self-reported LLM counts.
        res = await test_runner.run_pytest(memory.workspace)
        if res.no_tests_collected or res.total == 0:
            raise StageExecutionError(f"Pytest collected 0 tests ({res.test_files}):\n{res.output}")

        # Catch broken imports / undefined names in the test file itself during Tester stage
        # so Tester fixes test imports rather than dumping test typos onto Debugger.
        if res.has_collection_error or ("NameError" in res.output and "tests/" in res.output.replace("\\", "/")):
            raise StageExecutionError(
                f"Test file failed collection or has missing imports (`NameError`/`ImportError`). "
                f"Fix imports in {', '.join(res.test_files)} to match the workspace modules:\n{res.output[:1500]}"
            )

        await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/",))
        report_md = (
            f"# Test Report\n\n"
            f"- Test Files: {', '.join(res.test_files)}\n"
            f"- Exit Code: {res.exit_code}\n"
            f"- Passed: {res.passed}/{res.total}\n"
            f"- Failed: {res.failed}\n"
            f"- Errors: {res.errors}\n\n"
            f"## Pytest Output\n```\n{res.output}\n```\n"
        )
        await memory.save_artifact(
            self.stage_name,
            "docs/TEST_REPORT.md",
            report_md,
            content_type="text/markdown",
            write_to_disk=True,
        )
        return TesterOutput(
            summary=f"Executed {res.total} test(s): {res.passed} passed, {res.failed} failed, {res.errors} errors.",
            test_files=res.test_files,
            passed=res.passed,
            failed=res.failed,
            errors=res.errors,
            total=res.total,
            all_passed=res.all_passed,
            output=res.output,
        )
