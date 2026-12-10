"""Async workspace-scoped pytest runner returning structured test results."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from app.tools.file_tools import IGNORED_DIRS, resolve_sandbox_path, truncate_text

_SUMMARY_LINE_RE = re.compile(
    r"^=+.*\b(?:passed|failed|errors?|skipped|xfailed|xpassed|no tests ran)\b.*=+$",
    re.MULTILINE | re.IGNORECASE,
)


@dataclass
class TestRunResult:
    """Structured outcome of executing pytest on a project workspace."""

    exit_code: int
    passed: int
    failed: int
    errors: int
    skipped: int
    total: int
    all_passed: bool
    has_collection_error: bool
    no_tests_collected: bool
    output: str
    test_files: list[str] = field(default_factory=list)

    @property
    def rate_str(self) -> str:
        return f"{self.passed}/{self.total}" if self.total else "0/0"


def purge_workspace_pycache(workspace: Path) -> None:
    """Remove any `__pycache__` folders strictly inside `workspace` before test execution.

    Why: Python bytecode cache keys only on whole-second mtime and file size, so
    same-size debugger edits (e.g. `a - b` -> `a + b`) within one second can
    otherwise execute stale `.pyc` bytecode.
    """
    ws_root = Path(workspace).resolve()
    if not ws_root.exists():
        return
    for cache_dir in sorted(ws_root.rglob("__pycache__"), reverse=True):
        if not cache_dir.is_dir():
            continue
        # Preserve sandbox boundary even with symlinks inside workspace
        resolved = cache_dir.resolve()
        if resolved.is_relative_to(ws_root):
            shutil.rmtree(resolved, ignore_errors=True)


def discover_workspace_tests(workspace: Path) -> list[Path]:
    """Discover all `test_*.py` / `*_test.py` files strictly inside `workspace`."""
    root = Path(workspace).resolve()
    if not root.exists():
        return []

    found: list[Path] = []
    for p in root.rglob("*.py"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            found.append(p.resolve())
    return sorted(found)


def _parse_pytest_counts(output: str, exit_code: int) -> tuple[int, int, int, int, bool, bool]:
    summary_matches = _SUMMARY_LINE_RE.findall(output)
    summary_text = "\n".join(summary_matches) if summary_matches else output

    passed = sum(int(m) for m in re.findall(r"(\d+)\s+passed\b", summary_text))
    failed = sum(int(m) for m in re.findall(r"(\d+)\s+failed\b", summary_text))
    errors = sum(int(m) for m in re.findall(r"(\d+)\s+errors?\b", summary_text))
    skipped = sum(int(m) for m in re.findall(r"(\d+)\s+skipped\b", summary_text))

    executed = passed + failed + errors
    lower = output.lower()
    # Exit code 2 or "ERROR collecting" indicates pytest could not collect/import a test module;
    # exit code 1 with `errors > 0` after collection (e.g. fixture TypeError) is a test/setup failure for Debugger.
    has_collection_error = (exit_code == 2) or ("error collecting" in lower)
    no_tests_collected = (
        exit_code == 5
        or (
            executed == 0
            and not has_collection_error
            and ("no tests ran" in lower or "collected 0 items" in lower)
        )
    )
    return passed, failed, errors, skipped, has_collection_error, no_tests_collected


async def run_pytest(
    workspace: Path,
    test_paths: list[str] | None = None,
    timeout: int = 45,
    max_output_chars: int = 12000,
) -> TestRunResult:
    """Run pytest scoped to `workspace` and return parsed counts + output.

    Why: Using `--import-mode=importlib` and `--rootdir <workspace>` guarantees
    pytest tests import modules from the generated workspace rather than leaking
    into Agentic Software Factory's own source/tests directories.
    """
    ws_root = Path(workspace).resolve()
    if test_paths:
        targets = [resolve_sandbox_path(ws_root, p) for p in test_paths]
        targets = [p for p in targets if p.exists()]
    else:
        targets = discover_workspace_tests(ws_root)

    rel_tests = [p.relative_to(ws_root).as_posix() for p in targets]
    if not targets:
        return TestRunResult(
            exit_code=5,
            passed=0,
            failed=0,
            errors=0,
            skipped=0,
            total=0,
            all_passed=False,
            has_collection_error=False,
            no_tests_collected=True,
            output="No test files discovered in workspace.",
            test_files=[],
        )

    purge_workspace_pycache(ws_root)

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-v",
        "--tb=short",
        "--no-header",
        "-p",
        "no:cacheprovider",
        "--import-mode=importlib",
        "--rootdir",
        str(ws_root),
        *rel_tests,
    ]
    child_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ws_root),
        env=child_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return TestRunResult(
            exit_code=124,
            passed=0,
            failed=1,
            errors=0,
            skipped=0,
            total=1,
            all_passed=False,
            has_collection_error=False,
            no_tests_collected=False,
            output=f"Pytest timed out after {timeout}s.",
            test_files=rel_tests,
        )

    combined = (
        stdout_b.decode("utf-8", errors="replace")
        + "\n"
        + stderr_b.decode("utf-8", errors="replace")
    ).strip()
    output = truncate_text(combined, max_output_chars)
    exit_code = int(proc.returncode or 0)
    passed, failed, errors, skipped, has_collection_error, no_tests_collected = _parse_pytest_counts(
        combined, exit_code
    )
    total = passed + failed + errors
    all_passed = (
        exit_code == 0
        and passed > 0
        and failed == 0
        and errors == 0
        and not has_collection_error
        and not no_tests_collected
    )
    return TestRunResult(
        exit_code=exit_code,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        total=total,
        all_passed=all_passed,
        has_collection_error=has_collection_error,
        no_tests_collected=no_tests_collected,
        output=output,
        test_files=rel_tests,
    )
