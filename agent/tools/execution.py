"""Shell and test execution tools with sandboxing, confirmation, and timeouts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from agent.safety import evaluate_shell_command, truncate_output
from agent.tools.base import Tool, ToolContext
from agent.tools.filesystem import IGNORED_DIRS


def _is_test_file(path: Path) -> bool:
    return path.is_file() and path.suffix == ".py" and (
        path.name.startswith("test_") or path.name.endswith("_test.py")
    )


def _find_independent_subprojects(project_dir: Path) -> set[Path]:
    """Identify child directories that are standalone projects with their own tests.

    Why: If the user launches CodeForge in a shared parent directory containing
    multiple projects (e.g. demo_calc/, my_workspace/), running pytest across the
    root would fail on unrelated projects or cause import-file mismatches.
    """
    standard_layout_dirs = {"test", "tests", "src", "app", "lib"}
    subprojects: set[Path] = set()
    if not project_dir.exists():
        return subprojects

    for child in project_dir.iterdir():
        if not child.is_dir() or child.name in IGNORED_DIRS or child.name in standard_layout_dirs:
            continue
        for candidate in child.rglob("*.py"):
            rel_parts = candidate.relative_to(child).parts
            if any(part in IGNORED_DIRS for part in rel_parts):
                continue
            if _is_test_file(candidate):
                subprojects.add(child.resolve())
                break
    return subprojects


def discover_target_test_files(
    project_dir: Path,
    workspace: Path,
    modified_files: set[Path] | None = None,
) -> list[Path]:
    """Discover pytest files scoped strictly to the target project directory."""
    target_root = project_dir.resolve()
    workspace_root = workspace.resolve()
    if not target_root.exists():
        return []

    # When an explicit target project_dir is configured inside workspace, collect all its tests.
    if target_root != workspace_root:
        found = [
            p for p in target_root.rglob("*.py")
            if not any(part in IGNORED_DIRS for part in p.relative_to(target_root).parts)
            and _is_test_file(p)
        ]
        return sorted(found)

    independent_subs = _find_independent_subprojects(target_root)
    modified = {p.resolve() for p in (modified_files or set()) if p.exists()}

    if modified:
        touched_subs = {
            sub for sub in independent_subs
            if any(m.is_relative_to(sub) for m in modified)
        }
        if touched_subs:
            found: list[Path] = []
            for sub in sorted(touched_subs):
                found.extend(
                    p for p in sub.rglob("*.py")
                    if not any(part in IGNORED_DIRS for part in p.relative_to(sub).parts)
                    and _is_test_file(p)
                )
            return sorted(set(found))

        # If all modified files live directly in the root, scope pytest to root test files
        # so unrelated subdirectories (e.g., tests/ or sibling demos) are never collected.
        if all(m.parent == target_root for m in modified):
            return sorted(p for p in target_root.iterdir() if _is_test_file(p))

    # Default scoped discovery: exclude unrelated independent subprojects.
    found = []
    for candidate in target_root.rglob("*.py"):
        rel_parts = candidate.relative_to(target_root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if any(candidate.resolve().is_relative_to(sub) for sub in independent_subs):
            continue
        if _is_test_file(candidate):
            found.append(candidate)
    return sorted(found)


def build_pytest_args(project_dir: Path, test_files: list[Path]) -> list[str]:
    """Build a target-scoped pytest argv using importlib mode to avoid cache mismatches."""
    rel_tests = [p.relative_to(project_dir).as_posix() for p in test_files]
    return [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--import-mode=importlib",
        "--rootdir",
        str(project_dir),
        *rel_tests,
    ]


def _run_subprocess(
    command: str | list[str],
    ctx: ToolContext,
    shell: bool = True,
) -> tuple[int, str]:
    """Execute a command inside the target project directory with a hard timeout."""
    run_cwd = (ctx.project_dir or ctx.workspace).resolve()
    completed = subprocess.run(
        command,
        shell=shell,
        cwd=str(run_cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=ctx.config.shell_timeout,
    )
    parts: list[str] = []
    if completed.stdout.strip():
        parts.append(f"STDOUT:\n{completed.stdout.rstrip()}")
    if completed.stderr.strip():
        parts.append(f"STDERR:\n{completed.stderr.rstrip()}")
    combined = "\n\n".join(parts) if parts else "(no output)"
    return completed.returncode, truncate_output(combined, ctx.config.max_output_chars)


def _run_shell(args: dict[str, Any], ctx: ToolContext) -> str:
    command = str(args["command"])
    decision, reason = evaluate_shell_command(command)

    if decision == "deny":
        return f"ERROR: Command refused by safety policy. {reason}"

    if decision == "confirm" and not ctx.config.auto_approve:
        if ctx.confirm_fn is None:
            return (
                f"ERROR: Command requires user confirmation ({reason}), "
                "but no interactive confirmation handler is available."
            )
        approved = ctx.confirm_fn(command, reason)
        if not approved:
            return f"ERROR: User declined to run command: {command}"

    try:
        code, output = _run_subprocess(command, ctx, shell=True)
    except subprocess.TimeoutExpired:
        return f"ERROR: Command timed out after {ctx.config.shell_timeout}s: {command}"

    status = "OK" if code == 0 else "FAILED"
    return f"{status} (exit code {code})\n{output}"


def _run_tests(args: dict[str, Any], ctx: ToolContext) -> str:
    target_dir = (ctx.project_dir or ctx.workspace).resolve()
    raw_cmd = args.get("command")

    if raw_cmd:
        command_str = str(raw_cmd)
        decision, reason = evaluate_shell_command(command_str)
        if decision == "deny":
            return f"ERROR: Test command refused by safety policy. {reason}"
        if decision == "confirm" and not ctx.config.auto_approve:
            if ctx.confirm_fn is None or not ctx.confirm_fn(command_str, reason):
                return f"ERROR: User declined to run test command: {command_str}"
        cmd_arg: str | list[str] = command_str
        use_shell = True
        display_cmd = command_str
    else:
        target_tests = discover_target_test_files(
            project_dir=target_dir,
            workspace=ctx.workspace,
            modified_files=ctx.modified_files,
        )
        if not target_tests:
            return f"NO TESTS FOUND in target project directory '{target_dir}'."
        cmd_arg = build_pytest_args(target_dir, target_tests)
        use_shell = False
        display_cmd = " ".join(cmd_arg)

    try:
        code, output = _run_subprocess(cmd_arg, ctx, shell=use_shell)
    except subprocess.TimeoutExpired:
        ctx.last_verification = {"passed": False, "command": display_cmd, "output": "Timeout"}
        return f"TESTS FAILED (timeout after {ctx.config.shell_timeout}s): {display_cmd}"

    passed = code == 0
    ctx.last_verification = {"passed": passed, "command": display_cmd, "exit_code": code, "output": output}
    if passed:
        ctx.modified_files.clear()
        return f"TESTS PASSED (exit code 0)\n{output}"
    return f"TESTS FAILED (exit code {code})\n{output}"


def get_execution_tools() -> list[Tool]:
    """Return shell and test-runner tools."""
    return [
        Tool(
            name="run_shell",
            description="Run a shell command in the target project directory (subject to safety policy and timeout).",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
            handler=_run_shell,
        ),
        Tool(
            name="run_tests",
            description="Run pytest scoped to the target project directory only.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Optional custom test command."},
                },
                "required": [],
            },
            handler=_run_tests,
        ),
    ]
