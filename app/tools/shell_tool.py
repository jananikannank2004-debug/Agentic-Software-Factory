"""Allowlisted, workspace-sandboxed async shell execution tool."""

from __future__ import annotations

import asyncio
import shlex
import sys
from pathlib import Path

from app.tools.file_tools import resolve_sandbox_path, truncate_text

# Explicit allowlist of permitted binaries (no arbitrary shell commands).
# Why: Allowlisting + `shell=False` (`create_subprocess_exec`) eliminates shell
# injection (`;`, `&&`, `|`, `$(...)`, redirection) while still supporting dev checks.
ALLOWED_BINARIES: frozenset[str] = frozenset({
    "python",
    "python3",
    "pytest",
    "ruff",
    "flake8",
    "ls",
    "dir",
    "pwd",
    "cat",
    "head",
    "tail",
    "echo",
    "find",
})

_DISALLOWED_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")
_FORBIDDEN_FIND_FLAGS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})


class ShellSecurityError(PermissionError):
    """Raised when a command violates the allowlist or escapes the workspace."""


def validate_shell_command(command: str, workspace: Path) -> list[str]:
    """Parse and validate a shell command against the allowlist and sandbox rules."""
    stripped = (command or "").strip()
    if not stripped:
        raise ShellSecurityError("Empty command is not allowed.")

    for token in _DISALLOWED_SHELL_TOKENS:
        if token in stripped:
            raise ShellSecurityError(f"Shell chaining/redirection token '{token}' is not permitted.")

    try:
        raw_argv = shlex.split(stripped, posix=False)
        argv = [
            a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a
            for a in raw_argv
        ]
    except ValueError as exc:
        raise ShellSecurityError(f"Invalid command syntax: {exc}") from exc

    if not argv:
        raise ShellSecurityError("Empty command.")

    # Normalize executable name (strip path/extension like python.exe -> python).
    exe_name = Path(argv[0]).stem.lower()
    if exe_name not in ALLOWED_BINARIES:
        allowed_list = ", ".join(sorted(ALLOWED_BINARIES))
        raise ShellSecurityError(
            f"Command '{argv[0]}' is not on the allowlist. Allowed: {allowed_list}"
        )

    # Resolve python/pytest to the active interpreter so workspace scripts use project venv.
    if exe_name in {"python", "python3"}:
        argv = [sys.executable, *argv[1:]]
    elif exe_name == "pytest":
        argv = [sys.executable, "-m", "pytest", *argv[1:]]

    # Reject dangerous find flags and path arguments attempting workspace escape.
    if exe_name == "find":
        for arg in argv[1:]:
            if arg.lower() in _FORBIDDEN_FIND_FLAGS:
                raise ShellSecurityError(f"Flag '{arg}' is blocked in 'find'.")

    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        # Validate anything looking like a path stays inside workspace.
        if "/" in arg or "\\" in arg or arg.startswith("."):
            try:
                resolve_sandbox_path(workspace, arg)
            except ValueError as exc:
                raise ShellSecurityError(str(exc)) from exc

    return argv


async def run_shell(
    workspace: Path,
    command: str,
    timeout: int = 30,
    max_output_chars: int = 12000,
) -> str:
    """Execute an allowlisted command inside `workspace` with hard timeout."""
    ws_root = Path(workspace).resolve()
    ws_root.mkdir(parents=True, exist_ok=True)

    try:
        argv = validate_shell_command(command, ws_root)
    except ShellSecurityError as exc:
        return f"ERROR: Command blocked by security policy: {exc}"

    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(ws_root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return f"ERROR: Command timed out after {timeout}s: {command}"

    stdout = stdout_b.decode("utf-8", errors="replace").rstrip()
    stderr = stderr_b.decode("utf-8", errors="replace").rstrip()
    parts: list[str] = []
    if stdout:
        parts.append(f"STDOUT:\n{stdout}")
    if stderr:
        parts.append(f"STDERR:\n{stderr}")
    combined = "\n\n".join(parts) if parts else "(no output)"
    status = "OK" if proc.returncode == 0 else "FAILED"
    return f"{status} (exit code {proc.returncode})\n{truncate_text(combined, max_output_chars)}"
