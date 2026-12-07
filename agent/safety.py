"""Safety and sandboxing primitives for CodeForge.

Every filesystem and shell action passes through this module so the agent:
1. Cannot read or modify files outside the configured workspace root.
2. Cannot execute destructive denylisted shell commands.
3. Requests user confirmation before running risky commands (unless --yes).
4. Never floods the LLM context window with megabytes of command/file output.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal


class PathSafetyError(ValueError):
    """Raised when a path attempts to escape the workspace sandbox."""


class CommandBlockedError(PermissionError):
    """Raised when a shell command matches the safety denylist."""


# Commands that are unconditionally blocked because they can destroy the host
# system or wipe directories irreversibly.
DENIED_COMMAND_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r|\brm\s+--recursive\b", re.I), "recursive delete (rm -r / rm -rf)"),
    (re.compile(r"(?:^|[;&|]\s*)format(?:\.com|\.exe)?\s+[a-zA-Z]:", re.I), "disk format command"),
    (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.I), "filesystem creation (mkfs)"),
    (re.compile(r"\b(shutdown|reboot|poweroff|halt)\b", re.I), "system power state command"),
    (re.compile(r"\bdd\s+if=", re.I), "raw disk write (dd)"),
    (re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;:"), "fork bomb"),
    (re.compile(r"\b(del|erase)\s+/[a-zA-Z]*[sq]", re.I), "recursive/quiet Windows delete"),
    (re.compile(r"\b(rd|rmdir)\s+/[a-zA-Z]*s", re.I), "recursive Windows directory delete"),
    (re.compile(r"\bRemove-Item\b.*-Recurse", re.I), "recursive PowerShell delete"),
    (re.compile(r"\bshutil\.rmtree\b", re.I), "recursive Python directory delete (shutil.rmtree)"),
    (re.compile(r"\bfind\b.*-delete\b", re.I), "recursive find -delete"),
    (re.compile(r"\bchmod\s+-R\s+777\s+/", re.I), "root permission overwrite"),
]

# Commands that are allowed only after explicit user confirmation (or --yes).
RISKY_COMMAND_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(rm|del|erase|rmdir|Remove-Item)\b", re.I), "file or directory deletion"),
    (re.compile(r"\b(pip|pip3|uv|conda|npm|pnpm|yarn)\s+(install|uninstall|add|remove)\b", re.I), "package installation or removal"),
    (re.compile(r"\bgit\s+(push|reset\s+--hard|clean|checkout\s+--)\b", re.I), "destructive or remote git operation"),
    (re.compile(r"\b(curl|wget|Invoke-WebRequest|iwr)\b.*(\||>|Out-File)", re.I), "network download piped or written directly"),
    (re.compile(r"\b(taskkill|kill|Stop-Process)\b", re.I), "process termination"),
]


def resolve_workspace_path(
    workspace: Path,
    raw_path: str,
    base_dir: Path | None = None,
) -> Path:
    """Resolve `raw_path` relative to `base_dir` (default `workspace`) and verify workspace containment.

    Why: Separating `base_dir` (the target project directory) from `workspace`
    (the sandbox boundary) keeps relative tool paths scoped to the target project
    while still blocking `../` traversal and outside absolute paths.
    """
    if "\x00" in raw_path:
        raise PathSafetyError("Invalid null byte in path.")

    workspace_root = Path(workspace).resolve()
    anchor = Path(base_dir).resolve() if base_dir is not None else workspace_root
    cleaned = raw_path.strip() if raw_path else "."
    candidate = Path(cleaned)

    # Treat relative paths as relative to the target project dir; keep absolute paths to test containment.
    target = candidate if candidate.is_absolute() else (anchor / candidate)
    resolved = target.resolve()

    if not resolved.is_relative_to(workspace_root):
        raise PathSafetyError(
            f"Access denied: path '{raw_path}' resolves to '{resolved}', "
            f"which is outside workspace '{workspace_root}'."
        )
    return resolved


def evaluate_shell_command(command: str) -> tuple[Literal["allow", "confirm", "deny"], str]:
    """Classify a shell command into allow, confirm, or deny."""
    stripped = command.strip()
    if not stripped:
        return "deny", "Empty command."

    for pattern, reason in DENIED_COMMAND_PATTERNS:
        if pattern.search(stripped):
            if "__pycache__" in stripped or ".pyc" in stripped:
                return (
                    "deny",
                    f"Blocked by safety denylist: {reason}. "
                    "Never delete __pycache__ or .pyc files with destructive commands; "
                    "fix module names, imports, or test isolation instead.",
                )
            return "deny", f"Blocked by safety denylist: {reason}."

    for pattern, reason in RISKY_COMMAND_PATTERNS:
        if pattern.search(stripped):
            return "confirm", f"Risky operation ({reason})."

    return "allow", "Safe workspace command."


def truncate_output(text: str, max_chars: int = 12000) -> str:
    """Truncate long outputs while keeping both the beginning and the tail.

    Why: Test failures and stack traces usually put the summary at the end and
    the invocation context at the top, so head+tail truncation preserves signal.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    head_len = int(max_chars * 0.6)
    tail_len = max_chars - head_len
    omitted_chars = len(text) - max_chars
    omitted_lines = text[head_len : len(text) - tail_len].count("\n")

    return (
        f"{text[:head_len]}\n\n"
        f"... [TRUNCATED {omitted_chars} chars / ~{omitted_lines} lines to stay within budget] ...\n\n"
        f"{text[-tail_len:]}"
    )
