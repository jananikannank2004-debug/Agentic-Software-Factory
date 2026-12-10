"""Path-sandboxed asynchronous file manipulation tools for agent workspaces."""

from __future__ import annotations

import asyncio
import fnmatch
import re
from pathlib import Path

IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"})


class PathSandboxError(ValueError):
    """Raised when a requested path escapes the isolated run workspace."""


def resolve_sandbox_path(workspace: Path, raw_path: str) -> Path:
    """Resolve `raw_path` strictly inside `workspace` and block traversal or escape.

    Why: Every agent operates on an isolated run directory under `workspaces/<run_id>`.
    Enforcing `Path.resolve().is_relative_to(workspace_root)` guarantees `../`, null
    bytes, symlinks, and outside absolute paths cannot access host files.
    """
    if "\x00" in raw_path:
        raise PathSandboxError("Invalid null byte in path.")

    workspace_root = Path(workspace).resolve()
    cleaned = (raw_path or ".").strip() or "."
    candidate = Path(cleaned)

    target = candidate if candidate.is_absolute() else (workspace_root / candidate)
    resolved = target.resolve()

    if not resolved.is_relative_to(workspace_root):
        raise PathSandboxError(
            f"Access denied: path '{raw_path}' resolves outside workspace '{workspace_root}'."
        )
    return resolved


def _rel_posix(path: Path, workspace: Path) -> str:
    try:
        return path.resolve().relative_to(workspace.resolve()).as_posix() or "."
    except ValueError:
        return str(path)


def truncate_text(text: str, max_chars: int = 12000) -> str:
    """Keep both head and tail of large outputs so tracebacks stay visible."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.6)
    tail_len = max_chars - head_len
    omitted = len(text) - max_chars
    return f"{text[:head_len]}\n\n... [TRUNCATED {omitted} chars] ...\n\n{text[-tail_len:]}"


async def list_files(
    workspace: Path,
    path: str = ".",
    max_depth: int = 3,
) -> str:
    """List files and folders inside the sandboxed workspace."""
    def _sync() -> str:
        target = resolve_sandbox_path(workspace, path)
        if not target.exists():
            return f"ERROR: Directory '{path}' does not exist."
        if not target.is_dir():
            return f"ERROR: '{path}' is a file, not a directory."

        lines: list[str] = []

        def _walk(current: Path, depth: int) -> None:
            if depth > max_depth or len(lines) >= 200:
                return
            entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for entry in entries:
                if entry.name in IGNORED_DIRS:
                    continue
                indent = "  " * depth
                if entry.is_dir():
                    lines.append(f"{indent}[DIR]  {entry.name}/")
                    _walk(entry, depth + 1)
                else:
                    lines.append(f"{indent}[FILE] {entry.name} ({entry.stat().st_size} bytes)")
                if len(lines) >= 200:
                    lines.append("... [listing truncated at 200 entries]")
                    return

        _walk(target, 0)
        header = f"Contents of {_rel_posix(target, workspace)}/:"
        body = "\n".join(lines) if lines else "(empty directory)"
        return f"{header}\n{body}"

    return await asyncio.to_thread(_sync)


async def read_file(
    workspace: Path,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    max_chars: int = 12000,
) -> str:
    """Read a UTF-8 text file inside `workspace` with line numbers."""
    def _sync() -> str:
        target = resolve_sandbox_path(workspace, path)
        if not target.exists():
            return f"ERROR: File '{path}' does not exist."
        if target.is_dir():
            return f"ERROR: '{path}' is a directory."
        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"ERROR: '{path}' is not UTF-8 text."

        lines = content.splitlines()
        if not lines:
            return f"File {_rel_posix(target, workspace)} (0 lines): <empty>"

        s = max(1, start_line)
        e = len(lines) if end_line is None else min(len(lines), end_line)
        if s > len(lines):
            return f"ERROR: start_line={s} exceeds file length ({len(lines)} lines)."

        numbered = [f"{i:>4} | {lines[i - 1]}" for i in range(s, e + 1)]
        header = f"File {_rel_posix(target, workspace)} (lines {s}-{e} of {len(lines)}):"
        return truncate_text(f"{header}\n" + "\n".join(numbered), max_chars)

    return await asyncio.to_thread(_sync)


async def write_file(workspace: Path, path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file inside `workspace`."""
    def _sync() -> str:
        target = resolve_sandbox_path(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        return f"OK: Wrote {len(content)} chars ({line_count} lines) to {_rel_posix(target, workspace)}."

    return await asyncio.to_thread(_sync)


async def patch_file(
    workspace: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace an exact, unique snippet inside an existing workspace file."""
    def _sync() -> str:
        target = resolve_sandbox_path(workspace, path)
        if not target.exists():
            return f"ERROR: File '{path}' does not exist. Use write_file to create new files."
        if target.is_dir():
            return f"ERROR: '{path}' is a directory."
        if not old_text:
            return "ERROR: old_text must be non-empty. Read the file first or use write_file."

        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        rel = _rel_posix(target, workspace)
        if count == 0:
            return (
                f"ERROR: old_text not found in '{rel}'. "
                f"Call read_file to inspect it or use write_file to rewrite '{rel}' completely."
            )
        if count > 1:
            return (
                f"ERROR: old_text matched {count} times in '{rel}'. "
                f"Use write_file to rewrite '{rel}' completely, or include unique surrounding lines in old_text."
            )

        target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"OK: Patched {rel} (replaced 1 occurrence)."

    return await asyncio.to_thread(_sync)


async def grep_search(
    workspace: Path,
    pattern: str,
    path: str = ".",
    file_glob: str | None = None,
    max_chars: int = 12000,
) -> str:
    """Search workspace files for a regex or literal substring."""
    def _sync() -> str:
        root = resolve_sandbox_path(workspace, path)
        if not root.exists():
            return f"ERROR: Path '{path}' does not exist."

        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        matches: list[str] = []
        ws_root = Path(workspace).resolve()

        for candidate in candidates:
            if candidate.is_dir():
                continue
            if any(part in IGNORED_DIRS for part in candidate.relative_to(ws_root).parts):
                continue
            if file_glob and not fnmatch.fnmatch(candidate.name, file_glob):
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            rel = _rel_posix(candidate, ws_root)
            for idx, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()}")
                    if len(matches) >= 100:
                        matches.append("... [search capped at 100 matches]")
                        return truncate_text("\n".join(matches), max_chars)

        if not matches:
            return f"No matches found for '{pattern}' in {_rel_posix(root, ws_root)}."
        return truncate_text("\n".join(matches), max_chars)

    return await asyncio.to_thread(_sync)


def format_workspace_code_context(workspace: Path, max_total_chars: int = 8000) -> str:
    """Render all non-cache `.py` files under `workspace` with paths and source code.

    Why: Small/local models often hallucinate package names or missing imports if they
    only see filenames; injecting exact files prevents inventing non-existent modules.
    """
    ws_root = Path(workspace).resolve()
    if not ws_root.exists():
        return "(workspace empty)"

    py_files = [
        p
        for p in sorted(ws_root.rglob("*.py"))
        if not any(part in IGNORED_DIRS for part in p.relative_to(ws_root).parts)
    ]
    if not py_files:
        return "(no Python files in workspace)"

    chunks: list[str] = []
    used = 0
    for py_file in py_files:
        rel = _rel_posix(py_file, ws_root)
        try:
            text = py_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        block = f"### {rel}\n```python\n{text or '# (empty file)'}\n```"
        if used + len(block) > max_total_chars and chunks:
            chunks.append(f"### {rel}\n(omitted to stay within {max_total_chars} char budget)")
            continue
        chunks.append(block)
        used += len(block)
    return "\n\n".join(chunks)
