"""Filesystem and code-search tools, sandboxed to the configured workspace."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from agent.safety import resolve_workspace_path, truncate_output
from agent.tools.base import Tool, ToolContext

IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}


def _rel(path: Path, base_dir: Path) -> str:
    """Format a path relative to the active target directory using POSIX slashes."""
    try:
        return path.relative_to(base_dir).as_posix() or "."
    except ValueError:
        return str(path)


def _target_root(ctx: ToolContext) -> Path:
    """Return the active target project directory inside the workspace sandbox."""
    return ctx.project_dir or ctx.workspace


def _list_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args.get("path", "."))
    max_depth = int(args.get("max_depth", 2))
    base_dir = _target_root(ctx)
    target = resolve_workspace_path(ctx.workspace, raw_path, base_dir=base_dir)

    if not target.exists():
        return f"ERROR: Directory '{raw_path}' does not exist."
    if not target.is_dir():
        return f"ERROR: '{raw_path}' is a file, not a directory."

    lines: list[str] = []

    def walk(current: Path, depth: int) -> None:
        if depth > max_depth or len(lines) >= 200:
            return
        entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for entry in entries:
            if entry.name in IGNORED_DIRS:
                continue
            indent = "  " * depth
            if entry.is_dir():
                lines.append(f"{indent}[DIR]  {entry.name}/")
                walk(entry, depth + 1)
            else:
                size = entry.stat().st_size
                lines.append(f"{indent}[FILE] {entry.name} ({size} bytes)")
            if len(lines) >= 200:
                lines.append("... [listing truncated at 200 entries]")
                return

    walk(target, 0)
    header = f"Contents of {_rel(target, base_dir)}/:"
    body = "\n".join(lines) if lines else "(empty directory)"
    return f"{header}\n{body}"


def _read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args["path"])
    start_line = max(1, int(args.get("start_line", 1)))
    end_line_arg = args.get("end_line")
    end_line = int(end_line_arg) if end_line_arg is not None else None

    base_dir = _target_root(ctx)
    target = resolve_workspace_path(ctx.workspace, raw_path, base_dir=base_dir)
    if not target.exists():
        return f"ERROR: File '{raw_path}' does not exist."
    if target.is_dir():
        return f"ERROR: '{raw_path}' is a directory. Use list_dir instead."

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"ERROR: '{raw_path}' appears to be a binary file and cannot be read as UTF-8 text."

    all_lines = content.splitlines()
    if not all_lines:
        return f"File {_rel(target, base_dir)} (0 lines): <empty>"

    slice_end = len(all_lines) if end_line is None else min(len(all_lines), end_line)
    if start_line > len(all_lines):
        return f"ERROR: start_line={start_line} exceeds file length ({len(all_lines)} lines)."

    numbered = [
        f"{idx:>4} | {all_lines[idx - 1]}"
        for idx in range(start_line, slice_end + 1)
    ]
    header = f"File {_rel(target, base_dir)} (lines {start_line}-{slice_end} of {len(all_lines)}):"
    return truncate_output(f"{header}\n" + "\n".join(numbered), ctx.config.max_output_chars)


def _write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args["path"])
    content = str(args["content"])

    base_dir = _target_root(ctx)
    target = resolve_workspace_path(ctx.workspace, raw_path, base_dir=base_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    # Track modified file so the self-correction loop knows verification is needed.
    ctx.modified_files.add(target)
    line_count = len(content.splitlines())
    return f"OK: Wrote {len(content)} chars ({line_count} lines) to {_rel(target, base_dir)}."


def _edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args["path"])
    old_text = str(args["old_text"])
    new_text = str(args["new_text"])

    base_dir = _target_root(ctx)
    target = resolve_workspace_path(ctx.workspace, raw_path, base_dir=base_dir)
    if not target.exists():
        return (
            f"ERROR: File '{raw_path}' does not exist. "
            "Do NOT use edit_file to create new files; call write_file instead."
        )
    if target.is_dir():
        return f"ERROR: '{raw_path}' is a directory."
    if old_text == "":
        return (
            "ERROR: old_text must be non-empty. Call read_file to copy the exact existing snippet "
            "for edit_file, or call write_file to overwrite the file."
        )

    content = target.read_text(encoding="utf-8")
    occurrences = content.count(old_text)
    if occurrences == 0:
        return (
            f"ERROR: old_text not found in '{_rel(target, base_dir)}'. "
            "Call read_file first to inspect the exact text and indentation, or use write_file to rewrite."
        )
    if occurrences > 1:
        # Show line numbers where old_text starts so the agent can disambiguate immediately.
        match_lines: list[int] = []
        pos = 0
        while True:
            found = content.find(old_text, pos)
            if found == -1:
                break
            match_lines.append(content[:found].count("\n") + 1)
            pos = found + len(old_text)
        lines_hint = ", ".join(str(ln) for ln in match_lines[:10])
        return (
            f"ERROR: old_text matched {occurrences} times in '{_rel(target, base_dir)}' (lines: {lines_hint}). "
            "Provide more surrounding lines so the match is unique, or use write_file to rewrite the file."
        )

    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    ctx.modified_files.add(target)
    return f"OK: Edited {_rel(target, base_dir)} (replaced 1 occurrence)."


def _grep_search(args: dict[str, Any], ctx: ToolContext) -> str:
    pattern_str = str(args["pattern"])
    raw_path = str(args.get("path", "."))
    file_glob = args.get("file_glob")

    base_dir = _target_root(ctx)
    root = resolve_workspace_path(ctx.workspace, raw_path, base_dir=base_dir)
    if not root.exists():
        return f"ERROR: Path '{raw_path}' does not exist."

    try:
        regex = re.compile(pattern_str)
    except re.error:
        # Fall back to literal search if the model passes unescaped regex chars.
        regex = re.compile(re.escape(pattern_str))

    candidates = [root] if root.is_file() else sorted(root.rglob("*"))
    matches: list[str] = []

    for candidate in candidates:
        if candidate.is_dir():
            continue
        if any(part in IGNORED_DIRS for part in candidate.relative_to(ctx.workspace).parts):
            continue
        if file_glob and not fnmatch.fnmatch(candidate.name, str(file_glob)):
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        rel_path = _rel(candidate, base_dir)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel_path}:{line_no}: {line.strip()}")
                if len(matches) >= 100:
                    matches.append("... [search capped at 100 matches]")
                    return truncate_output("\n".join(matches), ctx.config.max_output_chars)

    if not matches:
        return f"No matches found for '{pattern_str}' in {_rel(root, base_dir)}."
    return truncate_output("\n".join(matches), ctx.config.max_output_chars)


def get_filesystem_tools() -> list[Tool]:
    """Return all workspace filesystem and search tools."""
    return [
        Tool(
            name="list_dir",
            description="List files and subdirectories inside a workspace directory.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path relative to workspace (default '.')."},
                    "max_depth": {"type": "integer", "description": "Max traversal depth (default 2)."},
                },
                "required": [],
            },
            handler=_list_dir,
        ),
        Tool(
            name="read_file",
            description="Read a text file from the workspace with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (optional)."},
                },
                "required": ["path"],
            },
            handler=_read_file,
        ),
        Tool(
            name="write_file",
            description="Create or overwrite a text file in the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path relative to workspace."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
        Tool(
            name="edit_file",
            description=(
                "Modify an EXISTING workspace file by replacing an exact, unique, non-empty string. "
                "NEVER use edit_file to create a new file or with empty old_text — use write_file instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Existing file path relative to target project."},
                    "old_text": {"type": "string", "description": "Exact non-empty existing snippet to replace (must occur once)."},
                    "new_text": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=_edit_file,
        ),
        Tool(
            name="grep_search",
            description="Search text files in the workspace for a regex or substring pattern.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal substring to find."},
                    "path": {"type": "string", "description": "Directory or file relative to workspace (default '.')."},
                    "file_glob": {"type": "string", "description": "Optional filename glob filter, e.g. '*.py'."},
                },
                "required": ["pattern"],
            },
            handler=_grep_search,
        ),
    ]
