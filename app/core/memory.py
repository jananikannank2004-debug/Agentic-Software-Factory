"""Shared run memory, artifact persistence, and bounded conversation history."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.db_models import Artifact
from app.tools.file_tools import resolve_sandbox_path

logger = logging.getLogger(__name__)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough ~4-char/token heuristic to prevent prompt overflow on free models."""
    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    return max(1, total_chars // 4)


class ConversationHistory:
    """Token-budgeted sliding conversation buffer preserving initial prompt & recent turns."""

    def __init__(self, system_prompt: str, token_budget: int = 12000) -> None:
        self.system_prompt = system_prompt
        self.token_budget = token_budget
        self.messages: list[dict[str, Any]] = []
        self.notes: list[str] = []

    def add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def build(self) -> list[dict[str, Any]]:
        self._compact_if_needed()
        sys_text = self.system_prompt
        if self.notes:
            sys_text += "\n\n## Earlier Turn Summary\n" + "\n".join(f"- {n}" for n in self.notes)
        return [{"role": "system", "content": sys_text}, *self.messages]

    def _compact_if_needed(self) -> None:
        while len(self.messages) > 5:
            preview = [{"role": "system", "content": self.system_prompt}, *self.messages]
            if estimate_tokens(preview) <= self.token_budget:
                break
            keep_tail = 4
            cut_end = max(2, len(self.messages) - keep_tail)
            evicted = self.messages[1:cut_end]
            if not evicted:
                break
            snippets = []
            for msg in evicted:
                role = msg.get("role", "msg")
                text = str(msg.get("content") or "").replace("\n", " ").strip()
                if text:
                    snippets.append(f"{role}: {text[:80]}")
            self.notes.append("; ".join(snippets[:6]) or f"Compacted {len(evicted)} messages.")
            self.messages = [self.messages[0], *self.messages[cut_end:]]


class RunMemory:
    """Shared context and artifact registry across all 7 SDLC stages for one run."""

    def __init__(
        self,
        project_id: str,
        run_id: str,
        project_name: str,
        idea: str,
        workspace: Path,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.project_id = project_id
        self.run_id = run_id
        self.project_name = project_name
        self.idea = idea
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.session_factory = session_factory
        self.stage_outputs: dict[str, dict[str, Any]] = {}
        self.artifacts: dict[str, str] = {}

    def record_stage_output(self, stage: str, data: dict[str, Any]) -> None:
        self.stage_outputs[stage] = data

    def get_stage_output(self, stage: str) -> dict[str, Any]:
        return self.stage_outputs.get(stage, {})

    def read_workspace_artifact(self, rel_path: str, max_chars: int = 5000) -> str:
        """Safely read an artifact file from the run's workspace."""
        target = resolve_sandbox_path(self.workspace, rel_path)
        if not target.exists() or not target.is_file():
            return ""
        text = target.read_text(encoding="utf-8", errors="replace").strip()
        if len(text) > max_chars:
            return text[:max_chars] + "\n... [truncated]"
        return text

    async def save_artifact(
        self,
        stage: str,
        rel_path: str,
        content: str,
        content_type: str = "text/plain",
        write_to_disk: bool = True,
    ) -> Path:
        """Persist a generated file both inside `workspace` and in SQLite."""
        target = resolve_sandbox_path(self.workspace, rel_path)
        norm_rel = target.relative_to(self.workspace).as_posix()
        if write_to_disk:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        self.artifacts[norm_rel] = content
        if self.session_factory is not None:
            async with self.session_factory() as session:
                session.add(
                    Artifact(
                        run_id=self.run_id,
                        stage=stage,
                        path=norm_rel,
                        content_type=content_type,
                        content=content,
                    )
                )
                await session.commit()
        return target

    async def sync_workspace_files_to_db(self, stage: str, ignore_prefixes: tuple[str, ...] = ("docs/",)) -> list[str]:
        """Snapshot all files written by tool calls in `workspace` into DB if not yet saved."""
        saved_paths: list[str] = []
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
        for candidate in sorted(self.workspace.rglob("*")):
            if not candidate.is_file():
                continue
            rel_parts = candidate.relative_to(self.workspace).parts
            if any(p in skip_dirs for p in rel_parts):
                continue
            rel = candidate.relative_to(self.workspace).as_posix()
            if ignore_prefixes and rel.startswith(ignore_prefixes):
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if self.artifacts.get(rel) == text:
                continue
            ctype = "text/markdown" if rel.endswith(".md") else ("text/x-python" if rel.endswith(".py") else "text/plain")
            await self.save_artifact(stage, rel, text, content_type=ctype, write_to_disk=False)
            saved_paths.append(rel)
        return saved_paths
