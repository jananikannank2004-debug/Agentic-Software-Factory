"""Run status, SSE live streaming, and artifact listing/download routes."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import PlainTextResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.events import EventBus
from app.db.session import get_db
from app.models.db_models import Artifact, Run
from app.models.schemas import ArtifactListResponse, ArtifactRead, RunRead
from app.tools.file_tools import IGNORED_DIRS, PathSandboxError, resolve_sandbox_path

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.get("/{run_id}", response_model=RunRead)
async def get_run_status(run_id: str, db: AsyncSession = Depends(get_db)) -> RunRead:
    """Get current status, active stage, and stage output summaries for a run."""
    run = (await db.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")
    try:
        outputs = json.loads(run.stage_outputs_json or "{}")
    except json.JSONDecodeError:
        outputs = {}
    return RunRead(
        id=run.id,
        project_id=run.project_id,
        status=run.status,
        current_stage=run.current_stage,
        workspace_path=run.workspace_path,
        error_message=run.error_message,
        stage_outputs=outputs if isinstance(outputs, dict) else {},
        created_at=run.created_at,
        updated_at=run.updated_at,
        completed_at=run.completed_at,
    )


@router.get("/{run_id}/stream")
async def stream_run_events(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream real-time Server-Sent Events (SSE) for a run's SDLC progress."""
    run = (await db.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")

    events: EventBus = request.app.state.events
    return StreamingResponse(
        events.subscribe(run_id=run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{run_id}/artifacts", response_model=ArtifactListResponse)
async def list_run_artifacts(run_id: str, db: AsyncSession = Depends(get_db)) -> ArtifactListResponse:
    """List all artifacts recorded in DB or present on disk in the run's workspace."""
    run = (await db.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")

    rows = (
        await db.execute(
            select(Artifact).where(Artifact.run_id == run_id).order_by(Artifact.id.asc())
        )
    ).scalars().all()

    by_path: dict[str, ArtifactRead] = {}
    for row in rows:
        by_path[row.path] = ArtifactRead(
            id=row.id,
            stage=row.stage,
            path=row.path,
            content_type=row.content_type,
            content=row.content,
            size_bytes=len(row.content.encode("utf-8")),
            created_at=row.created_at,
        )

    ws_root = Path(run.workspace_path)
    if ws_root.exists():
        for file_path in sorted(ws_root.rglob("*")):
            if not file_path.is_file():
                continue
            rel_parts = file_path.relative_to(ws_root).parts
            if any(part in IGNORED_DIRS for part in rel_parts):
                continue
            rel = file_path.relative_to(ws_root).as_posix()
            if rel not in by_path:
                try:
                    content = file_path.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                ctype = "text/markdown" if rel.endswith(".md") else ("text/x-python" if rel.endswith(".py") else "text/plain")
                by_path[rel] = ArtifactRead(
                    id=None,
                    stage="workspace",
                    path=rel,
                    content_type=ctype,
                    content=content,
                    size_bytes=len(content.encode("utf-8")),
                    created_at=None,
                )

    return ArtifactListResponse(
        run_id=run_id,
        workspace_path=run.workspace_path,
        artifacts=sorted(by_path.values(), key=lambda a: a.path),
    )


@router.get("/{run_id}/artifacts/{file_path:path}")
async def download_run_artifact(
    run_id: str,
    file_path: str,
    db: AsyncSession = Depends(get_db),
) -> PlainTextResponse:
    """Download a single generated artifact file safely from workspace or DB."""
    run = (await db.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")

    ws_root = Path(run.workspace_path)
    try:
        target = resolve_sandbox_path(ws_root, file_path)
    except PathSandboxError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if target.exists() and target.is_file():
        return PlainTextResponse(target.read_text(encoding="utf-8", errors="replace"))

    row = (
        await db.execute(
            select(Artifact)
            .where(Artifact.run_id == run_id, Artifact.path == file_path)
            .order_by(Artifact.id.desc())
        )
    ).scalars().first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Artifact '{file_path}' not found.")
    return PlainTextResponse(row.content, media_type=row.content_type)
