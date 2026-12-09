"""Project creation, listing, detail, and pipeline run trigger routes."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.db.session import get_db
from app.models.db_models import Project, Run, _new_uuid
from app.models.schemas import ProjectCreate, ProjectDetail, ProjectRead, RunRead

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug[:40] or "project"


def _run_to_schema(run: Run) -> RunRead:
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


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    db: AsyncSession = Depends(get_db),
) -> ProjectRead:
    """Register a new software idea."""
    project = Project(name=payload.name.strip(), idea=payload.idea.strip())
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return ProjectRead.model_validate(project)


@router.get("", response_model=list[ProjectRead])
async def list_projects(db: AsyncSession = Depends(get_db)) -> list[ProjectRead]:
    """List all registered projects newest-first."""
    stmt = select(Project).order_by(Project.created_at.desc())
    rows = (await db.execute(stmt)).scalars().all()
    return [ProjectRead.model_validate(r) for r in rows]


@router.get("/{project_id}", response_model=ProjectDetail)
async def get_project(project_id: str, db: AsyncSession = Depends(get_db)) -> ProjectDetail:
    """Fetch a single project along with its pipeline runs."""
    stmt = select(Project).where(Project.id == project_id).options(selectinload(Project.runs))
    project = (await db.execute(stmt)).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Project '{project_id}' not found.")
    return ProjectDetail(
        id=project.id,
        name=project.name,
        idea=project.idea,
        created_at=project.created_at,
        runs=[_run_to_schema(r) for r in project.runs],
    )


@router.post("/{project_id}/runs", response_model=RunRead, status_code=status.HTTP_202_ACCEPTED)
async def start_run(
    project_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> RunRead:
    """Create an isolated run workspace and launch the async SDLC pipeline."""
    project = (await db.execute(select(Project).where(Project.id == project_id))).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Project '{project_id}' not found.")

    settings = getattr(request.app.state, "settings", None) or get_settings()
    run_id = _new_uuid()
    ws_base = Path(settings.workspaces_dir).resolve()
    ws_path = (ws_base / f"{_slugify(project.name)}_{run_id}").resolve()
    ws_path.mkdir(parents=True, exist_ok=True)

    run = Run(
        id=run_id,
        project_id=project.id,
        status="pending",
        current_stage="queued",
        workspace_path=str(ws_path),
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)

    orchestrator = request.app.state.orchestrator
    task = asyncio.create_task(orchestrator.execute_run(run.id), name=f"pipeline-{run.id}")
    active_tasks: set[asyncio.Task] = request.app.state.active_tasks
    active_tasks.add(task)
    task.add_done_callback(active_tasks.discard)

    return _run_to_schema(run)
