"""Pydantic v2 schemas for API I/O, SSE events, and structured agent outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# API Request / Response Schemas
# ---------------------------------------------------------------------------


class ProjectCreate(BaseModel):
    """Request body for registering a new software project."""

    name: str = Field(..., min_length=1, max_length=120)
    idea: str = Field(..., min_length=3, max_length=10000)


class ProjectRead(BaseModel):
    """Serialized project returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    idea: str
    created_at: datetime


class RunRead(BaseModel):
    """Run status, stage progression, and error metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    status: str
    current_stage: str | None = None
    workspace_path: str
    error_message: str | None = None
    stage_outputs: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class ProjectDetail(ProjectRead):
    """Project paired with its runs."""

    runs: list[RunRead] = Field(default_factory=list)


class ArtifactRead(BaseModel):
    """Artifact metadata and content."""

    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    stage: str
    path: str
    content_type: str
    content: str | None = None
    size_bytes: int = 0
    created_at: datetime | None = None


class ArtifactListResponse(BaseModel):
    """List of artifacts generated during a run."""

    run_id: str
    workspace_path: str
    artifacts: list[ArtifactRead]


class ProviderHealth(BaseModel):
    """Availability status of a single configured LLM provider."""

    name: str
    configured: bool
    model: str
    host: str | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    database: str
    providers: list[ProviderHealth]


# ---------------------------------------------------------------------------
# Live SSE Event Schema
# ---------------------------------------------------------------------------


class PipelineEvent(BaseModel):
    """Structured event emitted across the SSE stream."""

    run_id: str
    stage: str
    event_type: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str


# ---------------------------------------------------------------------------
# Structured Agent Output Contracts (Pydantic v2)
# ---------------------------------------------------------------------------


class RequirementsOutput(BaseModel):
    """Structured JSON output contract for RequirementsAgent."""

    summary: str = Field(..., min_length=1)
    user_roles: list[str] = Field(default_factory=list)
    functional_requirements: list[str] = Field(..., min_length=1)
    non_functional_requirements: list[str] = Field(..., min_length=1)
    acceptance_criteria: list[str] = Field(..., min_length=1)
    artifact_path: str = "docs/REQUIREMENTS.md"


class ComponentSpec(BaseModel):
    """Component responsibility inside ArchitectOutput."""

    name: str
    module: str
    responsibility: str


class ArchitectOutput(BaseModel):
    """Structured JSON output contract for ArchitectAgent."""

    summary: str = Field(..., min_length=1)
    architecture_overview: str = Field(..., min_length=1)
    components: list[ComponentSpec] = Field(default_factory=list)
    file_structure: list[str] = Field(..., min_length=1)
    entry_point: str = "cli.py"
    mermaid_diagram: str = Field(..., min_length=5)
    artifact_path: str = "docs/DESIGN.md"


class CoderOutput(BaseModel):
    """Structured JSON output contract for CoderAgent."""

    summary: str = Field(..., min_length=1)
    files_created: list[str] = Field(..., min_length=1)
    entry_point: str = "cli.py"
    notes: str = ""


class TesterOutput(BaseModel):
    """Structured JSON output contract for TesterAgent."""

    summary: str = Field(..., min_length=1)
    test_files: list[str] = Field(..., min_length=1)
    passed: int = 0
    failed: int = 0
    errors: int = 0
    total: int = 0
    all_passed: bool = False
    output: str = ""


class DebuggerOutput(BaseModel):
    """Structured JSON output contract for DebuggerAgent."""

    summary: str = Field(..., min_length=1)
    status: str = "done"
    loops_used: int = 0
    files_modified: list[str] = Field(default_factory=list)
    passed: int = 0
    failed: int = 0
    errors: int = 0
    total: int = 0
    all_passed: bool = False
    output: str = ""


class ReviewerOutput(BaseModel):
    """Structured JSON output contract for ReviewerAgent."""

    summary: str = Field(..., min_length=1)
    verdict: Literal["PASS", "FAIL"]
    lint_summary: str = ""
    requirements_met: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    artifact_path: str = "docs/REVIEW.md"


class DocsOutput(BaseModel):
    """Structured JSON output contract for DocsAgent."""

    summary: str = Field(..., min_length=1)
    artifact_path: str = "README.md"
    sections_included: list[str] = Field(default_factory=list)
