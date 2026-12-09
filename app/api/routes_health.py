"""Health and LLM provider availability route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db
from app.models.schemas import HealthResponse, ProviderHealth

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> HealthResponse:
    """Verify database connectivity and show available free-tier LLM providers."""
    db_status = "ok"
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_status = f"error: {type(exc).__name__}"

    settings = getattr(request.app.state, "settings", None) or get_settings()
    providers = [ProviderHealth(**item) for item in settings.provider_status()]
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        providers=providers,
    )
