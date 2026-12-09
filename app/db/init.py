"""Database schema initialization helper."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.session import get_engine
from app.models.db_models import Base


async def init_db(engine: AsyncEngine | None = None) -> None:
    """Create all SQLAlchemy tables idempotently at startup."""
    target = engine or get_engine()
    async with target.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
