"""Async SQLAlchemy engine and session management."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings


def build_engine(database_url: str | None = None) -> AsyncEngine:
    """Create an async SQLAlchemy engine configured for SQLite concurrency."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_async_engine(url, echo=False, future=True, connect_args=connect_args)


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async_sessionmaker bound to `engine`."""
    return async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


# Default app-level engine/sessionmaker used by runtime FastAPI routes
_default_engine: AsyncEngine | None = None
_default_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Return or initialize the default AsyncEngine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = build_engine()
    return _default_engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return or initialize the default session factory."""
    global _default_session_factory
    if _default_session_factory is None:
        _default_session_factory = build_session_factory(get_engine())
    return _default_session_factory


def reset_db_engine(database_url: str | None = None) -> async_sessionmaker[AsyncSession]:
    """Rebind the default engine and session factory (useful in tests and lifespan)."""
    global _default_engine, _default_session_factory
    _default_engine = build_engine(database_url)
    _default_session_factory = build_session_factory(_default_engine)
    return _default_session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an AsyncSession per request."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
