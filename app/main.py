"""FastAPI application factory, logging setup, lifespan DB init, and routers."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes_health import router as health_router
from app.api.routes_projects import router as projects_router
from app.api.routes_runs import router as runs_router
from app.config import Settings, get_settings
from app.core.events import EventBus
from app.core.llm_client import LLMClient
from app.core.orchestrator import PipelineOrchestrator
from app.db.init import init_db
from app.db.session import get_engine, reset_db_engine


def configure_logging(level: str = "INFO") -> None:
    """Configure structured standard-library logging once (never print secrets)."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    # Prevent HTTP client debug/info logs from printing provider URLs with `?key=...`.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Construct the FastAPI backend instance with isolated DB/orchestrator wiring."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    session_factory = reset_db_engine(cfg.database_url)
    events = EventBus(session_factory=session_factory)
    client = llm_client or LLMClient(settings=cfg)
    orchestrator = PipelineOrchestrator(
        settings=cfg,
        session_factory=session_factory,
        events=events,
        llm_client=client,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        cfg.workspaces_dir.mkdir(parents=True, exist_ok=True)
        await init_db(get_engine())
        yield
        # Cancel any still-running background pipeline tasks cleanly on shutdown.
        pending = list(app_instance.state.active_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await get_engine().dispose()

    app_instance = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Free-tier multi-agent SDLC backend with LiteLLM fallback & SSE streaming.",
        lifespan=lifespan,
    )
    app_instance.state.settings = cfg
    app_instance.state.events = events
    app_instance.state.llm_client = client
    app_instance.state.orchestrator = orchestrator
    app_instance.state.session_factory = session_factory
    app_instance.state.active_tasks = set()

    app_instance.include_router(health_router)
    app_instance.include_router(projects_router)
    app_instance.include_router(runs_router)

    # Mount static frontend at "/" AFTER API routers so /api/*, /docs, and /openapi.json take precedence.
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.exists():
        app_instance.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app_instance


app = create_app()
