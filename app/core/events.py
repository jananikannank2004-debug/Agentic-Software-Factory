"""In-process pub/sub event bus feeding Server-Sent Events (SSE) streams."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.db_models import Run, RunEventRecord
from app.models.schemas import PipelineEvent

logger = logging.getLogger(__name__)

TERMINAL_EVENTS = frozenset({"run_finished", "run_failed"})


class EventBus:
    """Broadcasts pipeline & agent events to active SSE subscribers and SQLite."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[PipelineEvent]]] = defaultdict(set)
        self._session_factory = session_factory

    def set_session_factory(self, session_factory: async_sessionmaker[AsyncSession] | None) -> None:
        """Bind or replace the database session factory used to persist events."""
        self._session_factory = session_factory

    async def emit(
        self,
        run_id: str,
        stage: str,
        event_type: str,
        **data: Any,
    ) -> PipelineEvent:
        """Publish an event to subscribers and persist it to DB for replay."""
        event = PipelineEvent(
            run_id=run_id,
            stage=stage,
            event_type=event_type,
            data=data,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        # Persist to DB first so reconnecting SSE clients never miss events emitted before subscribe().
        if self._session_factory is not None:
            try:
                async with self._session_factory() as session:
                    session.add(
                        RunEventRecord(
                            run_id=run_id,
                            stage=stage,
                            event_type=event_type,
                            payload_json=event.model_dump_json(),
                        )
                    )
                    await session.commit()
            except Exception as exc:  # noqa: BLE001 - never crash pipeline over telemetry write
                logger.warning("Failed persisting event %s for run %s: %s", event_type, run_id, exc)

        for queue in list(self._subscribers.get(run_id, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning("SSE subscriber queue full for run %s; dropping event %s", run_id, event_type)

        return event

    async def _load_history(self, run_id: str) -> list[PipelineEvent]:
        if self._session_factory is None:
            return []
        async with self._session_factory() as session:
            stmt = (
                select(RunEventRecord)
                .where(RunEventRecord.run_id == run_id)
                .order_by(RunEventRecord.id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        events: list[PipelineEvent] = []
        for row in rows:
            try:
                events.append(PipelineEvent.model_validate_json(row.payload_json))
            except Exception:  # noqa: BLE001
                events.append(
                    PipelineEvent(
                        run_id=run_id,
                        stage=row.stage,
                        event_type=row.event_type,
                        data=json.loads(row.payload_json) if row.payload_json else {},
                        timestamp=row.created_at.isoformat(),
                    )
                )
        return events

    async def subscribe(
        self,
        run_id: str,
        heartbeat_s: float = 5.0,
        replay: bool = True,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE-formatted event frames for `run_id` until a terminal event."""
        queue: asyncio.Queue[PipelineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers[run_id].add(queue)
        seen_signatures: set[str] = set()

        try:
            if replay:
                history = await self._load_history(run_id)
                for ev in history:
                    sig = f"{ev.timestamp}:{ev.stage}:{ev.event_type}:{ev.data}"
                    seen_signatures.add(sig)
                    yield self._format_sse(ev)
                    if ev.event_type in TERMINAL_EVENTS:
                        return

                # Safeguard: if DB Run already reached a terminal state without an event, end stream.
                if self._session_factory is not None:
                    async with self._session_factory() as session:
                        run_row = (await session.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
                    if run_row is not None and run_row.status in ("completed", "completed_with_warnings", "failed"):
                        term_type = "run_failed" if run_row.status == "failed" else "run_finished"
                        synthetic = PipelineEvent(
                            run_id=run_id,
                            stage="pipeline",
                            event_type=term_type,
                            data={"status": run_row.status, "error": run_row.error_message},
                            timestamp=datetime.now(timezone.utc).isoformat(),
                        )
                        yield self._format_sse(synthetic)
                        return

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=heartbeat_s)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue

                sig = f"{ev.timestamp}:{ev.stage}:{ev.event_type}:{ev.data}"
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
                yield self._format_sse(ev)
                if ev.event_type in TERMINAL_EVENTS:
                    return
        finally:
            self._subscribers[run_id].discard(queue)
            if not self._subscribers[run_id]:
                self._subscribers.pop(run_id, None)

    @staticmethod
    def _format_sse(event: PipelineEvent) -> str:
        payload = event.model_dump_json()
        return f"event: {event.event_type}\ndata: {payload}\n\n"


# Global singleton used by FastAPI routes and background orchestrator runs
event_bus = EventBus()
