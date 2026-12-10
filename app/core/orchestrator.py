"""SDLC pipeline state machine orchestrating all 7 async agents."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents import (
    ArchitectAgent,
    CoderAgent,
    DebuggerAgent,
    DocsAgent,
    RequirementsAgent,
    ReviewerAgent,
    TesterAgent,
)
from app.config import Settings, get_settings
from app.core.agent_base import StageExecutionError
from app.core.events import EventBus
from app.core.llm_client import LLMClient
from app.core.memory import RunMemory
from app.models.db_models import Project, Run
from app.models.schemas import DebuggerOutput

logger = logging.getLogger(__name__)

PIPELINE_STAGES = (
    "requirements",
    "architect",
    "coder",
    "tester",
    "debugger",
    "reviewer",
    "docs",
)


class PipelineOrchestrator:
    """Executes Requirements -> Architect -> Coder -> Tester -> Debugger -> Reviewer -> Docs."""

    def __init__(
        self,
        settings: Settings | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        events: EventBus | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.session_factory = session_factory
        self.events = events or EventBus(session_factory=session_factory)
        self.llm = llm_client or LLMClient(settings=self.settings)

    async def _update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        error_message: str | None = None,
        stage_outputs: dict | None = None,
        mark_completed: bool = False,
    ) -> None:
        if self.session_factory is None:
            return
        async with self.session_factory() as session:
            row = (await session.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
            if row is None:
                return
            if status is not None:
                row.status = status
            if current_stage is not None:
                row.current_stage = current_stage
            if error_message is not None:
                row.error_message = error_message
            if stage_outputs is not None:
                row.stage_outputs_json = json.dumps(stage_outputs, default=str)
            row.updated_at = datetime.now(timezone.utc)
            if mark_completed:
                row.completed_at = datetime.now(timezone.utc)
            await session.commit()

    async def _load_run_context(self, run_id: str) -> tuple[Run, Project]:
        if self.session_factory is None:
            raise RuntimeError("Orchestrator requires a database session_factory.")
        async with self.session_factory() as session:
            run = (await session.execute(select(Run).where(Run.id == run_id))).scalar_one_or_none()
            if run is None:
                raise ValueError(f"Run '{run_id}' not found.")
            project = (await session.execute(select(Project).where(Project.id == run.project_id))).scalar_one_or_none()
            if project is None:
                raise ValueError(f"Project '{run.project_id}' not found.")
            return run, project

    def _build_agents(self) -> dict[str, object]:
        def _common(stage: str) -> dict[str, object]:
            return {
                "llm": self.llm,
                "events": self.events,
                "max_iterations": self.settings.max_iterations_for(stage),
                "tool_timeout_s": self.settings.shell_timeout,
            }

        return {
            "requirements": RequirementsAgent(**_common("requirements")),
            "architect": ArchitectAgent(**_common("architect")),
            "coder": CoderAgent(**_common("coder")),
            "tester": TesterAgent(**_common("tester")),
            "debugger": DebuggerAgent(**_common("debugger"), max_debug_loops=self.settings.debug_max_loops),
            "reviewer": ReviewerAgent(**_common("reviewer")),
            "docs": DocsAgent(**_common("docs")),
        }

    async def execute_run(self, run_id: str) -> None:
        """Execute all SDLC stages for `run_id`, catching errors safely for background execution."""
        try:
            run, project = await self._load_run_context(run_id)
            memory = RunMemory(
                project_id=project.id,
                run_id=run.id,
                project_name=project.name,
                idea=project.idea,
                workspace=run.workspace_path,
                session_factory=self.session_factory,
            )

            await self._update_run(run_id, status="running", current_stage="requirements")
            await self.events.emit(run_id, "pipeline", "run_started", project_id=project.id, workspace=str(memory.workspace))

            agents = self._build_agents()

            # Stage 1: Requirements
            await self._update_run(run_id, current_stage="requirements")
            await agents["requirements"].run(memory)
            await self._update_run(run_id, stage_outputs=memory.stage_outputs)

            # Stage 2: Architect
            await self._update_run(run_id, current_stage="architect")
            await agents["architect"].run(memory)
            await self._update_run(run_id, stage_outputs=memory.stage_outputs)

            # Stage 3-6: Coder -> Tester -> Debugger -> Reviewer (up to 1 review-gap repair pass)
            has_warnings = False
            warning_messages: list[str] = []
            max_review_attempts = 2
            for review_attempt in range(1, max_review_attempts + 1):
                extra_coder_ctx = ""
                if review_attempt > 1:
                    prev_gaps = memory.get_stage_output("reviewer").get("gaps", [])
                    extra_coder_ctx = (
                        f"Review repair attempt #{review_attempt}. "
                        f"Fix these reviewer gaps: {prev_gaps}"
                    )

                await self._update_run(run_id, current_stage="coder")
                await agents["coder"].run(memory, extra_context=extra_coder_ctx)
                await self._update_run(run_id, stage_outputs=memory.stage_outputs)

                await self._update_run(run_id, current_stage="tester")
                tester_out = await agents["tester"].run(memory)
                await self._update_run(run_id, stage_outputs=memory.stage_outputs)

                await self._update_run(run_id, current_stage="debugger")
                debug_has_warnings = False
                if not tester_out.all_passed:
                    debug_out = await agents["debugger"].run(memory)
                    if debug_out.status == "done_with_warnings" or not debug_out.all_passed:
                        debug_has_warnings = True
                        has_warnings = True
                        warning_messages.append(debug_out.summary)
                else:
                    skip_out = DebuggerOutput(
                        summary=f"Debugger skipped — all {tester_out.total} tests already passed.",
                        status="done",
                        loops_used=0,
                        passed=tester_out.passed,
                        failed=tester_out.failed,
                        errors=tester_out.errors,
                        total=tester_out.total,
                        all_passed=True,
                    )
                    memory.record_stage_output("debugger", skip_out.model_dump())
                    await self.events.emit(
                        run_id,
                        "debugger",
                        "finished",
                        status="done",
                        summary=skip_out.summary,
                    )
                await self._update_run(run_id, stage_outputs=memory.stage_outputs)

                await self._update_run(run_id, current_stage="reviewer")
                review_out = await agents["reviewer"].run(memory)
                await self._update_run(run_id, stage_outputs=memory.stage_outputs)

                if review_out.verdict == "PASS":
                    break
                if debug_has_warnings:
                    # Debugger already exhausted all loops; continue cleanly to Docs with warnings.
                    warning_messages.append(f"Reviewer noted gaps: {review_out.gaps}")
                    break
                if review_attempt >= max_review_attempts:
                    raise StageExecutionError(
                        f"Reviewer issued FAIL after {review_attempt} attempt(s): {review_out.gaps}"
                    )

            # Stage 7: Documentation
            await self._update_run(run_id, current_stage="docs")
            await agents["docs"].run(memory)
            final_status = "completed_with_warnings" if has_warnings else "completed"
            warning_text = " | ".join(warning_messages) if warning_messages else None
            await self._update_run(
                run_id,
                status=final_status,
                current_stage=final_status,
                error_message=warning_text,
                stage_outputs=memory.stage_outputs,
                mark_completed=True,
            )
            await self.events.emit(
                run_id,
                "pipeline",
                "run_finished",
                status=final_status,
                warning=warning_text,
                artifacts=sorted(memory.artifacts.keys()),
            )
            logger.info("Pipeline run %s finished with status=%s (%d artifacts)", run_id, final_status, len(memory.artifacts))

        except Exception as exc:  # noqa: BLE001 - background tasks must never raise unhandled exceptions
            logger.exception("Pipeline run %s failed: %s", run_id, exc)
            await self._update_run(
                run_id,
                status="failed",
                error_message=str(exc),
                mark_completed=True,
            )
            await self.events.emit(
                run_id,
                "pipeline",
                "run_failed",
                status="failed",
                error=str(exc),
            )
