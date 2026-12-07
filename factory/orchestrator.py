"""Orchestrator: drives the Requirements→Design→Develop→Test→Debug→Review→Document pipeline."""

from __future__ import annotations

import time
from typing import Any, Callable

from factory.agents import AGENT_REGISTRY
from factory.contracts import ContractViolation, ReviewGap
from factory.logger import RunLogger
from factory.state import (
    STAGES,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_RUNNING,
    PipelineState,
)

MAX_STAGE_RETRIES = 3

# How many times the develop→test→debug→review repair cycle may run.
# After this many FAIL verdicts the pipeline is marked failed.
MAX_REVIEW_LOOPS = 2

# Stages that must be re-run after a reviewer FAIL verdict
_REPAIR_STAGES = ["develop", "test", "debug", "review"]


class PipelineError(Exception):
    """Raised when a stage exceeds its retry budget."""


class Orchestrator:
    """Runs each pipeline stage in order, persisting state after every transition."""

    def __init__(
        self,
        state: PipelineState,
        agent_configs: dict[str, dict[str, Any]] | None = None,
        on_stage_start: Callable[[str], None] | None = None,
        on_stage_done: Callable[[str, str], None] | None = None,
        on_stage_fail: Callable[[str, str, int], None] | None = None,
        logger: RunLogger | None = None,
    ) -> None:
        self.state = state
        self.agent_configs = agent_configs or {}
        self.on_stage_start = on_stage_start
        self.on_stage_done = on_stage_done
        self.on_stage_fail = on_stage_fail
        self.logger = logger

    # ---------------------------------------------------------------- helpers

    def _log(self, agent: str, event: str, **data: Any) -> None:
        if self.logger:
            self.logger.log_event(agent, event, **data)

    def _run_stage(self, stage: str) -> str:
        """Run one stage through its agent, returning the artifact string."""
        self.state.current_stage = stage
        self.state.set_stage_status(stage, STATUS_RUNNING)
        self.state.set_stage_started(stage)
        self.state.save()

        if self.on_stage_start:
            self.on_stage_start(stage)
        self._log(stage, "start")

        agent_cls = AGENT_REGISTRY[stage]
        cfg = self.agent_configs.get(stage, {})
        agent = agent_cls(self.state, cfg)

        last_error = ""
        for attempt in range(1, MAX_STAGE_RETRIES + 1):
            try:
                artifact = agent.run_validated()
                self.state.set_stage_elapsed(stage)
                self.state.set_artifact(stage, artifact)
                self.state.set_stage_status(stage, STATUS_DONE)
                self.state.save()
                self._log(stage, "done", artifact=artifact, attempt=attempt)
                if self.on_stage_done:
                    self.on_stage_done(stage, artifact)
                return artifact
            except ReviewGap:
                # Let ReviewGap propagate immediately — orchestrator handles loop-back
                self.state.set_stage_elapsed(stage)
                self.state.save()
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                retries = self.state.increment_retry(stage)
                self.state.save()
                self._log(stage, "retry", error=last_error, attempt=attempt)
                if self.on_stage_fail:
                    self.on_stage_fail(stage, last_error, retries)
                if attempt >= MAX_STAGE_RETRIES:
                    self.state.set_stage_elapsed(stage)
                    self.state.set_stage_status(stage, STATUS_FAILED)
                    self.state.save()
                    self._log(stage, "failed", error=last_error)
                    raise PipelineError(
                        f"Stage '{stage}' failed after {attempt} retries: {last_error}"
                    ) from exc

        raise PipelineError(f"Stage '{stage}' exhausted retries: {last_error}")  # unreachable

    def _reset_repair_stages(self, gaps: list[str]) -> None:
        """Mark develop/test/debug/review as pending and inject gaps into develop config."""
        for stage in _REPAIR_STAGES:
            self.state.set_stage_status(stage, STATUS_PENDING)
        self.state.save()

        # Inject review gaps into the develop agent config so it knows what to fix
        develop_cfg = self.agent_configs.setdefault("develop", {})
        develop_cfg["_review_gaps"] = gaps

    # ---------------------------------------------------------------- public

    def run(self) -> dict[str, str]:
        """Execute all pending stages and return the final status summary."""
        review_loops = 0

        stage_index = 0
        while stage_index < len(STAGES):
            stage = STAGES[stage_index]
            stage_info = self.state.get_stage(stage)

            if stage_info["status"] == STATUS_DONE:
                stage_index += 1
                continue

            if stage == "review":
                try:
                    self._run_stage(stage)
                    # PASS — continue to document
                    stage_index += 1
                except ReviewGap as gap:
                    review_loops += 1
                    self._log("review", "fail_verdict", gaps=gap.gaps, loop=review_loops)

                    if review_loops >= MAX_REVIEW_LOOPS:
                        # Exhausted repair budget — fail the pipeline
                        self.state.set_stage_status("review", STATUS_FAILED)
                        self.state.set_artifact(
                            "review",
                            f"FAIL after {review_loops} review loops: {gap.gaps}",
                        )
                        self.state.save()
                        raise PipelineError(
                            f"Review failed after {review_loops} repair loops. "
                            f"Gaps: {gap.gaps}"
                        )

                    # Reset repair stages and re-run from develop
                    self._reset_repair_stages(gap.gaps)
                    stage_index = STAGES.index("develop")
                    # Do NOT increment — restart from develop
            else:
                self._run_stage(stage)
                stage_index += 1

        return self.state.summary()

    def final_summary(self) -> list[dict[str, Any]]:
        """Return stage stats rows for the CLI summary table."""
        if self.logger:
            return self.logger.summary_table(self.state.stage_stats())
        return self.state.stage_stats()
