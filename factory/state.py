"""Shared blackboard: persists pipeline state to state.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

STAGES = ["requirements", "design", "develop", "test", "debug", "review", "document"]

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"


def _default_stage_entry() -> dict[str, Any]:
    return {
        "status": STATUS_PENDING,
        "retries": 0,
        "artifact": None,
        "updated_at": None,
        "started_at": None,
        "elapsed_s": 0.0,
        "test_pass_rate": None,
    }


class PipelineState:
    """JSON-backed blackboard shared across all factory agents."""

    def __init__(self, path: Path = Path("state.json")) -> None:
        self.path = path
        self._data: dict[str, Any] = self._load()

    # ------------------------------------------------------------------ I/O

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return self._fresh()

    def _fresh(self) -> dict[str, Any]:
        return {
            "current_stage": STAGES[0],
            "stages": {s: _default_stage_entry() for s in STAGES},
            "artifacts": {},
            "created_at": time.time(),
        }

    def save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def reset(self, from_stage: str | None = None) -> None:
        """Reset state, optionally resuming from a specific stage."""
        self._data = self._fresh()
        if from_stage:
            if from_stage not in STAGES:
                raise ValueError(f"Unknown stage '{from_stage}'. Valid: {STAGES}")
            self._data["current_stage"] = from_stage
            # Mark all stages before from_stage as done so they are skipped.
            for s in STAGES:
                if s == from_stage:
                    break
                self._data["stages"][s]["status"] = STATUS_DONE
        self.save()

    # ---------------------------------------------------------------- Accessors

    @property
    def current_stage(self) -> str:
        return self._data["current_stage"]

    @current_stage.setter
    def current_stage(self, value: str) -> None:
        self._data["current_stage"] = value

    def get_stage(self, stage: str) -> dict[str, Any]:
        return self._data["stages"][stage]

    def set_stage_started(self, stage: str) -> None:
        self._data["stages"][stage]["started_at"] = time.time()

    def set_stage_elapsed(self, stage: str) -> None:
        started = self._data["stages"][stage].get("started_at")
        if started:
            self._data["stages"][stage]["elapsed_s"] = round(time.time() - started, 2)

    def set_test_pass_rate(self, stage: str, rate: str) -> None:
        self._data["stages"][stage]["test_pass_rate"] = rate

    def set_stage_status(self, stage: str, status: str) -> None:
        self._data["stages"][stage]["status"] = status
        self._data["stages"][stage]["updated_at"] = time.time()

    def increment_retry(self, stage: str) -> int:
        self._data["stages"][stage]["retries"] += 1
        return self._data["stages"][stage]["retries"]

    def set_artifact(self, stage: str, artifact: Any) -> None:
        self._data["stages"][stage]["artifact"] = artifact
        self._data["artifacts"][stage] = artifact

    def get_artifact(self, stage: str) -> Any:
        return self._data["artifacts"].get(stage)

    def all_stages(self) -> list[str]:
        return STAGES

    def summary(self) -> dict[str, str]:
        return {s: self._data["stages"][s]["status"] for s in STAGES}

    def stage_stats(self) -> list[dict[str, Any]]:
        """Return per-stage timing/retry/pass-rate data for the summary table."""
        rows = []
        for s in STAGES:
            entry = self._data["stages"][s]
            rows.append({
                "stage": s,
                "status": entry["status"],
                "elapsed_s": entry.get("elapsed_s", 0.0),
                "retries": entry["retries"],
                "test_pass_rate": entry.get("test_pass_rate") or "—",
            })
        return rows
