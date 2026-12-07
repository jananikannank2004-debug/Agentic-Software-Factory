"""RunLogger: per-agent JSONL event log + final summary table."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


class RunLogger:
    """Writes structured events to logs/<run_id>/<agent>.jsonl."""

    def __init__(self, log_dir: Path, run_id: str) -> None:
        self.log_dir = log_dir / run_id
        self.run_id = run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[str, Any] = {}

    def log_event(self, agent: str, event: str, **data: Any) -> None:
        record = {"ts": time.time(), "run_id": self.run_id, "agent": agent, "event": event, **data}
        path = self.log_dir / f"{agent}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def summary_table(self, stage_stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return rows suitable for Rich table rendering.

        Each row: stage, status, elapsed_s, retries, test_pass_rate.
        """
        return [
            {
                "stage": s["stage"],
                "status": s.get("status", "—"),
                "elapsed_s": f"{s.get('elapsed_s', 0):.1f}s",
                "retries": str(s.get("retries", 0)),
                "test_pass_rate": s.get("test_pass_rate", "—"),
            }
            for s in stage_stats
        ]
