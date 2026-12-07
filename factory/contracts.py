"""Contracts: BaseAgent ABC + OutputContract validation for pipeline stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from factory.state import PipelineState

MAX_VALIDATION_RETRIES = 3


class ContractViolation(ValueError):
    """Raised when an agent's output fails its OutputContract."""


class ReviewGap(RuntimeError):
    """Raised by ReviewerAgent when a requirements gap is found; triggers loop-back to develop."""

    def __init__(self, gaps: list[str]) -> None:
        self.gaps = gaps
        super().__init__(f"Requirements gaps found: {gaps}")


@dataclass
class OutputContract:
    """Declarative spec for what a stage must produce."""

    output_path: Path                        # file that must exist and be non-empty
    required_sections: list[str] = field(default_factory=list)  # substrings that must appear

    def validate(self) -> None:
        """Raise ContractViolation with a precise problem description, or return silently."""
        if not self.output_path.exists():
            raise ContractViolation(f"Output file not found: {self.output_path}")
        content = self.output_path.read_text(encoding="utf-8").strip()
        if not content:
            raise ContractViolation(f"Output file is empty: {self.output_path}")
        missing = [s for s in self.required_sections if s not in content]
        if missing:
            raise ContractViolation(
                f"Output file {self.output_path} is missing required sections: {missing}"
            )


class BaseAgent(ABC):
    """Minimal interface for a pipeline stage agent."""

    name: str  # must match a STAGES entry

    def __init__(self, state: PipelineState, config: dict[str, Any] | None = None) -> None:
        self.state = state
        self.config = config or {}

    @abstractmethod
    def run(self) -> str:
        """Execute the stage and return a short artifact/summary string."""

    def contract(self) -> OutputContract | None:
        """Return the OutputContract for this stage, or None to skip validation."""
        return None

    def run_validated(self) -> str:
        """Run with contract validation + re-prompt loop (up to MAX_VALIDATION_RETRIES)."""
        # Allow tests to bypass real agent logic entirely via run_fn injection.
        run_fn = self.config.get("run_fn")
        if run_fn is not None:
            return run_fn(self.state)

        last_error: str = ""
        for attempt in range(1, MAX_VALIDATION_RETRIES + 1):
            if attempt > 1:
                # Inject the validation failure as a re-prompt hint into config
                # so the concrete agent's run() can surface it to the LLM.
                self.config["_reprompt"] = (
                    f"[Attempt {attempt}/{MAX_VALIDATION_RETRIES}] "
                    f"Previous output failed validation: {last_error}. "
                    "Fix the problem and regenerate the output."
                )
            result = self.run()
            c = self.contract()
            if c is None:
                return result
            try:
                c.validate()
                return result
            except ContractViolation as exc:
                last_error = str(exc)

        raise ContractViolation(
            f"Stage '{self.name}' failed contract after {MAX_VALIDATION_RETRIES} attempts: {last_error}"
        )
