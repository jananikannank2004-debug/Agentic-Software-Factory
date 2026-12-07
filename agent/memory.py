"""Planning state (numbered todo list) and token-budgeted conversation memory."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent.llm import BaseLLMClient


@dataclass
class PlanStep:
    """One numbered item in the agent's working plan."""

    index: int
    text: str
    status: str = "pending"  # pending | in_progress | done | failed


@dataclass
class PlanState:
    """Mutable numbered plan kept in agent state across turns."""

    steps: list[PlanStep] = field(default_factory=list)

    def set_steps(self, step_texts: list[str]) -> None:
        self.steps = [
            PlanStep(index=i, text=text, status="in_progress" if i == 1 else "pending")
            for i, text in enumerate(step_texts, start=1)
        ]

    def mark_done(self, step_index: int) -> None:
        for step in self.steps:
            if step.index == step_index:
                step.status = "done"

    def mark_in_progress(self, step_index: int) -> None:
        for step in self.steps:
            if step.index == step_index:
                step.status = "in_progress"

    def is_empty(self) -> bool:
        return len(self.steps) == 0

    def render(self) -> str:
        if not self.steps:
            return "(no plan yet)"
        return "\n".join(f"{s.index}. [{s.status}] {s.text}" for s in self.steps)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate token usage using a ~4-chars-per-token heuristic.

    Why: Avoids heavy tokenizer dependencies while staying accurate enough
    to keep local Ollama context windows from overflowing.
    """
    total_chars = 0
    for msg in messages:
        total_chars += len(json.dumps(msg, ensure_ascii=False))
    return max(1, total_chars // 4)


class ConversationMemory:
    """Manages conversation history with automatic trimming/summarization."""

    def __init__(self, system_prompt: str, token_budget: int = 12000) -> None:
        self.system_prompt = system_prompt
        self.token_budget = token_budget
        self.messages: list[dict[str, Any]] = []
        self.summary_notes: list[str] = []

    def add_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def build_messages(
        self,
        plan: PlanState,
        llm: BaseLLMClient | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble messages for the LLM, compacting older turns if over budget."""
        self._compact_if_needed(llm=llm)

        system_content = self.system_prompt
        if not plan.is_empty():
            system_content += f"\n\n## Current Plan\n{plan.render()}"
        if self.summary_notes:
            joined = "\n".join(f"- {note}" for note in self.summary_notes)
            system_content += f"\n\n## Earlier Progress Summary\n{joined}"

        return [{"role": "system", "content": system_content}, *self.messages]

    def _compact_if_needed(self, llm: BaseLLMClient | None = None) -> None:
        # Preserve at least the initial user message + the latest 4 messages.
        while len(self.messages) > 5:
            preview = [{"role": "system", "content": self.system_prompt}, *self.messages]
            if estimate_tokens(preview) <= self.token_budget:
                break

            # Summarize/drop the oldest chunk after the initial user task (messages[0]).
            keep_tail = 4
            cut_end = max(2, len(self.messages) - keep_tail)
            evicted = self.messages[1:cut_end]
            if not evicted:
                break

            summary = self._summarize_messages(evicted, llm=llm)
            self.summary_notes.append(summary)
            self.messages = [self.messages[0], *self.messages[cut_end:]]

    def _summarize_messages(
        self,
        evicted: list[dict[str, Any]],
        llm: BaseLLMClient | None = None,
    ) -> str:
        """Compact evicted turns via LLM if available, or deterministically offline."""
        if llm is not None:
            try:
                digest = "\n".join(
                    f"{m.get('role')}: {str(m.get('content', ''))[:300]}"
                    for m in evicted
                )
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": "Summarize these agent steps in 2-3 concise bullet points (files edited, errors, outcomes).",
                        },
                        {"role": "user", "content": digest},
                    ]
                )
                if resp.content.strip():
                    return resp.content.strip()
            except Exception:  # noqa: BLE001 - fall back to deterministic compaction
                pass

        # Deterministic compaction fallback (fast, zero-cost, and test-friendly).
        snippets: list[str] = []
        for msg in evicted:
            role = msg.get("role", "msg")
            if msg.get("tool_calls"):
                names = [tc.get("function", {}).get("name", "tool") for tc in msg["tool_calls"]]
                snippets.append(f"called {', '.join(names)}")
            elif role == "tool":
                first_line = str(msg.get("content", "")).splitlines()[0] if msg.get("content") else ""
                snippets.append(f"tool->{first_line[:80]}")
            else:
                text = str(msg.get("content", "")).strip().replace("\n", " ")
                if text:
                    snippets.append(f"{role}: {text[:80]}")
        return "; ".join(snippets[:6]) or f"Compacted {len(evicted)} earlier messages."
