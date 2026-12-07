"""Planning and loop-control tools (`update_plan` and `finish`)."""

from __future__ import annotations

from typing import Any

from agent.tools.base import Tool, ToolContext


def _update_plan(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.plan_state is None:
        return "ERROR: Plan state is not initialized."

    steps = args.get("steps")
    completed_step = args.get("completed_step")
    current_step = args.get("current_step")

    if steps is not None:
        if not isinstance(steps, list) or not all(isinstance(s, str) and s.strip() for s in steps):
            return "ERROR: 'steps' must be a non-empty list of strings."
        ctx.plan_state.set_steps([s.strip() for s in steps])

    if completed_step is not None:
        ctx.plan_state.mark_done(int(completed_step))

    if current_step is not None:
        ctx.plan_state.mark_in_progress(int(current_step))

    return f"OK: Current plan:\n{ctx.plan_state.render()}"


def _finish(args: dict[str, Any], ctx: ToolContext) -> str:
    summary = str(args["summary"]).strip()
    return f"FINISH_REQUESTED: {summary}"


def get_control_tools() -> list[Tool]:
    """Return planning and completion control tools."""
    return [
        Tool(
            name="update_plan",
            description=(
                "Create or update the numbered task plan (todo list). Call this first with `steps` "
                "before editing code, and update `completed_step`/`current_step` (1-based) as you progress."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of concise plan steps.",
                    },
                    "completed_step": {
                        "type": "integer",
                        "description": "1-based index of a step just completed.",
                    },
                    "current_step": {
                        "type": "integer",
                        "description": "1-based index of the step currently in progress.",
                    },
                },
                "required": [],
            },
            handler=_update_plan,
        ),
        Tool(
            name="finish",
            description="Signal that the task is complete and verified, providing a concise final summary.",
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Final summary of changes and verification results."},
                },
                "required": ["summary"],
            },
            handler=_finish,
        ),
    ]
