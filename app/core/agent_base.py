"""Async ReAct BaseAgent: system prompt loading, tool-calling loop, Pydantic output validation."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.events import EventBus
from app.core.llm_client import LLMClient, extract_json_object
from app.core.memory import ConversationHistory, RunMemory
from app.tools import file_tools, shell_tool, test_runner

logger = logging.getLogger(__name__)

OutputT = TypeVar("OutputT", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class ToolDefinition:
    """Async callable tool registered for agent use."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], Path], Awaitable[str]]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def build_tool_catalog(timeout_s: int = 30, max_output_chars: int = 12000) -> dict[str, ToolDefinition]:
    """Assemble the complete catalog of sandboxed async tools."""

    async def _list_files(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.list_files(
            ws,
            path=str(args.get("path", ".")),
            max_depth=int(args.get("max_depth", 3)),
        )

    async def _read_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.read_file(
            ws,
            path=str(args["path"]),
            start_line=int(args.get("start_line", 1)),
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            max_chars=max_output_chars,
        )

    async def _write_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.write_file(ws, path=str(args["path"]), content=str(args["content"]))

    async def _patch_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.patch_file(
            ws,
            path=str(args["path"]),
            old_text=str(args["old_text"]),
            new_text=str(args["new_text"]),
        )

    async def _run_shell(args: dict[str, Any], ws: Path) -> str:
        return await shell_tool.run_shell(
            ws,
            command=str(args["command"]),
            timeout=timeout_s,
            max_output_chars=max_output_chars,
        )

    async def _run_pytest(args: dict[str, Any], ws: Path) -> str:
        paths = args.get("test_paths")
        res = await test_runner.run_pytest(
            ws,
            test_paths=list(paths) if isinstance(paths, list) else None,
            timeout=timeout_s,
            max_output_chars=max_output_chars,
        )
        return (
            f"PYTEST exit={res.exit_code} passed={res.passed} failed={res.failed} "
            f"errors={res.errors} total={res.total} files={res.test_files}\n{res.output}"
        )

    defs = [
        ToolDefinition(
            name="list_files",
            description="List files and subdirectories inside the project workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                    "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 3)"},
                },
                "required": [],
            },
            handler=_list_files,
        ),
        ToolDefinition(
            name="read_file",
            description="Read a UTF-8 file in the workspace with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line"},
                },
                "required": ["path"],
            },
            handler=_read_file,
        ),
        ToolDefinition(
            name="write_file",
            description="Create or overwrite a file in the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative destination file path"},
                    "content": {"type": "string", "description": "Full text content"},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
        ToolDefinition(
            name="patch_file",
            description="Replace a unique exact snippet inside an existing workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative existing file path"},
                    "old_text": {"type": "string", "description": "Exact existing snippet"},
                    "new_text": {"type": "string", "description": "Replacement snippet"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=_patch_file,
        ),
        ToolDefinition(
            name="run_shell",
            description="Run an allowlisted verification command inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Allowlisted command (python, pytest, ruff, ls, ...)"},
                },
                "required": ["command"],
            },
            handler=_run_shell,
        ),
        ToolDefinition(
            name="run_pytest",
            description="Run pytest scoped exclusively to the run workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "test_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional relative test paths",
                    },
                },
                "required": [],
            },
            handler=_run_pytest,
        ),
    ]
    return {d.name: d for d in defs}


class StageExecutionError(RuntimeError):
    """Raised when an agent fails contract validation or exceeds iteration bounds."""


class BaseAgent(ABC, Generic[OutputT]):
    """Abstract ReAct agent executing a bounded tool loop and returning a Pydantic model."""

    stage_name: str
    prompt_file: str
    allowed_tools: tuple[str, ...]
    output_schema: type[OutputT]

    def __init__(
        self,
        llm: LLMClient,
        events: EventBus,
        max_iterations: int = 15,
        tool_timeout_s: int = 30,
    ) -> None:
        self.llm = llm
        self.events = events
        self.max_iterations = max_iterations
        self._catalog = build_tool_catalog(timeout_s=tool_timeout_s)
        self.tools = {
            name: self._catalog[name]
            for name in self.allowed_tools
            if name in self._catalog
        }

    def load_system_prompt(self) -> str:
        """Load the stage prompt markdown file from `app/prompts/`."""
        path = PROMPTS_DIR / self.prompt_file
        if not path.exists():
            raise FileNotFoundError(f"Prompt template missing: {path}")
        base_prompt = path.read_text(encoding="utf-8").strip()
        schema_json = json.dumps(self.output_schema.model_json_schema(), indent=2)
        tool_names = ", ".join(self.tools.keys()) or "(none)"
        return (
            f"{base_prompt}\n\n"
            f"## Allowed Tools\n{tool_names}\n\n"
            "## Final Response Contract\n"
            "When you have completed all file edits/checks, reply with ONLY valid JSON "
            f"matching this Pydantic schema:\n```json\n{schema_json}\n```"
        )

    @abstractmethod
    async def build_task_prompt(self, memory: RunMemory) -> str:
        """Construct the initial user message for this stage using shared memory."""

    async def post_process(self, output: OutputT, memory: RunMemory) -> OutputT:
        """Optional hook for deterministic post-checks, test runs, or artifact DB sync."""
        return output

    async def run(self, memory: RunMemory, extra_context: str = "") -> OutputT:
        """Execute the bounded ReAct loop, validate JSON output, and emit SSE events."""
        await self.events.emit(memory.run_id, self.stage_name, "started", workspace=str(memory.workspace))

        try:
            system_prompt = self.load_system_prompt()
            task_prompt = await self.build_task_prompt(memory)
            if extra_context:
                task_prompt = f"{extra_context}\n\n{task_prompt}"

            history = ConversationHistory(system_prompt=system_prompt)
            history.add({"role": "user", "content": task_prompt})

            tool_schemas = [t.to_openai_schema() for t in self.tools.values()] or None
            valid_tool_names = set(self.tools.keys())

            for step in range(1, self.max_iterations + 1):
                resp = await self.llm.chat(
                    messages=history.build(),
                    tools=tool_schemas,
                    valid_tools=valid_tool_names,
                )

                if resp.tool_calls:
                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                    if not resp.used_fallback:
                        assistant_msg["tool_calls"] = [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in resp.tool_calls
                        ]
                    history.add(assistant_msg)

                    for tc in resp.tool_calls:
                        await self.events.emit(
                            memory.run_id,
                            self.stage_name,
                            "tool_call",
                            step=step,
                            tool=tc.name,
                            args=tc.arguments,
                        )
                        tool_def = self.tools.get(tc.name)
                        if tool_def is None:
                            tool_output = f"ERROR: Tool '{tc.name}' is not allowed in stage '{self.stage_name}'."
                        else:
                            try:
                                tool_output = await tool_def.handler(tc.arguments, memory.workspace)
                            except Exception as exc:  # noqa: BLE001 - feed tool error back to agent
                                tool_output = f"ERROR: {type(exc).__name__}: {exc}"

                        if resp.used_fallback:
                            history.add({"role": "user", "content": f"Tool `{tc.name}` output:\n{tool_output}"})
                        else:
                            history.add(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.call_id,
                                    "name": tc.name,
                                    "content": tool_output,
                                }
                            )
                    continue

                # No tool calls -> validate final structured JSON output
                parsed_dict = extract_json_object(resp.content)
                if parsed_dict is not None:
                    try:
                        validated = self.output_schema.model_validate(parsed_dict)
                        validated = await self.post_process(validated, memory)
                        dumped = validated.model_dump()
                        memory.record_stage_output(self.stage_name, dumped)
                        await self.events.emit(
                            memory.run_id,
                            self.stage_name,
                            "output",
                            provider=resp.provider,
                            model=resp.model,
                            cached=resp.cached,
                            output=dumped,
                        )
                        await self.events.emit(
                            memory.run_id,
                            self.stage_name,
                            "finished",
                            step=step,
                            summary=getattr(validated, "summary", "done"),
                        )
                        return validated
                    except ValidationError as exc:
                        history.add({"role": "assistant", "content": resp.content})
                        history.add(
                            {
                                "role": "user",
                                "content": f"JSON schema validation failed: {exc}. Reply with valid JSON matching the schema.",
                            }
                        )
                        continue
                else:
                    history.add({"role": "assistant", "content": resp.content})
                    history.add(
                        {
                            "role": "user",
                            "content": "Final output must be valid JSON matching the required schema (no extra commentary).",
                        }
                    )

            raise StageExecutionError(
                f"Stage '{self.stage_name}' exceeded max_iterations={self.max_iterations} without producing valid structured output."
            )
        except Exception as exc:
            await self.events.emit(memory.run_id, self.stage_name, "error", error=str(exc))
            raise
