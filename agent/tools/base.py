"""Base classes for CodeForge's tool system and JSON-schema registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent.config import AgentConfig


@dataclass
class ToolContext:
    """Shared runtime context passed to every tool execution."""

    workspace: Path
    config: AgentConfig
    project_dir: Path | None = None
    confirm_fn: Callable[[str, str], bool] | None = None
    plan_state: Any = None
    modified_files: set[Path] = field(default_factory=set)
    last_verification: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        if self.project_dir is None:
            self.project_dir = Path(self.config.project_dir or self.workspace).resolve()
        else:
            self.project_dir = Path(self.project_dir).resolve()


@dataclass
class Tool:
    """Definition of a single callable agent tool with JSON Schema parameters."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], str]

    def to_ollama_schema(self) -> dict[str, Any]:
        """Format tool metadata for Ollama's native `tools` API field."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Stores tools, exports schemas, and executes tool calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def to_ollama_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_ollama_schema() for tool in self._tools.values()]

    def to_prompt_description(self) -> str:
        """Render a compact tool reference for models using JSON-block fallback."""
        lines: list[str] = []
        for tool in self._tools.values():
            props = tool.parameters.get("properties", {})
            required = set(tool.parameters.get("required", []))
            arg_parts = []
            for pname, pinfo in props.items():
                ptype = pinfo.get("type", "any")
                req_mark = "" if pname in required else "?"
                pdesc = pinfo.get("description", "")
                arg_parts.append(f"  - {pname}{req_mark} ({ptype}): {pdesc}")
            args_block = "\n".join(arg_parts) if arg_parts else "  (no arguments)"
            lines.append(f"### {tool.name}\n{tool.description}\nArguments:\n{args_block}")
        return "\n\n".join(lines)

    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute a named tool and always return a string (never crash the agent loop)."""
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return f"ERROR: Unknown tool '{name}'. Available tools: {available}"

        if not isinstance(args, dict):
            return f"ERROR: Tool '{name}' arguments must be a JSON object, got {type(args).__name__}."

        required = tool.parameters.get("required", [])
        missing = [field_name for field_name in required if field_name not in args]
        if missing:
            return f"ERROR: Tool '{name}' missing required argument(s): {', '.join(missing)}"

        try:
            return tool.handler(args, ctx)
        except Exception as exc:  # noqa: BLE001 - return error to LLM for recovery
            return f"ERROR executing '{name}': {type(exc).__name__}: {exc}"
