"""Tool registry factory assembling all built-in CodeForge tools."""

from __future__ import annotations

from agent.tools.base import Tool, ToolContext, ToolRegistry
from agent.tools.control import get_control_tools
from agent.tools.execution import get_execution_tools
from agent.tools.filesystem import get_filesystem_tools

__all__ = ["Tool", "ToolContext", "ToolRegistry", "create_default_registry"]


def create_default_registry() -> ToolRegistry:
    """Register all filesystem, execution, planning, and completion tools."""
    registry = ToolRegistry()
    for tool in [*get_filesystem_tools(), *get_execution_tools(), *get_control_tools()]:
        registry.register(tool)
    return registry
