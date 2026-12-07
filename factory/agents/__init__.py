"""Agent registry — all 7 pipeline stage agents."""

from __future__ import annotations

from factory.agents.requirements import RequirementsAgent
from factory.agents.design import DesignAgent
from factory.agents.developer import DeveloperAgent
from factory.agents.tester import TesterAgent
from factory.agents.debugger import DebuggerAgent
from factory.agents.reviewer import ReviewerAgent
from factory.agents.documenter import DocumenterAgent
from factory.contracts import BaseAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {
    "requirements": RequirementsAgent,
    "design": DesignAgent,
    "develop": DeveloperAgent,
    "test": TesterAgent,
    "debug": DebuggerAgent,
    "review": ReviewerAgent,
    "document": DocumenterAgent,
}
