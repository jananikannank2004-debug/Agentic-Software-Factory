"""Documenter agent — writes output/<project>/README.md."""

from __future__ import annotations

from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent, ContractViolation, OutputContract

DEFAULT_MAX_STEPS = 10

REQUIRED_SECTIONS = [
    "## Overview",
    "## Features",
    "## Installation",
    "## Usage",
    "## Testing",
]

SYSTEM_PROMPT = """\
You are a Technical Writer agent in a software factory pipeline.
Your ONLY job is to write README.md for the project.

Your project root is already set as the working directory.
Write the file using the SHORT RELATIVE path: README.md

The README.md MUST contain ALL of these section headers verbatim:
  ## Overview
  ## Features
  ## Installation
  ## Usage
  ## Testing

Steps you MUST follow:
1. Call write_file with path="README.md" and a complete README as content.
2. Call finish with a one-line summary.

Do NOT call update_plan first.
Do NOT read other files first.
Do NOT use any path other than README.md.
Do NOT prefix the path with 'output/', the project name, or any directory.
"""


class DocumenterAgent(BaseAgent):
    name = "document"

    def _readme_path(self) -> Path:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        return workspace / "output" / project / "README.md"

    def contract(self) -> OutputContract:
        return OutputContract(
            output_path=self._readme_path(),
            required_sections=REQUIRED_SECTIONS,
        )

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        output_dir = workspace / "output" / project
        output_dir.mkdir(parents=True, exist_ok=True)

        reprompt = self.config.get("_reprompt", "")
        task = self.config.get("task", "Build software")
        user_msg = (
            f"Task: {task}\n"
            f"Project name: {project}\n"
            "Write README.md using the relative path 'README.md'. "
            "Include ## Overview, ## Features, ## Installation, ## Usage, and ## Testing sections. "
            "Then call finish."
        )
        if reprompt:
            user_msg = f"{reprompt}\n\n{user_msg}"

        cfg = AgentConfig(
            model=self.config.get("model", "qwen3:8b"),
            host=self.config.get("host", "http://localhost:11434"),
            workspace=workspace,
            project_dir=output_dir,
            max_steps=self.config.get("max_steps", DEFAULT_MAX_STEPS),
            auto_approve=True,
        )
        llm = self.config.get("llm") or OllamaClient(host=cfg.host, model=cfg.model)
        loop = AgentLoop(config=cfg, llm=llm)
        memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)
        result = loop.run(task=user_msg, memory=memory)

        readme = self._readme_path()
        if not readme.exists() or not readme.read_text(encoding="utf-8").strip():
            raise ContractViolation(
                f"README.md was not written at {readme}. "
                "The LLM must call write_file with path='README.md'."
            )

        return f"output/{project}/README.md — {result.status}"
