"""Requirements Analyst agent — produces docs/REQUIREMENTS.md."""

from __future__ import annotations

from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent, OutputContract

REQUIRED_SECTIONS = ["## Functional Requirements", "## Non-Functional Requirements"]

SYSTEM_PROMPT = """\
You are a Requirements Analyst. Write docs/REQUIREMENTS.md immediately.

The file MUST contain exactly these two section headers verbatim:
  ## Functional Requirements
  ## Non-Functional Requirements

Steps: call write_file to create docs/REQUIREMENTS.md, then call finish.
Do NOT call update_plan. Do NOT create any other files. Do NOT write code.
"""


class RequirementsAgent(BaseAgent):
    name = "requirements"

    def contract(self) -> OutputContract:
        workspace = Path(self.config.get("workspace", "."))
        return OutputContract(
            output_path=workspace / "docs" / "REQUIREMENTS.md",
            required_sections=REQUIRED_SECTIONS,
        )

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        (workspace / "docs").mkdir(parents=True, exist_ok=True)

        reprompt = self.config.get("_reprompt", "")
        task = self.config.get("task", "Build software")
        user_msg = (
            f"Task: {task}\n"
            "Write docs/REQUIREMENTS.md now with ## Functional Requirements "
            "and ## Non-Functional Requirements sections, then call finish."
        )
        if reprompt:
            user_msg = f"{reprompt}\n\n{user_msg}"

        cfg = AgentConfig(
            model=self.config.get("model", "qwen3:8b"),
            host=self.config.get("host", "http://localhost:11434"),
            workspace=workspace,
            project_dir=workspace,
            max_steps=self.config.get("max_steps", 4),
            auto_approve=True,
        )
        llm = self.config.get("llm") or OllamaClient(host=cfg.host, model=cfg.model)
        loop = AgentLoop(config=cfg, llm=llm)
        memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)
        result = loop.run(task=user_msg, memory=memory)
        return f"docs/REQUIREMENTS.md — {result.status}"
