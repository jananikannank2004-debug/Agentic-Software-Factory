"""Requirements Analyst agent producing docs/REQUIREMENTS.md and RequirementsOutput."""

from __future__ import annotations

from app.core.agent_base import BaseAgent
from app.core.memory import RunMemory
from app.models.schemas import RequirementsOutput


class RequirementsAgent(BaseAgent[RequirementsOutput]):
    """Analyzes a plain-English idea into structured functional/NFR specifications."""

    stage_name = "requirements"
    prompt_file = "requirements.md"
    allowed_tools = ("write_file", "list_files", "read_file")
    output_schema = RequirementsOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        return (
            f"Project Name: {memory.project_name}\n"
            f"User Idea:\n{memory.idea}\n\n"
            "Write `docs/REQUIREMENTS.md` containing:\n"
            "- ## Functional Requirements\n"
            "- ## Non-Functional Requirements\n"
            "- ## User Roles\n"
            "- ## Acceptance Criteria\n"
            "Then return the JSON matching RequirementsOutput."
        )

    async def post_process(self, output: RequirementsOutput, memory: RunMemory) -> RequirementsOutput:
        content = memory.read_workspace_artifact(output.artifact_path, max_chars=50000)
        if not content:
            # Synthesize markdown fallback from structured output so artifact is always persisted.
            roles = "\n".join(f"- {r}" for r in output.user_roles) or "- End User"
            frs = "\n".join(f"- {r}" for r in output.functional_requirements)
            nfrs = "\n".join(f"- {r}" for r in output.non_functional_requirements)
            acs = "\n".join(f"- {a}" for a in output.acceptance_criteria)
            content = (
                f"# Requirements: {memory.project_name}\n\n"
                f"## Summary\n{output.summary}\n\n"
                f"## User Roles\n{roles}\n\n"
                f"## Functional Requirements\n{frs}\n\n"
                f"## Non-Functional Requirements\n{nfrs}\n\n"
                f"## Acceptance Criteria\n{acs}\n"
            )
            await memory.save_artifact(
                self.stage_name,
                output.artifact_path,
                content,
                content_type="text/markdown",
                write_to_disk=True,
            )
        else:
            await memory.save_artifact(
                self.stage_name,
                output.artifact_path,
                content,
                content_type="text/markdown",
                write_to_disk=False,
            )
        return output
