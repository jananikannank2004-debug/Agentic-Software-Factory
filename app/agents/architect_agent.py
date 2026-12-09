"""Software Architect agent producing docs/DESIGN.md and ArchitectOutput."""

from __future__ import annotations

from app.core.agent_base import BaseAgent
from app.core.memory import RunMemory
from app.models.schemas import ArchitectOutput


class ArchitectAgent(BaseAgent[ArchitectOutput]):
    """Converts approved requirements into modular architecture and file layout."""

    stage_name = "architect"
    prompt_file = "architect.md"
    allowed_tools = ("write_file", "read_file", "list_files")
    output_schema = ArchitectOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        req_text = memory.read_workspace_artifact("docs/REQUIREMENTS.md", max_chars=4000)
        return (
            f"Project Name: {memory.project_name}\n"
            f"Idea: {memory.idea}\n\n"
            f"## Approved Requirements (`docs/REQUIREMENTS.md`)\n{req_text}\n\n"
            "Write `docs/DESIGN.md` with `## Architecture`, `## Components`, "
            "`## File Structure` (canonical relative paths at workspace root, e.g. `__init__.py`, `cli.py`, `tests/test_acceptance.py`), "
            "and a ```mermaid diagram. Then return JSON matching ArchitectOutput."
        )

    async def post_process(self, output: ArchitectOutput, memory: RunMemory) -> ArchitectOutput:
        content = memory.read_workspace_artifact(output.artifact_path, max_chars=50000)
        if not content:
            comps = "\n".join(
                f"- `{c.module}` (**{c.name}**): {c.responsibility}"
                for c in output.components
            )
            files = "\n".join(f"- `{f}`" for f in output.file_structure)
            diagram = output.mermaid_diagram.strip()
            if "```mermaid" not in diagram:
                diagram = f"```mermaid\n{diagram}\n```"
            content = (
                f"# Software Design: {memory.project_name}\n\n"
                f"## Architecture\n{output.architecture_overview}\n\n{diagram}\n\n"
                f"## Components\n{comps or '- Core modules'}\n\n"
                f"## File Structure\n{files}\n"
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
