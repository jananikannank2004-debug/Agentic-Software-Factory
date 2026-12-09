"""Documentation agent generating workspace README.md and DocsOutput."""

from __future__ import annotations

from app.core.agent_base import BaseAgent
from app.core.memory import RunMemory
from app.models.schemas import DocsOutput


class DocsAgent(BaseAgent[DocsOutput]):
    """Inspects verified workspace code/tests and generates README.md."""

    stage_name = "docs"
    prompt_file = "docs.md"
    allowed_tools = ("list_files", "read_file", "write_file")
    output_schema = DocsOutput

    async def build_task_prompt(self, memory: RunMemory) -> str:
        coder_out = memory.get_stage_output("coder")
        files_list = ", ".join(coder_out.get("files_created", [])) or "(use list_files)"
        entry_point = coder_out.get("entry_point", "cli.py")
        return (
            f"Project Name: {memory.project_name}\n"
            f"Idea: {memory.idea}\n"
            f"Implemented Files: {files_list}\n"
            f"Entry Point: {entry_point}\n\n"
            "Inspect the workspace files, write `README.md` at workspace root with sections "
            "`## Overview`, `## Features`, `## Installation`, `## Usage`, and `## Testing`, "
            "then return JSON matching DocsOutput."
        )

    async def post_process(self, output: DocsOutput, memory: RunMemory) -> DocsOutput:
        content = memory.read_workspace_artifact(output.artifact_path, max_chars=50000)
        if not content:
            coder_out = memory.get_stage_output("coder")
            entry = coder_out.get("entry_point", "cli.py")
            content = (
                f"# {memory.project_name}\n\n"
                f"## Overview\n{memory.idea}\n\n"
                f"## Features\n- Implemented modular Python CLI/application modules.\n\n"
                f"## Installation\n```bash\npip install -r requirements.txt  # if applicable\n```\n\n"
                f"## Usage\n```bash\npython {entry} --help\n```\n\n"
                f"## Testing\n```bash\npytest tests/ -v\n```\n"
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
