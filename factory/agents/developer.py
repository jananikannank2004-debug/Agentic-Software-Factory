"""Developer agent — produces source code in output/<project>/."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent, ContractViolation, OutputContract

DEFAULT_MAX_STEPS = 40

SYSTEM_PROMPT = (
    "You are a Developer agent in a software factory pipeline.\n"
    "Your job is to implement the software described in docs/REQUIREMENTS.md and docs/DESIGN.md.\n"
    "\n"
    "Your project root is already set as the working directory.\n"
    "Write ALL files using SHORT RELATIVE paths only, for example:\n"
    "  __init__.py\n"
    "  cli.py\n"
    "  models.py\n"
    "  utils.py\n"
    "  tests/test_cli.py\n"
    "\n"
    "CRITICAL RULES:\n"
    "- Do NOT use 'output/', the project name, or any parent prefix in file paths.\n"
    "- Do NOT create a subdirectory called 'output' or the project name.\n"
    "- Do NOT create a 'venv/' directory.\n"
    "- The ONLY valid top-level names are source .py files, requirements.txt, and tests/.\n"
    "\n"
    "IMPLEMENTATION QUALITY RULES — violations will cause contract failure:\n"
    "- Every function and method MUST have a real body. 'pass' alone is FORBIDDEN.\n"
    "- Do NOT write placeholder comments like '# TODO', '# implement here', '# add logic'.\n"
    "- Do NOT write empty functions or functions that only contain a docstring.\n"
    "- Every module must contain working, executable code — not stubs.\n"
    "- __init__.py MUST contain a real module docstring, not a comment or empty file.\n"
    "\n"
    "Steps you MUST follow in order:\n"
    "1. Read docs/REQUIREMENTS.md and docs/DESIGN.md.\n"
    "2. Call update_plan listing every file you will create "
    "(e.g. __init__.py, cli.py, models.py, utils.py).\n"
    "3. Write each file one at a time using write_file with a short relative path.\n"
    "4. You MUST write at least one application source module beyond __init__.py "
    "(e.g. cli.py, app.py, models.py).\n"
    "5. After writing all files, read each one back to verify it contains real code.\n"
    "6. Do NOT call finish until every file in your plan is written and verified.\n"
    "7. Call finish with a summary listing every file path you created.\n"
)

# Patterns that indicate a file is a placeholder rather than real implementation
_PLACEHOLDER_PATTERNS = [
    re.compile(r"#\s*(TODO|FIXME|implement|add logic|add your|placeholder)", re.IGNORECASE),
    re.compile(r"^\s*pass\s*$", re.MULTILINE),
    re.compile(r"raise\s+NotImplementedError"),
]

# A file is considered real if it has at least this many non-blank, non-comment lines
_MIN_REAL_LINES = 3


def _is_placeholder_file(path: Path) -> bool:
    """Return True if the file appears to be a placeholder with no real implementation."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return True

    # Count non-blank, non-comment, non-docstring lines
    real_lines = [
        ln for ln in content.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and ln.strip() not in ('"""', "'''")
    ]
    if len(real_lines) < _MIN_REAL_LINES:
        return True

    # Check for placeholder patterns
    return any(p.search(content) for p in _PLACEHOLDER_PATTERNS)


def clean_output_dir(output_dir: Path) -> None:
    """Explicitly wipe generated source files, keeping tests/ and cache dirs.

    Call this only when a deliberate fresh start is needed (e.g. a new pipeline
    run via CLI reset). Never call it automatically inside agent retries.
    """
    keep = {".pytest_cache", "__pycache__", "tests"}
    for item in list(output_dir.iterdir()):
        if item.name in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def _has_app_module(output_dir: Path) -> bool:
    """Return True if at least one non-__init__.py .py file exists at the top level."""
    return any(
        f for f in output_dir.glob("*.py")
        if f.name != "__init__.py"
    )


class DeveloperContract(OutputContract):
    """Extended contract: requires __init__.py, at least one app module, and no placeholders."""

    def __init__(self, output_dir: Path) -> None:
        super().__init__(output_path=output_dir / "__init__.py", required_sections=[])
        self._output_dir = output_dir

    def validate(self) -> None:
        # Check __init__.py exists and is non-empty (base behaviour)
        super().validate()

        # Require at least one additional application source module
        if not _has_app_module(self._output_dir):
            raise ContractViolation(
                f"Project at {self._output_dir} contains only __init__.py. "
                "At least one application source module (e.g. cli.py, app.py) is required."
            )

        # Reject placeholder-only implementations
        placeholder_files = [
            f.name for f in self._output_dir.glob("*.py")
            if f.name != "__init__.py" and _is_placeholder_file(f)
        ]
        if placeholder_files:
            raise ContractViolation(
                f"The following modules contain only placeholder code (pass/TODO/empty bodies): "
                f"{placeholder_files}. Write real, working implementations."
            )


class DeveloperAgent(BaseAgent):
    name = "develop"

    def _output_dir(self) -> Path:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        return workspace / "output" / project

    def contract(self) -> DeveloperContract:
        return DeveloperContract(self._output_dir())

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        output_dir = self._output_dir()

        # Never clean automatically — preserve files from previous attempts so
        # the LLM can continue or repair incomplete work on retries.
        output_dir.mkdir(parents=True, exist_ok=True)

        review_gaps = self.config.get("_review_gaps", [])
        reprompt = self.config.get("_reprompt", "")
        task = self.config.get("task", "Build software")

        # List any files already present so the LLM knows what exists on a retry
        existing = sorted(
            f.relative_to(output_dir).as_posix()
            for f in output_dir.rglob("*.py")
            if ".pytest_cache" not in f.parts and "__pycache__" not in f.parts
        )
        existing_note = (
            f"Files already written in a previous attempt: {existing}. "
            "Continue from where you left off — do NOT rewrite files that already exist "
            "unless they are incomplete or incorrect.\n\n"
            if existing else ""
        )

        user_msg = (
            f"{existing_note}"
            f"Task: {task}\n"
            "Write all source files using short relative paths "
            "(e.g. __init__.py, cli.py). "
            "Do NOT prefix paths with 'output/' or the project name. "
            "You MUST create at least one application module beyond __init__.py. "
            "Every function MUST have a real implementation — no 'pass', no TODO comments."
        )
        if review_gaps:
            user_msg = (
                f"Previous review found these gaps: {review_gaps}\n"
                "Fix them in this implementation.\n\n"
            ) + user_msg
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

        py_files = list(output_dir.rglob("*.py"))
        status_note = (
            f" ⚠ hit max_steps={cfg.max_steps}"
            if result.status == "max_steps" else ""
        )
        return (
            f"{output_dir.relative_to(workspace).as_posix()}/ "
            f"({len(py_files)} .py files) — {result.status}{status_note}"
        )
