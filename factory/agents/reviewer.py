"""Reviewer agent — lints code, checks requirement gaps, writes docs/REVIEW.md."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent, ContractViolation, OutputContract, ReviewGap

REQUIRED_SECTIONS = ["## Lint Results", "## Requirements Coverage", "## Verdict"]

SYSTEM_PROMPT = """\
You are a Code Reviewer agent in a software factory pipeline.
Your job is to review the implementation against the requirements and produce docs/REVIEW.md.

You will be given:
- Lint output already collected for you
- The test pass rate (tests already ran)
- The content of docs/REQUIREMENTS.md

Your task:
1. Read docs/REQUIREMENTS.md to understand what was required.
2. Read the source files (e.g. __init__.py, cli.py) to check the implementation.
3. Write docs/REVIEW.md with these EXACT sections:
   ## Lint Results
   ## Requirements Coverage
   ## Verdict
   - Under "## Verdict" write exactly "PASS" if:
     * Tests passed AND
     * Every functional requirement has a corresponding implementation AND
     * No placeholder code (pass-only functions, TODO comments) exists
   - Write "FAIL: <specific reason>" if any of the above are not met.
     Be specific: list which requirements are missing or which files are placeholders.
4. Call finish with a one-line summary.

IMPORTANT: Do NOT write PASS if the source files contain only placeholder code.
Do NOT write PASS if tests passed trivially (assert True only).
Evidence of real implementation is required for PASS.
"""


def _run_linter(project_dir: Path) -> str:
    """Run ruff (preferred) or flake8 (fallback); return combined output."""
    for tool in ("ruff", "flake8"):
        exe = shutil.which(tool)
        if exe:
            cmd = [exe, "check", str(project_dir)] if tool == "ruff" else [exe, str(project_dir)]
            result = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
            )
            return f"[{tool}]\n" + (result.stdout + result.stderr).strip()
    result = subprocess.run(
        [sys.executable, "-m", "pyflakes", str(project_dir)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    return "[pyflakes]\n" + (result.stdout + result.stderr).strip()


def _extract_verdict(review_path: Path) -> str:
    """Return 'PASS', 'FAIL', or 'UNKNOWN' based on the ## Verdict section."""
    text = review_path.read_text(encoding="utf-8")
    in_verdict = False
    for line in text.splitlines():
        if line.strip().startswith("## Verdict"):
            in_verdict = True
            continue
        if in_verdict and line.startswith("##"):
            break
        if in_verdict and line.strip():
            upper = line.strip().upper()
            if upper.startswith("PASS"):
                return "PASS"
            if upper.startswith("FAIL"):
                return "FAIL"
    return "UNKNOWN"


def _extract_gaps(review_path: Path) -> list[str]:
    """Parse FAIL lines from ## Verdict section; return list of gap strings."""
    text = review_path.read_text(encoding="utf-8")
    in_verdict = False
    gaps: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("## Verdict"):
            in_verdict = True
            continue
        if in_verdict and line.startswith("##"):
            break
        if in_verdict and line.strip().upper().startswith("FAIL"):
            after = line.split(":", 1)[1].strip() if ":" in line else line.strip()
            gaps.extend(g.strip() for g in after.split(",") if g.strip())
    return gaps


class ReviewerAgent(BaseAgent):
    name = "review"

    def contract(self) -> OutputContract:
        workspace = Path(self.config.get("workspace", "."))
        return OutputContract(
            output_path=workspace / "docs" / "REVIEW.md",
            required_sections=REQUIRED_SECTIONS,
        )

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        output_dir = workspace / "output" / project
        (workspace / "docs").mkdir(parents=True, exist_ok=True)

        lint_output = _run_linter(output_dir) if output_dir.exists() else "[lint] output dir not found"
        test_rate = self.state.get_stage("test").get("test_pass_rate", "unknown")

        reprompt = self.config.get("_reprompt", "")
        task = self.config.get("task", "Build software")
        user_msg = (
            f"Task: {task}\n\n"
            f"Test results: {test_rate} tests passed.\n\n"
            f"Lint output:\n```\n{lint_output}\n```\n\n"
            "Review the implementation carefully. Write docs/REVIEW.md.\n"
            "Write PASS only if there is real, working implementation code.\n"
            "Write FAIL: <reason> if source files contain placeholders or missing features."
        )
        if reprompt:
            user_msg = f"{reprompt}\n\n{user_msg}"

        cfg = AgentConfig(
            model=self.config.get("model", "qwen3:8b"),
            host=self.config.get("host", "http://localhost:11434"),
            workspace=workspace,
            project_dir=output_dir,
            max_steps=self.config.get("max_steps", 6),
            auto_approve=True,
        )
        llm = self.config.get("llm") or OllamaClient(host=cfg.host, model=cfg.model)
        loop = AgentLoop(config=cfg, llm=llm)
        memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)
        loop.run(task=user_msg, memory=memory)

        review_path = workspace / "docs" / "REVIEW.md"
        if not review_path.exists():
            raise ContractViolation("docs/REVIEW.md was not written by the reviewer.")

        verdict = _extract_verdict(review_path)
        if verdict == "FAIL":
            gaps = _extract_gaps(review_path)
            raise ReviewGap(gaps if gaps else ["Review verdict was FAIL — see docs/REVIEW.md"])

        return "docs/REVIEW.md — review complete (PASS)"
