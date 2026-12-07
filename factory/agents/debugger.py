"""Debugger agent — reads failing tracebacks, patches code, re-runs tests (max 5 loops)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent

MAX_DEBUG_LOOPS = 5

SYSTEM_PROMPT = """\
You are a Debugger agent in a software factory pipeline.
You will be given a pytest failure traceback and the relevant source files.
Your job is to fix the bugs so all tests pass.

Rules:
1. Call update_plan with your steps.
2. Read the failing test file and the source file(s) mentioned in the traceback.
3. Use edit_file (or write_file for full rewrites) to fix the root cause.
4. Do NOT delete tests. Do NOT change test assertions unless they are provably wrong.
5. After each fix the loop auto-runs pytest. Stop when all tests pass.
6. Call finish with a summary of what was fixed.
"""


def _run_pytest(test_file: Path, project_dir: Path, timeout: int = 60) -> tuple[bool, int, int, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-v", "--tb=short", "--no-header"],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    output = (result.stdout + result.stderr).strip()
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", output))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", output))
    total = passed + failed
    return result.returncode == 0, passed, total, output


class DebuggerAgent(BaseAgent):
    name = "debug"

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        output_dir = workspace / "output" / project
        test_file = output_dir / "tests" / "test_acceptance.py"

        if not test_file.exists():
            return "debug skipped — no test file found"

        all_pass, passed, total, tb = _run_pytest(test_file, output_dir)
        if all_pass:
            rate = f"{passed}/{total}"
            self.state.set_test_pass_rate("debug", rate)
            return f"debug skipped — all {total} tests already passing"

        cfg = AgentConfig(
            model=self.config.get("model", "qwen3:8b"),
            host=self.config.get("host", "http://localhost:11434"),
            workspace=workspace,
            project_dir=output_dir,
            max_steps=self.config.get("max_steps", 20),
            auto_approve=True,
        )
        llm = self.config.get("llm") or OllamaClient(host=cfg.host, model=cfg.model)

        for loop in range(1, MAX_DEBUG_LOOPS + 1):
            user_msg = (
                f"Debug loop {loop}/{MAX_DEBUG_LOOPS}.\n"
                f"Pytest output (exit non-zero):\n{tb}\n\n"
                f"Fix the failures. Project dir: output/{project}/"
            )
            loop_cfg = AgentConfig(
                model=cfg.model,
                host=cfg.host,
                workspace=workspace,
                project_dir=output_dir,
                max_steps=cfg.max_steps,
                auto_approve=True,
            )
            loop_agent = AgentLoop(config=loop_cfg, llm=llm)
            memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)
            loop_agent.run(task=user_msg, memory=memory)

            all_pass, passed, total, tb = _run_pytest(test_file, output_dir)
            if all_pass:
                break

        rate = f"{passed}/{total}"
        self.state.set_test_pass_rate("debug", rate)
        return f"debug complete — {rate} tests passing after {loop} loop(s)"
