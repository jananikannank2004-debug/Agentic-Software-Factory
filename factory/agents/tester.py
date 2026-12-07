"""Tester agent — writes pytest tests from acceptance criteria and runs them."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

from agent.config import AgentConfig
from agent.llm import OllamaClient
from agent.loop import AgentLoop
from agent.memory import ConversationMemory
from factory.contracts import BaseAgent, ContractViolation, OutputContract

REQUIRED_SECTIONS = ["import pytest", "def test_"]

SYSTEM_PROMPT = """\
You are a Test Engineer. Write tests/test_acceptance.py immediately.

Your project root is already set as the working directory.
Use the relative path: tests/test_acceptance.py

The file MUST contain:
- import pytest
- at least one def test_ function
- every test function MUST have at least one assert statement (no pass-only stubs)
- tests MUST import and call the actual application modules (e.g. from cli import ...)
- tests MUST verify real observable behaviour with specific expected values
- assert True and assert False are FORBIDDEN — they prove nothing

Steps:
1. Read docs/REQUIREMENTS.md to get acceptance criteria.
2. Read the source files (e.g. __init__.py, cli.py, models.py) to understand the API.
3. Write tests/test_acceptance.py with one test per acceptance criterion.
   Each test must: import the module, call a function, assert a specific result.
4. Call finish.

Do NOT call update_plan. Do NOT modify source files.
"""


def _run_pytest(test_file: Path, project_dir: Path, timeout: int = 60) -> tuple[int, int, str]:
    """Run pytest on test_file; return (passed, total, output)."""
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
    return passed, total, output


# Trivial assertions that prove nothing about the application
_TRIVIAL_ASSERT = re.compile(
    r"assert\s+(True|False|None|0|1|\"[^\"]*\"|'[^']*')\s*$",
    re.MULTILINE,
)


def _validate_has_real_tests(test_file: Path) -> None:
    """Raise ContractViolation if tests are trivial or don't exercise the application."""
    content = test_file.read_text(encoding="utf-8")

    # Split into individual test functions
    test_fns = re.findall(r"(def test_\w+.*?)(?=\ndef |\Z)", content, re.DOTALL)
    if not test_fns:
        raise ContractViolation(
            "tests/test_acceptance.py has no test functions. "
            "Write tests that verify application behaviour."
        )

    real_tests = []
    for fn in test_fns:
        # Must have at least one assert
        if "assert" not in fn:
            continue
        # Must not consist entirely of trivial assertions
        asserts_in_fn = re.findall(r"assert\s+.+", fn)
        trivial = [a for a in asserts_in_fn if _TRIVIAL_ASSERT.search(a)]
        if asserts_in_fn and len(trivial) < len(asserts_in_fn):
            real_tests.append(fn)

    if not real_tests:
        raise ContractViolation(
            "tests/test_acceptance.py contains only trivial assertions (assert True / assert False). "
            "Tests must import and exercise the application with specific expected values."
        )

    # Must import something from the application (not just pytest).
    # Walk the full AST so indented imports inside test functions are also found.
    try:
        tree = ast.parse(content)
    except SyntaxError:
        raise ContractViolation(
            "tests/test_acceptance.py contains a syntax error and cannot be parsed."
        )
    app_imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (
            # ast.Import: names like [alias(name='cli')]
            (isinstance(node, ast.Import) and any(a.name != "pytest" for a in node.names))
            # ast.ImportFrom: module like 'cli' or 'models'
            or (isinstance(node, ast.ImportFrom) and node.module != "pytest")
        )
    ]
    if not app_imports:
        raise ContractViolation(
            "tests/test_acceptance.py does not import any application module. "
            "Tests must import and call the actual application code."
        )


class TesterAgent(BaseAgent):
    name = "test"

    def _test_file(self) -> Path:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        return workspace / "output" / project / "tests" / "test_acceptance.py"

    def contract(self) -> OutputContract:
        return OutputContract(
            output_path=self._test_file(),
            required_sections=REQUIRED_SECTIONS,
        )

    def run(self) -> str:
        workspace = Path(self.config.get("workspace", ".")).resolve()
        project = self.config.get("project", "project")
        output_dir = workspace / "output" / project
        test_file = self._test_file()
        test_file.parent.mkdir(parents=True, exist_ok=True)

        reprompt = self.config.get("_reprompt", "")
        task = self.config.get("task", "Build software")
        user_msg = (
            f"Task: {task}\n"
            "Write tests/test_acceptance.py with real assert statements. "
            "Do NOT prefix the path with 'output/' or the project name."
        )
        if reprompt:
            user_msg = f"{reprompt}\n\n{user_msg}"

        cfg = AgentConfig(
            model=self.config.get("model", "qwen3:8b"),
            host=self.config.get("host", "http://localhost:11434"),
            workspace=workspace,
            project_dir=output_dir,
            max_steps=self.config.get("max_steps", 8),
            auto_approve=True,
        )
        llm = self.config.get("llm") or OllamaClient(host=cfg.host, model=cfg.model)
        loop = AgentLoop(config=cfg, llm=llm)
        memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)
        loop.run(task=user_msg, memory=memory)

        if test_file.exists():
            _validate_has_real_tests(test_file)
            passed, total, _out = _run_pytest(test_file, output_dir)
            rate = f"{passed}/{total}" if total else "0/0"
            self.state.set_test_pass_rate("test", rate)
            return f"tests/test_acceptance.py — {rate} tests passed"
        return "tests/test_acceptance.py — written (not yet run)"
