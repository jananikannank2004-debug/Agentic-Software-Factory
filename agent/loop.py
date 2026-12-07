"""Core CodeForge agent loop with planning, fallback retries, and self-correction."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent.config import AgentConfig
from agent.llm import BaseLLMClient, ToolCall
from agent.logger import RunLogger
from agent.memory import ConversationMemory, PlanState
from agent.prompts import build_fallback_instructions, build_system_prompt
from agent.safety import truncate_output
from agent.tools import ToolContext, ToolRegistry, create_default_registry
from agent.tools.execution import build_pytest_args, discover_target_test_files


@dataclass
class AgentEvent:
    """Lightweight UI callback event emitted during an agent run."""

    kind: str  # step_start | thought | tool_call | tool_result | plan | verification | final | error
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Final outcome of a single `AgentLoop.run(task)` execution."""

    status: str  # finished | max_steps | max_retries | error
    summary: str
    steps_used: int
    self_corrections: int
    log_path: Path | None = None
    plan: list[str] = field(default_factory=list)


class AgentLoop:
    """Orchestrates LLM calls, tool execution, memory, and self-correction."""

    def __init__(
        self,
        config: AgentConfig,
        llm: BaseLLMClient,
        registry: ToolRegistry | None = None,
        confirm_fn: Callable[[str, str], bool] | None = None,
        event_callback: Callable[[AgentEvent], None] | None = None,
        logger: RunLogger | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.registry = registry or create_default_registry()
        self.confirm_fn = confirm_fn
        self.event_callback = event_callback
        self.logger = logger

    def _emit(self, kind: str, **data: Any) -> None:
        if self.event_callback is not None:
            self.event_callback(AgentEvent(kind=kind, data=data))
        if self.logger is not None:
            self.logger.log(kind, **data)

    @staticmethod
    def _extract_failure_diagnosis(output: str) -> str:
        """Pull the most informative error line(s) to help small models spot root causes."""
        key_prefixes = ("E   ", "FAILED ", "ERROR ", "SyntaxError", "ImportError", "ModuleNotFoundError", "NameError", "AssertionError")
        highlights = [
            line.strip()
            for line in output.splitlines()
            if line.strip().startswith(key_prefixes)
        ]
        if not highlights:
            return ""
        return "Root-cause clue(s): " + " | ".join(highlights[:3])

    def _run_auto_verification(self, ctx: ToolContext) -> tuple[bool, str]:
        """Verify modified Python files via syntax check and target-scoped pytest."""
        target_dir = (ctx.project_dir or ctx.workspace).resolve()
        py_modified = sorted(p for p in ctx.modified_files if p.suffix == ".py" and p.exists())
        for py_file in py_modified:
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(py_file)],
                cwd=str(target_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.config.shell_timeout,
            )
            if proc.returncode != 0:
                rel = py_file.relative_to(target_dir).as_posix() if py_file.is_relative_to(target_dir) else py_file.name
                err = (proc.stderr or proc.stdout).strip()
                msg = f"SYNTAX CHECK FAILED for {rel}:\n{truncate_output(err, self.config.max_output_chars)}"
                ctx.last_verification = {"passed": False, "command": f"py_compile {rel}", "output": msg}
                return False, msg

        test_files = discover_target_test_files(
            project_dir=target_dir,
            workspace=ctx.workspace,
            modified_files=ctx.modified_files,
        )
        if test_files:
            cmd = build_pytest_args(target_dir, test_files)
            proc = subprocess.run(
                cmd,
                cwd=str(target_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.config.shell_timeout,
            )
            combined = "\n".join(p for p in [proc.stdout.strip(), proc.stderr.strip()] if p)
            truncated = truncate_output(combined or "(no output)", self.config.max_output_chars)
            passed = proc.returncode == 0
            ctx.last_verification = {
                "passed": passed,
                "command": " ".join(cmd),
                "exit_code": proc.returncode,
                "output": truncated,
            }
            if passed:
                ctx.modified_files.clear()
                return True, f"AUTO-TEST PASSED (pytest exit 0):\n{truncated}"
            clue = self._extract_failure_diagnosis(truncated)
            clue_line = f"\n{clue}" if clue else ""
            return False, f"AUTO-TEST FAILED (pytest exit {proc.returncode}):{clue_line}\n{truncated}"

        # No test suite exists yet, but syntax checks succeeded.
        ctx.modified_files.clear()
        return True, "AUTO-CHECK PASSED: Python syntax verified (no pytest files found yet)."

    def run(self, task: str, memory: ConversationMemory | None = None) -> AgentResult:
        """Execute the full agent loop for a user task."""
        workspace = self.config.workspace
        project_dir = (self.config.project_dir or workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        project_dir.mkdir(parents=True, exist_ok=True)

        plan = PlanState()
        ctx = ToolContext(
            workspace=workspace,
            project_dir=project_dir,
            config=self.config,
            confirm_fn=self.confirm_fn,
            plan_state=plan,
        )

        system_prompt = build_system_prompt(
            workspace,
            max_retries=self.config.max_retries,
            project_dir=project_dir,
        )
        if memory is None:
            memory = ConversationMemory(system_prompt=system_prompt, token_budget=self.config.token_budget)
        memory.add_message({"role": "user", "content": task})

        ollama_tools = self.registry.to_ollama_schemas()
        fallback_instructions = build_fallback_instructions(self.registry.to_prompt_description())

        self._emit(
            "run_start",
            task=task,
            model=self.config.model,
            workspace=str(workspace),
            project_dir=str(project_dir),
        )

        json_retry_count = 0
        self_correction_attempts = 0
        failed_call_counts: dict[str, int] = {}
        last_verify_signature: str | None = None

        for step in range(1, self.config.max_steps + 1):
            self._emit("step_start", step=step, max_steps=self.config.max_steps)

            messages = memory.build_messages(plan=plan, llm=self.llm)
            response = self.llm.chat(
                messages=messages,
                tools=ollama_tools,
                fallback_instructions=fallback_instructions,
            )

            self._emit(
                "llm_response",
                step=step,
                duration_s=response.duration_s,
                used_fallback=response.used_fallback,
                thought=response.thought,
                content=response.content,
                tool_calls=[{"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls],
            )
            if response.thought:
                self._emit("thought", step=step, thought=response.thought)

            # Handle malformed JSON in fallback mode with clear format/field guidance.
            if response.parse_error:
                json_retry_count += 1
                memory.add_message({"role": "assistant", "content": response.content})
                if json_retry_count > self.config.json_fallback_retries:
                    err_msg = (
                        f"Exceeded {self.config.json_fallback_retries} JSON parse retries: "
                        f"{response.parse_error}"
                    )
                    self._emit("error", step=step, message=err_msg)
                    return AgentResult(
                        status="error",
                        summary=err_msg,
                        steps_used=step,
                        self_corrections=self_correction_attempts,
                        log_path=self.logger.log_path if self.logger else None,
                        plan=plan.render().splitlines(),
                    )
                valid_names = ", ".join(self.registry.names())
                retry_hint = (
                    f"ERROR: {response.parse_error} "
                    f"(Attempt {json_retry_count}/{self.config.json_fallback_retries}).\n"
                    f"Valid tools: {valid_names}\n"
                    'Reply ONLY with one complete, valid JSON object with balanced braces:\n'
                    '{"tool": "<tool_name>", "args": {...}}'
                )
                memory.add_message({"role": "user", "content": retry_hint})
                self._emit("error", step=step, message=retry_hint)
                continue

            json_retry_count = 0

            # Record assistant turn cleanly in memory.
            assistant_record: dict[str, Any] = {"role": "assistant", "content": response.content}
            if response.tool_calls and not response.used_fallback:
                assistant_record["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in response.tool_calls
                ]
            memory.add_message(assistant_record)

            # Case A: Model returned no tool calls -> either plain final answer or missing verification.
            if not response.tool_calls:
                if ctx.modified_files:
                    passed, verify_out = self._run_auto_verification(ctx)
                    self._emit("verification", step=step, passed=passed, output=verify_out)
                    if not passed:
                        self_correction_attempts += 1
                        if self_correction_attempts > self.config.max_retries:
                            summary = f"Stopped after {self.config.max_retries} failed self-correction attempts.\n{verify_out}"
                            self._emit("final", status="max_retries", summary=summary)
                            return AgentResult(
                                status="max_retries",
                                summary=summary,
                                steps_used=step,
                                self_corrections=self_correction_attempts,
                                log_path=self.logger.log_path if self.logger else None,
                                plan=plan.render().splitlines(),
                            )
                        memory.add_message(
                            {
                                "role": "user",
                                "content": (
                                    f"Verification failed (self-correction {self_correction_attempts}/{self.config.max_retries}). "
                                    f"Fix the errors before finishing:\n{verify_out}"
                                ),
                            }
                        )
                        continue

                summary = response.content or "Completed."
                self._emit("final", status="finished", summary=summary)
                return AgentResult(
                    status="finished",
                    summary=summary,
                    steps_used=step,
                    self_corrections=self_correction_attempts,
                    log_path=self.logger.log_path if self.logger else None,
                    plan=plan.render().splitlines(),
                )

            # Case B: Execute every returned tool call in sequence.
            finish_summary: str | None = None
            for tc in response.tool_calls:
                self._emit("tool_call", step=step, tool=tc.name, args=tc.arguments)

                if tc.name == "finish":
                    # Gate `finish` on passing verification whenever code was modified.
                    if ctx.modified_files:
                        passed, verify_out = self._run_auto_verification(ctx)
                        self._emit("verification", step=step, passed=passed, output=verify_out)
                        if not passed:
                            self_correction_attempts += 1
                            if self_correction_attempts > self.config.max_retries:
                                result_text = (
                                    f"MAX RETRIES EXCEEDED ({self.config.max_retries}). "
                                    f"Last failure:\n{verify_out}"
                                )
                                self._append_tool_result(memory, tc, result_text, response.used_fallback)
                                self._emit("final", status="max_retries", summary=result_text)
                                return AgentResult(
                                    status="max_retries",
                                    summary=result_text,
                                    steps_used=step,
                                    self_corrections=self_correction_attempts,
                                    log_path=self.logger.log_path if self.logger else None,
                                    plan=plan.render().splitlines(),
                                )
                            blocked_msg = (
                                f"FINISH BLOCKED (self-correction {self_correction_attempts}/{self.config.max_retries}): "
                                f"Tests/checks failed after your edits. Fix the failures and re-run tests before calling finish:\n{verify_out}"
                            )
                            self._emit("tool_result", step=step, tool=tc.name, result=blocked_msg)
                            self._append_tool_result(memory, tc, blocked_msg, response.used_fallback)
                            continue

                    finish_summary = str(tc.arguments.get("summary") or "Task completed.")
                    result_text = f"OK: {finish_summary}"
                    self._emit("tool_result", step=step, tool=tc.name, result=result_text)
                    self._append_tool_result(memory, tc, result_text, response.used_fallback)
                    continue

                started = time.perf_counter()
                result_text = self.registry.execute(tc.name, tc.arguments, ctx)
                tool_duration = round(time.perf_counter() - started, 3)

                call_sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, default=str)}"
                if result_text.startswith(("ERROR", "TESTS FAILED", "FAILED")):
                    failed_call_counts[call_sig] = failed_call_counts.get(call_sig, 0) + 1
                    if failed_call_counts[call_sig] >= 2:
                        result_text += (
                            "\n\n[LOOP DETECTED] You already tried this exact failing tool call. "
                            "Do NOT repeat it. Inspect the file with read_file, identify the root cause, "
                            "and try a genuinely different action or fix."
                        )

                if tc.name == "update_plan" and result_text.startswith("OK:"):
                    self._emit("plan", step=step, plan=plan.render())

                # Key self-correction hook: automatically verify after code writes/edits.
                if tc.name in {"write_file", "edit_file"} and result_text.startswith("OK:"):
                    raw_target = str(tc.arguments.get("path", ""))
                    if raw_target.endswith(".py"):
                        passed, verify_out = self._run_auto_verification(ctx)
                        self._emit("verification", step=step, passed=passed, output=verify_out)
                        if not passed:
                            self_correction_attempts += 1
                            verify_sig = verify_out.splitlines()[0] if verify_out else ""
                            repeat_hint = ""
                            if verify_sig and verify_sig == last_verify_signature:
                                repeat_hint = (
                                    "\n[ROOT-CAUSE NOTICE] The exact same verification error occurred again. "
                                    "Inspect the failing file with read_file and fix the underlying bug instead "
                                    "of repeating the previous edit."
                                )
                            last_verify_signature = verify_sig
                            result_text = (
                                f"{result_text}\n\n{verify_out}{repeat_hint}\n"
                                f"[Self-correction {self_correction_attempts}/{self.config.max_retries}: "
                                "Read the error above and fix the root cause.]"
                            )
                            if self_correction_attempts > self.config.max_retries:
                                self._emit("tool_result", step=step, tool=tc.name, duration_s=tool_duration, result=result_text)
                                self._append_tool_result(memory, tc, result_text, response.used_fallback)
                                self._emit("final", status="max_retries", summary=result_text)
                                return AgentResult(
                                    status="max_retries",
                                    summary=f"Exceeded max self-correction retries ({self.config.max_retries}).\n{verify_out}",
                                    steps_used=step,
                                    self_corrections=self_correction_attempts,
                                    log_path=self.logger.log_path if self.logger else None,
                                    plan=plan.render().splitlines(),
                                )
                        else:
                            last_verify_signature = None
                            result_text = f"{result_text}\n\n{verify_out}"

                self._emit("tool_result", step=step, tool=tc.name, duration_s=tool_duration, result=result_text)
                self._append_tool_result(memory, tc, result_text, response.used_fallback)

            if finish_summary is not None:
                self._emit("final", status="finished", summary=finish_summary)
                return AgentResult(
                    status="finished",
                    summary=finish_summary,
                    steps_used=step,
                    self_corrections=self_correction_attempts,
                    log_path=self.logger.log_path if self.logger else None,
                    plan=plan.render().splitlines(),
                )

        max_msg = f"Reached max_steps={self.config.max_steps} without finishing."
        self._emit("final", status="max_steps", summary=max_msg)
        return AgentResult(
            status="max_steps",
            summary=max_msg,
            steps_used=self.config.max_steps,
            self_corrections=self_correction_attempts,
            log_path=self.logger.log_path if self.logger else None,
            plan=plan.render().splitlines(),
        )

    @staticmethod
    def _append_tool_result(
        memory: ConversationMemory,
        tc: ToolCall,
        result_text: str,
        used_fallback: bool,
    ) -> None:
        """Append tool output in native `tool` role or `user` observation for fallback models."""
        if used_fallback:
            memory.add_message({"role": "user", "content": f"Tool `{tc.name}` result:\n{result_text}"})
        else:
            memory.add_message({"role": "tool", "tool_name": tc.name, "content": result_text})
