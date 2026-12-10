"""Async ReAct BaseAgent: system prompt loading, tool-calling loop, Pydantic output validation."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.events import EventBus
from app.core.llm_client import LLMClient, extract_json_object, split_thought_and_text
from app.core.memory import ConversationHistory, RunMemory
from app.tools import file_tools, shell_tool, test_runner

logger = logging.getLogger(__name__)

_FENCE_STRIP_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

DEFAULT_STAGE_MAX_ITERATIONS: dict[str, int] = {
    "requirements": 6,
    "architect": 6,
    "coder": 25,
    "tester": 15,
    "debugger": 15,
    "reviewer": 8,
    "docs": 8,
}

OutputT = TypeVar("OutputT", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class ToolDefinition:
    """Async callable tool registered for agent use."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], Path], Awaitable[str]]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def build_tool_catalog(timeout_s: int = 30, max_output_chars: int = 12000) -> dict[str, ToolDefinition]:
    """Assemble the complete catalog of sandboxed async tools."""

    async def _list_files(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.list_files(
            ws,
            path=str(args.get("path", ".")),
            max_depth=int(args.get("max_depth", 3)),
        )

    async def _read_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.read_file(
            ws,
            path=str(args["path"]),
            start_line=int(args.get("start_line", 1)),
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            max_chars=max_output_chars,
        )

    async def _write_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.write_file(ws, path=str(args["path"]), content=str(args["content"]))

    async def _patch_file(args: dict[str, Any], ws: Path) -> str:
        return await file_tools.patch_file(
            ws,
            path=str(args["path"]),
            old_text=str(args["old_text"]),
            new_text=str(args["new_text"]),
        )

    async def _run_shell(args: dict[str, Any], ws: Path) -> str:
        return await shell_tool.run_shell(
            ws,
            command=str(args["command"]),
            timeout=timeout_s,
            max_output_chars=max_output_chars,
        )

    async def _run_pytest(args: dict[str, Any], ws: Path) -> str:
        paths = args.get("test_paths")
        res = await test_runner.run_pytest(
            ws,
            test_paths=list(paths) if isinstance(paths, list) else None,
            timeout=timeout_s,
            max_output_chars=max_output_chars,
        )
        return (
            f"PYTEST exit={res.exit_code} passed={res.passed} failed={res.failed} "
            f"errors={res.errors} total={res.total} files={res.test_files}\n{res.output}"
        )

    defs = [
        ToolDefinition(
            name="list_files",
            description="List files and subdirectories inside the project workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                    "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 3)"},
                },
                "required": [],
            },
            handler=_list_files,
        ),
        ToolDefinition(
            name="read_file",
            description="Read a UTF-8 file in the workspace with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line"},
                },
                "required": ["path"],
            },
            handler=_read_file,
        ),
        ToolDefinition(
            name="write_file",
            description="Create or overwrite a file in the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative destination file path"},
                    "content": {"type": "string", "description": "Full text content"},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
        ToolDefinition(
            name="patch_file",
            description="Replace a unique exact snippet inside an existing workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative existing file path"},
                    "old_text": {"type": "string", "description": "Exact existing snippet"},
                    "new_text": {"type": "string", "description": "Replacement snippet"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=_patch_file,
        ),
        ToolDefinition(
            name="run_shell",
            description="Run an allowlisted verification command inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Allowlisted command (python, pytest, ruff, ls, ...)"},
                },
                "required": ["command"],
            },
            handler=_run_shell,
        ),
        ToolDefinition(
            name="run_pytest",
            description="Run pytest scoped exclusively to the run workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "test_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional relative test paths",
                    },
                },
                "required": [],
            },
            handler=_run_pytest,
        ),
    ]
    return {d.name: d for d in defs}


class StageExecutionError(RuntimeError):
    """Raised when an agent fails contract validation or exceeds iteration bounds."""


class BaseAgent(ABC, Generic[OutputT]):
    """Abstract ReAct agent executing a bounded tool loop and returning a Pydantic model."""

    stage_name: str
    prompt_file: str
    allowed_tools: tuple[str, ...]
    output_schema: type[OutputT]

    def __init__(
        self,
        llm: LLMClient,
        events: EventBus,
        max_iterations: int | None = None,
        tool_timeout_s: int = 30,
    ) -> None:
        self.llm = llm
        self.events = events
        stage = getattr(self, "stage_name", "")
        self.max_iterations = (
            max_iterations
            if max_iterations is not None
            else DEFAULT_STAGE_MAX_ITERATIONS.get(stage, 6)
        )
        self._catalog = build_tool_catalog(timeout_s=tool_timeout_s)
        self.tools = {
            name: self._catalog[name]
            for name in self.allowed_tools
            if name in self._catalog
        }

    def load_system_prompt(self) -> str:
        """Load the stage prompt markdown file from `app/prompts/`."""
        path = PROMPTS_DIR / self.prompt_file
        if not path.exists():
            raise FileNotFoundError(f"Prompt template missing: {path}")
        base_prompt = path.read_text(encoding="utf-8").strip()
        schema_json = json.dumps(self.output_schema.model_json_schema(), indent=2)
        tool_names = ", ".join(self.tools.keys()) or "(none)"
        return (
            f"{base_prompt}\n\n"
            f"## Allowed Tools\n{tool_names}\n\n"
            "## Final Response Contract\n"
            "When you have completed all file edits/checks, reply with ONLY valid JSON "
            f"matching this Pydantic schema:\n```json\n{schema_json}\n```"
        )

    @abstractmethod
    async def build_task_prompt(self, memory: RunMemory) -> str:
        """Construct the initial user message for this stage using shared memory."""

    async def post_process(self, output: OutputT, memory: RunMemory) -> OutputT:
        """Optional hook for deterministic post-checks, test runs, or artifact DB sync."""
        return output

    @staticmethod
    def _tolerant_parse_json(raw_text: str) -> dict[str, Any] | None:
        """Strip ```json fences / <think> blocks and extract the first JSON object."""
        _, cleaned = split_thought_and_text(raw_text or "")
        if not cleaned:
            return None
        stripped = _FENCE_STRIP_RE.sub("", cleaned.strip()).strip()
        for candidate in (stripped, cleaned):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return extract_json_object(cleaned)

    @staticmethod
    def _tool_signature(name: str, arguments: dict[str, Any]) -> tuple[str, str, str]:
        """Fingerprint tool name + target path + content so only identical repeats trigger loop detection."""
        args = arguments if isinstance(arguments, dict) else {}
        path = str(args.get("path") or "").strip()
        if "content" in args:
            body = str(args["content"])
        elif "old_text" in args or "new_text" in args:
            body = f"{args.get('old_text', '')}=>{args.get('new_text', '')}"
        else:
            body = json.dumps(args, sort_keys=True, default=str)
        body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return (name, path, body_hash)

    def _iter_label(self, step: int) -> str:
        return f"{self.stage_name} {step}/{self.max_iterations}"

    async def _finalize_output(
        self,
        validated: OutputT,
        memory: RunMemory,
        *,
        step: int,
        provider: str,
        model: str,
        cached: bool,
        allow_partial_coder: bool = False,
    ) -> OutputT:
        iter_label = self._iter_label(step)
        try:
            validated = await self.post_process(validated, memory)
        except StageExecutionError as exc:
            if not (allow_partial_coder and self.stage_name == "coder"):
                raise
            logger.warning(
                "Coder stage hit limit with repairable issue (%s); keeping partial files for Tester/Debugger.",
                exc,
            )
            if hasattr(validated, "notes"):
                existing_notes = str(getattr(validated, "notes", "") or "").strip()
                warn_note = f"Warning: {exc}"
                if warn_note not in existing_notes:
                    combined = f"{existing_notes} {warn_note}".strip()
                    validated = validated.model_copy(update={"notes": combined})
            await memory.sync_workspace_files_to_db(self.stage_name, ignore_prefixes=("docs/", "tests/"))

        dumped = validated.model_dump()
        memory.record_stage_output(self.stage_name, dumped)
        await self.events.emit(
            memory.run_id,
            self.stage_name,
            "output",
            step=step,
            max_iterations=self.max_iterations,
            iteration=iter_label,
            provider=provider,
            model=model,
            cached=cached,
            output=dumped,
        )
        await self.events.emit(
            memory.run_id,
            self.stage_name,
            "finished",
            step=step,
            max_iterations=self.max_iterations,
            iteration=iter_label,
            summary=getattr(validated, "summary", "done"),
        )
        return validated

    @staticmethod
    def _has_testable_symbol(py_file: Path) -> bool:
        """Return True if a Python file parses and defines at least one function or class."""
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            return False
        return any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for node in tree.body
        )

    def _synthesize_from_workspace(self, memory: RunMemory) -> OutputT | None:
        """Build a valid stage output when expected files already exist on disk."""
        ws = memory.workspace
        stage = self.stage_name

        if stage == "requirements":
            req_path = ws / "docs" / "REQUIREMENTS.md"
            if req_path.exists() and req_path.read_text(encoding="utf-8", errors="replace").strip():
                text = req_path.read_text(encoding="utf-8", errors="replace")
                bullets = [ln.strip("-* ").strip() for ln in text.splitlines() if ln.strip().startswith(("-", "*"))]
                return self.output_schema.model_validate({
                    "summary": "Synthesized requirements from docs/REQUIREMENTS.md.",
                    "user_roles": ["End User"],
                    "functional_requirements": bullets[:5] or ["Core application features specified in docs/REQUIREMENTS.md"],
                    "non_functional_requirements": ["Reliable modular Python implementation"],
                    "acceptance_criteria": bullets[-3:] or ["Application passes acceptance tests"],
                    "artifact_path": "docs/REQUIREMENTS.md",
                })
            return None

        if stage == "architect":
            design_path = ws / "docs" / "DESIGN.md"
            if design_path.exists() and design_path.read_text(encoding="utf-8", errors="replace").strip():
                text = design_path.read_text(encoding="utf-8", errors="replace")
                py_hints = sorted(
                    m for m in re.findall(r"([A-Za-z0-9_/\-]+\.py)", text)
                    if not m.startswith("output/")
                )
                return self.output_schema.model_validate({
                    "summary": "Synthesized design from docs/DESIGN.md.",
                    "architecture_overview": "Modular Python architecture documented in docs/DESIGN.md.",
                    "components": [],
                    "file_structure": py_hints or ["__init__.py", "cli.py", "tests/test_acceptance.py"],
                    "entry_point": next((f for f in py_hints if f.endswith(("cli.py", "app.py", "main.py"))), "cli.py"),
                    "mermaid_diagram": "flowchart TD\n  App --> Core",
                    "artifact_path": "docs/DESIGN.md",
                })
            return None

        if stage == "coder":
            design_out = memory.get_stage_output("architect")
            designed_py = [
                str(f)
                for f in design_out.get("file_structure", [])
                if str(f).endswith(".py") and not str(f).startswith(("tests/", "test/"))
            ]
            design_entry = str(design_out.get("entry_point") or "").strip()

            app_py = sorted(
                p.relative_to(ws).as_posix()
                for p in ws.rglob("*.py")
                if not any(part in file_tools.IGNORED_DIRS for part in p.relative_to(ws).parts)
                and p.relative_to(ws).parts[0] not in {"tests", "test"}
                and p.name != "__init__.py"
            )
            if not app_py:
                return None

            entry_candidates = [
                f for f in ([design_entry] if design_entry else [])
                if f in app_py
            ] or [
                f for f in app_py
                if Path(f).name in {"cli.py", "app.py", "main.py", "__main__.py"}
            ] or [
                f for f in app_py if self._has_testable_symbol(ws / f)
            ]
            if not entry_candidates:
                return None

            missing_expected = [f for f in designed_py if not (ws / f).exists()]
            notes = (
                f"Missing design files ({', '.join(missing_expected)}) will be verified/repaired by Tester/Debugger."
                if missing_expected
                else ""
            )
            return self.output_schema.model_validate({
                "summary": f"Synthesized coder result from {len(app_py)} written module(s).",
                "files_created": app_py,
                "entry_point": entry_candidates[0],
                "notes": notes,
            })

        if stage == "tester":
            tests = test_runner.discover_workspace_tests(ws)
            if tests:
                rels = [p.relative_to(ws).as_posix() for p in tests]
                return self.output_schema.model_validate({
                    "summary": f"Synthesized tester result from {len(rels)} test file(s).",
                    "test_files": rels,
                })
            return None

        if stage == "debugger":
            return self.output_schema.model_validate({
                "summary": "Synthesized debugger pass from workspace edits.",
                "loops_used": 1,
                "files_modified": [],
            })

        if stage == "reviewer":
            rev_path = ws / "docs" / "REVIEW.md"
            if rev_path.exists() and rev_path.read_text(encoding="utf-8", errors="replace").strip():
                text = rev_path.read_text(encoding="utf-8", errors="replace")
                verdict = "FAIL" if re.search(r"^\s*FAIL\b", text, re.MULTILINE | re.IGNORECASE) else "PASS"
                return self.output_schema.model_validate({
                    "summary": f"Synthesized review verdict ({verdict}) from docs/REVIEW.md.",
                    "verdict": verdict,
                    "artifact_path": "docs/REVIEW.md",
                })
            return None

        if stage == "docs":
            readme_path = ws / "README.md"
            if readme_path.exists() and readme_path.read_text(encoding="utf-8", errors="replace").strip():
                return self.output_schema.model_validate({
                    "summary": "Synthesized docs result from README.md.",
                    "artifact_path": "README.md",
                })
            return None

        return None

    async def _request_final_json_with_retry(
        self,
        history: ConversationHistory,
        prompt: str,
    ) -> tuple[OutputT | None, Any]:
        """Disable tools and request final JSON, retrying parse once before giving up."""
        history.add({"role": "user", "content": prompt})
        resp = await self.llm.chat(messages=history.build(), tools=None, valid_tools=None)

        for retry_idx in range(2):
            parsed = self._tolerant_parse_json(resp.content)
            if parsed is not None:
                try:
                    return self.output_schema.model_validate(parsed), resp
                except ValidationError as exc:
                    err_hint = f"Schema validation failed: {exc}"
            else:
                err_hint = "No valid JSON object found."

            if retry_idx == 0:
                history.add({"role": "assistant", "content": resp.content or ""})
                history.add({
                    "role": "user",
                    "content": f"{err_hint} Reply now with ONLY one valid JSON object matching the schema.",
                })
                resp = await self.llm.chat(messages=history.build(), tools=None, valid_tools=None)

        return None, resp

    async def run(self, memory: RunMemory, extra_context: str = "") -> OutputT:
        """Execute the bounded ReAct loop, validate JSON output, and emit SSE events."""
        await self.events.emit(memory.run_id, self.stage_name, "started", workspace=str(memory.workspace))

        try:
            system_prompt = self.load_system_prompt()
            task_prompt = await self.build_task_prompt(memory)
            if extra_context:
                task_prompt = f"{extra_context}\n\n{task_prompt}"

            history = ConversationHistory(system_prompt=system_prompt)
            history.add({"role": "user", "content": task_prompt})

            tool_schemas = [t.to_openai_schema() for t in self.tools.values()] or None
            valid_tool_names = set(self.tools.keys())
            last_batch_sigs: list[tuple[str, str, str]] | None = None
            last_tool_ok: bool = True
            last_tool_error: str = ""
            steps_used = 0
            loop_broken = False

            for step in range(1, self.max_iterations + 1):
                steps_used = step
                iter_label = self._iter_label(step)
                logger.info("Running stage iteration: %s", iter_label)
                resp = await self.llm.chat(
                    messages=history.build(),
                    tools=tool_schemas,
                    valid_tools=valid_tool_names,
                )

                if resp.tool_calls:
                    # Loop detection: same tool + same path + same content twice in a row
                    current_batch_sigs = [
                        self._tool_signature(tc.name, tc.arguments) for tc in resp.tool_calls
                    ]
                    if last_batch_sigs is not None and current_batch_sigs == last_batch_sigs:
                        first_sig = current_batch_sigs[0]
                        if not last_tool_ok and step < self.max_iterations:
                            logger.warning(
                                "Stage '%s' (%s) repeated failing tool call %s; steering away from repeating exact error.",
                                self.stage_name,
                                iter_label,
                                first_sig[:2],
                            )
                            failed_tc = resp.tool_calls[0]
                            assistant_msg = {"role": "assistant", "content": resp.content or ""}
                            if not resp.used_fallback:
                                assistant_msg["tool_calls"] = [
                                    {
                                        "id": tc.call_id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": json.dumps(tc.arguments),
                                        },
                                    }
                                    for tc in resp.tool_calls
                                ]
                            history.add(assistant_msg)
                            retry_hint = (
                                f"ERROR: Repeated identical failing call to `{failed_tc.name}` ({last_tool_error}). "
                                "Do NOT repeat this exact call. If patching failed, use `write_file` with the full corrected file content instead."
                            )
                            for tc in resp.tool_calls:
                                if resp.used_fallback:
                                    history.add({"role": "user", "content": f"Tool `{tc.name}` output:\n{retry_hint}"})
                                else:
                                    history.add(
                                        {
                                            "role": "tool",
                                            "tool_call_id": tc.call_id,
                                            "name": tc.name,
                                            "content": retry_hint,
                                        }
                                    )
                            last_batch_sigs = None
                            continue

                        logger.warning(
                            "Stage '%s' (%s) repeated identical tool call %s twice in a row; forcing final JSON response.",
                            self.stage_name,
                            iter_label,
                            first_sig[:2],
                        )
                        validated, final_resp = await self._request_final_json_with_retry(
                            history,
                            "You already wrote the file. Reply now with the final JSON result only.",
                        )
                        if validated is not None:
                            try:
                                return await self._finalize_output(
                                    validated,
                                    memory,
                                    step=step,
                                    provider=final_resp.provider,
                                    model=final_resp.model,
                                    cached=final_resp.cached,
                                )
                            except StageExecutionError as exc:
                                if step < self.max_iterations:
                                    logger.warning(
                                        "Stage '%s' (%s) still invalid after repeated write (%s); resuming tools.",
                                        self.stage_name,
                                        iter_label,
                                        exc,
                                    )
                                    history.add(
                                        {
                                            "role": "user",
                                            "content": (
                                                f"Completion rejected: {exc}. "
                                                "Do NOT return final JSON yet — use `write_file` (full corrected content) to fix all errors now."
                                            ),
                                        }
                                    )
                                    last_batch_sigs = None
                                    continue
                                raise
                        loop_broken = True
                        break

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                    if not resp.used_fallback:
                        assistant_msg["tool_calls"] = [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in resp.tool_calls
                        ]
                    history.add(assistant_msg)

                    last_batch_sigs = current_batch_sigs
                    for tc in resp.tool_calls:
                        await self.events.emit(
                            memory.run_id,
                            self.stage_name,
                            "tool_call",
                            step=step,
                            max_iterations=self.max_iterations,
                            iteration=iter_label,
                            tool=tc.name,
                            args=tc.arguments,
                        )
                        tool_def = self.tools.get(tc.name)
                        if tool_def is None:
                            tool_output = f"ERROR: Tool '{tc.name}' is not allowed in stage '{self.stage_name}'."
                        else:
                            try:
                                tool_output = await tool_def.handler(tc.arguments, memory.workspace)
                            except Exception as exc:  # noqa: BLE001 - feed tool error back to agent
                                tool_output = f"ERROR: {type(exc).__name__}: {exc}"

                        last_tool_ok = not str(tool_output).startswith("ERROR:")
                        last_tool_error = str(tool_output) if not last_tool_ok else ""

                        if resp.used_fallback:
                            history.add({"role": "user", "content": f"Tool `{tc.name}` output:\n{tool_output}"})
                        else:
                            history.add(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.call_id,
                                    "name": tc.name,
                                    "content": tool_output,
                                }
                            )
                    continue

                # No tool calls -> tolerant JSON parse + self-correction if premature completion
                parsed_dict = self._tolerant_parse_json(resp.content)
                if parsed_dict is not None:
                    try:
                        validated = self.output_schema.model_validate(parsed_dict)
                    except ValidationError as exc:
                        history.add({"role": "assistant", "content": resp.content})
                        history.add(
                            {
                                "role": "user",
                                "content": f"JSON schema validation failed: {exc}. Reply with valid JSON matching the schema.",
                            }
                        )
                        continue

                    try:
                        return await self._finalize_output(
                            validated,
                            memory,
                            step=step,
                            provider=resp.provider,
                            model=resp.model,
                            cached=resp.cached,
                            allow_partial_coder=(
                                step >= self.max_iterations
                                and self.stage_name == "coder"
                                and self._synthesize_from_workspace(memory) is not None
                            ),
                        )
                    except StageExecutionError as exc:
                        if step >= self.max_iterations:
                            raise
                        logger.warning(
                            "Stage '%s' (%s) rejected premature completion: %s",
                            self.stage_name,
                            iter_label,
                            exc,
                        )
                        missing_hint = ""
                        if self.stage_name == "coder":
                            design_out = memory.get_stage_output("architect")
                            expected = [
                                str(f)
                                for f in design_out.get("file_structure", [])
                                if str(f).endswith(".py")
                                and not str(f).startswith(("tests/", "test/"))
                                and not (memory.workspace / str(f)).exists()
                            ]
                            if expected:
                                missing_hint = f" Missing design files to create with write_file: {expected}."
                        history.add({"role": "assistant", "content": resp.content or ""})
                        history.add(
                            {
                                "role": "user",
                                "content": (
                                    f"Completion rejected: {exc}.{missing_hint} "
                                    "Do NOT return final JSON yet — use `write_file` (with full corrected file content) "
                                    "to fix existing files or create missing files now."
                                ),
                            }
                        )
                        continue
                else:
                    history.add({"role": "assistant", "content": resp.content})
                    history.add(
                        {
                            "role": "user",
                            "content": "Final output must be valid JSON matching the required schema (no extra commentary).",
                        }
                    )

            # Max iterations reached without valid JSON -> make one final tools=None call if not done yet
            if not loop_broken:
                validated, final_resp = await self._request_final_json_with_retry(
                    history,
                    "Iteration limit reached. Reply now with the final JSON result only.",
                )
                if validated is not None:
                    return await self._finalize_output(
                        validated,
                        memory,
                        step=steps_used,
                        provider=final_resp.provider,
                        model=final_resp.model,
                        cached=final_resp.cached,
                        allow_partial_coder=(
                            self.stage_name == "coder"
                            and self._synthesize_from_workspace(memory) is not None
                        ),
                    )

            # Still invalid -> build result from files already written on disk if expected file exists
            synthesized = self._synthesize_from_workspace(memory)
            if synthesized is not None:
                logger.warning(
                    "Stage '%s' (%s) fell back to workspace synthesis without valid final JSON.",
                    self.stage_name,
                    self._iter_label(steps_used),
                )
                return await self._finalize_output(
                    synthesized,
                    memory,
                    step=steps_used,
                    provider="fallback",
                    model="workspace-synthesis",
                    cached=False,
                    allow_partial_coder=True,
                )

            raise StageExecutionError(
                f"Stage '{self.stage_name}' exceeded max_iterations={self.max_iterations} without producing valid structured output or expected files."
            )
        except Exception as exc:
            await self.events.emit(memory.run_id, self.stage_name, "error", error=str(exc))
            raise
