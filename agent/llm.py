"""Ollama LLM client and robust fallback JSON tool-call parser.

Supports:
1. Native Ollama `/api/chat` tool calling (`tools` schema parameter).
2. Automatic fallback to strict JSON-block tool calling `{"tool": ..., "args": ...}`
   when a model does not support native tools (HTTP 400) or emits JSON in text.
3. Stripping `<think>...</think>` reasoning blocks (common in Qwen3) while
   preserving thoughts for CLI trace display.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class ToolCall:
    """Normalized tool invocation returned by either native or fallback mode."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = "call_0"


@dataclass
class LLMResponse:
    """Normalized response from any LLM backend (Ollama or MockLLM in tests)."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    thought: str = ""
    raw_message: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    used_fallback: bool = False
    parse_error: str | None = None


class BaseLLMClient(Protocol):
    """Minimal interface implemented by OllamaClient and MockLLM."""

    native_tools_supported: bool

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        fallback_instructions: str | None = None,
    ) -> LLMResponse: ...


def split_thought_and_text(raw_text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` blocks from visible assistant text."""
    thoughts = [m.strip() for m in THINK_BLOCK_RE.findall(raw_text) if m.strip()]
    visible = THINK_BLOCK_RE.sub("", raw_text).strip()
    return "\n".join(thoughts), visible


def _count_unbalanced_braces(text: str) -> int:
    """Count `{` minus `}` outside JSON string literals."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
    return depth


def parse_fallback_tool_call(
    text: str,
    valid_tools: set[str] | None = None,
) -> tuple[ToolCall | None, str | None]:
    """Extract `{"tool": ..., "args": ...}` (or `{"name": ..., "arguments": ...}`) from model text.

    Returns:
        (ToolCall, None) on valid tool call.
        (None, error_message) when the text attempted JSON/tool syntax but was invalid.
        (None, None) when the text is plain prose with no JSON tool attempt.
    """
    _, cleaned = split_thought_and_text(text)
    if not cleaned:
        return None, None

    candidates: list[str] = [m.group(1) for m in FENCED_JSON_RE.finditer(cleaned)]
    syntax_error: str | None = None

    # If no fenced block matched, decode top-level JSON objects without descending into
    # nested `args`/`arguments` objects of a truncated outer tool-call object.
    if not candidates:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(cleaned):
            brace_pos = cleaned.find("{", idx)
            if brace_pos == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(cleaned, brace_pos)
                if isinstance(obj, dict):
                    candidates.append(cleaned[brace_pos:end_idx])
                idx = end_idx
            except json.JSONDecodeError as exc:
                tail = cleaned[brace_pos:]
                brace_delta = _count_unbalanced_braces(tail)
                looks_like_tool_json = any(
                    marker in tail for marker in ('"tool"', '"name"', '"args"', '"arguments"')
                )
                if looks_like_tool_json or brace_delta > 0:
                    brace_hint = (
                        f" (missing {brace_delta} closing '}}' brace(s))"
                        if brace_delta > 0
                        else ""
                    )
                    syntax_error = f"Invalid/truncated JSON syntax: {exc.msg} at pos {exc.pos}{brace_hint}."
                    break
                idx = brace_pos + 1

    if not candidates:
        if syntax_error:
            return None, syntax_error
        if "{" in cleaned or '"tool"' in cleaned or '"name"' in cleaned or "```" in cleaned:
            return (
                None,
                'Malformed JSON tool call. Reply with a single complete JSON object: '
                '{"tool": "<tool_name>", "args": {...}}',
            )
        return None, None

    last_error: str | None = syntax_error
    for raw_json in candidates:
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            last_error = f"Invalid JSON syntax ({exc.msg} at pos {exc.pos})."
            continue

        if not isinstance(data, dict):
            last_error = "JSON tool call must be an object."
            continue

        tool_name = data.get("tool")
        if isinstance(tool_name, str) and tool_name.strip():
            args = data["args"] if "args" in data else data.get("arguments", {})
        elif isinstance(data.get("name"), str) and data["name"].strip():
            # Support {"name": ..., "arguments": ...} emitted in content by local Ollama models.
            if "arguments" in data or "args" in data:
                tool_name = data["name"]
                args = data["arguments"] if "arguments" in data else data.get("args", {})
            else:
                last_error = 'JSON object with "name" is missing "arguments" (or use {"tool": "...", "args": {...}}).'
                continue
        else:
            last_error = 'JSON object is missing a non-empty "tool" string field.'
            continue

        if args is None:
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                last_error = f'"args" was a string that is not valid JSON ({exc.msg}).'
                continue

        if not isinstance(args, dict):
            last_error = '"args" must be a JSON object.'
            continue

        clean_name = tool_name.strip()
        if valid_tools is not None and clean_name not in valid_tools:
            allowed = ", ".join(sorted(valid_tools))
            last_error = f"Unknown tool '{clean_name}'. Valid tools: {allowed}."
            continue

        return ToolCall(name=clean_name, arguments=args, call_id="fallback_0"), None

    return None, last_error or 'Invalid tool JSON. Expected {"tool": "...", "args": {...}}.'


def _inject_fallback_system_prompt(
    messages: list[dict[str, Any]],
    fallback_instructions: str,
) -> list[dict[str, Any]]:
    """Return a copy of messages with fallback JSON-tool instructions appended to system."""
    updated = [dict(m) for m in messages]
    if updated and updated[0].get("role") == "system":
        updated[0]["content"] = f"{updated[0]['content']}\n\n{fallback_instructions}"
    else:
        updated.insert(0, {"role": "system", "content": fallback_instructions})
    return updated


class OllamaClient:
    """Thin HTTP client around Ollama's `/api/chat` endpoint using `requests`."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen3:8b",
        timeout: int = 120,
        native_tools_supported: bool = True,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.native_tools_supported = native_tools_supported

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        fallback_instructions: str | None = None,
    ) -> LLMResponse:
        """Send chat history to Ollama, falling back to JSON-block mode if needed."""
        use_native = self.native_tools_supported and bool(tools)

        if use_native:
            try:
                return self._post_chat(messages=messages, tools=tools, used_fallback=False)
            except _NativeToolsUnsupportedError:
                # Permanently switch this client instance to JSON fallback for this model.
                self.native_tools_supported = False

        # Fallback mode: omit native `tools` and instruct strict JSON output.
        effective_messages = (
            _inject_fallback_system_prompt(messages, fallback_instructions)
            if fallback_instructions
            else messages
        )
        return self._post_chat(messages=effective_messages, tools=None, used_fallback=True)

    def _post_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        used_fallback: bool,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        started = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.host}. "
                f"Ensure Ollama is running (`ollama serve`). Details: {exc}"
            ) from exc
        duration = time.perf_counter() - started

        if resp.status_code == 400 and tools and "support tools" in resp.text.lower():
            raise _NativeToolsUnsupportedError(resp.text)

        if not resp.ok:
            raise RuntimeError(f"Ollama API error ({resp.status_code}): {resp.text}")

        body = resp.json()
        message = body.get("message", {}) or {}
        raw_content = str(message.get("content") or "")
        thought, visible_content = split_thought_and_text(raw_content)

        # Parse native tool calls if present.
        native_calls = message.get("tool_calls") or []
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(native_calls):
            fn = tc.get("function") or {}
            name = fn.get("name")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name:
                tool_calls.append(
                    ToolCall(name=str(name), arguments=args if isinstance(args, dict) else {}, call_id=f"call_{idx}")
                )

        # Even if native tools were passed, some models emit JSON in text instead.
        parse_error: str | None = None
        if not tool_calls and visible_content:
            parsed_call, parse_error = parse_fallback_tool_call(raw_content)
            if parsed_call is not None:
                tool_calls = [parsed_call]
                used_fallback = True
            elif parse_error is not None:
                used_fallback = True

        return LLMResponse(
            content=visible_content,
            tool_calls=tool_calls,
            thought=thought,
            raw_message=message,
            duration_s=round(duration, 3),
            used_fallback=used_fallback,
            parse_error=parse_error,
        )


class _NativeToolsUnsupportedError(Exception):
    """Internal signal that Ollama rejected `tools` for the current model."""
