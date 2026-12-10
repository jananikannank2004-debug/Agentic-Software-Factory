"""Async LiteLLM client with free-tier fallback chain, backoff retries, and disk cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SECRET_PATTERNS = [
    re.compile(r"(gsk_|sk-or-v1-|sk-)[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{10,}", re.IGNORECASE),
]


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub API keys and bearer tokens from log strings and exception text."""
    if not text:
        return text
    cleaned = text
    for env_var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val and val in cleaned:
            cleaned = cleaned.replace(val, "[REDACTED]")
    for sec in extra_secrets or ():
        if sec and sec.strip() and sec.strip() in cleaned:
            cleaned = cleaned.replace(sec.strip(), "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub(r"\1[REDACTED]" if pat.groups else "[REDACTED]", cleaned)
    return cleaned


@dataclass
class ToolCall:
    """Normalized tool call emitted by LiteLLM or fallback JSON extraction."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = "call_0"


@dataclass
class LLMResponse:
    """Normalized LLM completion returned to BaseAgent."""

    content: str
    provider: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    thought: str = ""
    cached: bool = False
    duration_s: float = 0.0
    used_fallback: bool = False
    parse_error: str | None = None


class LLMUnavailableError(RuntimeError):
    """Raised when every provider in the fallback chain failed or is exhausted."""


def split_thought_and_text(raw_text: str) -> tuple[str, str]:
    """Strip `<think>...</think>` blocks while retaining reasoning text separately."""
    thoughts = [m.strip() for m in THINK_BLOCK_RE.findall(raw_text) if m.strip()]
    visible = THINK_BLOCK_RE.sub("", raw_text).strip()
    return "\n".join(thoughts), visible


def parse_fallback_tool_call(
    text: str,
    valid_tools: set[str] | None = None,
) -> tuple[ToolCall | None, str | None]:
    """Extract `{"tool": ..., "args": ...}` when a free model emits JSON in plain text.

    Adapted from the original CodeForge parser to handle models lacking reliable
    native function calling.
    """
    _, cleaned = split_thought_and_text(text)
    if not cleaned:
        return None, None

    candidates: list[str] = [m.group(1) for m in FENCED_JSON_RE.finditer(cleaned)]
    if not candidates:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(cleaned):
            pos = cleaned.find("{", idx)
            if pos == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(cleaned, pos)
                if isinstance(obj, dict):
                    candidates.append(cleaned[pos:end_idx])
                idx = end_idx
            except json.JSONDecodeError:
                idx = pos + 1

    if not candidates:
        return None, None

    for raw_json in candidates:
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue

        tool_name = data.get("tool") or data.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            continue
        clean_name = tool_name.strip()
        if valid_tools is not None and clean_name not in valid_tools:
            continue

        args = data["args"] if "args" in data else data.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue

        return ToolCall(name=clean_name, arguments=args, call_id="fallback_0"), None

    return None, None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model output (raw or ```json fenced)."""
    _, cleaned = split_thought_and_text(text)
    if not cleaned:
        return None

    for candidate in [cleaned, *[m.group(1) for m in FENCED_JSON_RE.finditer(cleaned)]]:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        pos = cleaned.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
            idx = end_idx
        except json.JSONDecodeError:
            idx = pos + 1
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    return status == 429 or "ratelimit" in name or "rate limit" in msg or "429" in msg or "quota" in msg


def _is_non_retryable_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None)
    return (
        status in (400, 401, 403)
        or "badrequesterror" in name
        or "authenticationerror" in name
        or "permissiondenied" in name
    )


def _prepare_messages_for_provider(
    provider_name: str,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize multi-turn tool history for providers with strict turn schemas.

    Why: Gemini 3.x models reject native `functionCall` history turns that lack
    `thought_signature` metadata stripped by OpenAI-style wrappers. Serializing
    prior tool calls/results as text lets Gemini keep executing tools on turn 2+.
    """
    if provider_name != "gemini":
        return messages

    prepared: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            call_names: list[str] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                name = str(fn.get("name", "tool"))
                raw_args = str(fn.get("arguments", "{}"))
                short_args = raw_args if len(raw_args) <= 120 else raw_args[:117] + "..."
                call_names.append(f"`{name}`({short_args})")
            prefix = f"{msg.get('content')}\n" if msg.get("content") else ""
            prepared.append(
                {
                    "role": "assistant",
                    "content": prefix + "Ran tool call(s): " + ", ".join(call_names),
                }
            )
        elif role == "tool":
            tool_name = msg.get("name") or "tool"
            prepared.append(
                {
                    "role": "user",
                    "content": f"Observed result from `{tool_name}`:\n{msg.get('content', '')}\nContinue using real tool calls or return the final JSON if all files are complete.",
                }
            )
        else:
            prepared.append(msg)
    return prepared


def _is_not_found_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    return (
        status == 404
        or "notfound" in name
        or "not_found" in msg
        or "404" in msg
        or "model not found" in msg
    )


class DiskResponseCache:
    """Simple JSON file cache keyed by SHA-256 of `(model, messages, tools)`.

    Why: Free-tier APIs have strict daily/minute rate limits; caching exact prompt+model
    pairs saves quota during development, retries, and repeated evaluations.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_key(
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> str:
        payload = json.dumps(
            {"model": model, "messages": messages, "tools": tools or []},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self.cache_dir / f"{key}.json"
        try:
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed writing LLM disk cache entry %s: %s", key[:12], exc)


CompletionCallable = Callable[..., Awaitable[Any]]


class LLMClient:
    """Async LiteLLM client implementing Groq -> Gemini -> OpenRouter -> Ollama fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        completion_fn: CompletionCallable | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._completion_fn = completion_fn
        self._sleep = sleep_fn or asyncio.sleep
        self._cooldowns: dict[str, float] = {}
        self._disabled_providers: set[str] = set()
        self.cache = DiskResponseCache(self.settings.cache_dir) if self.settings.cache_enabled else None

    async def _call_litellm(self, **kwargs: Any) -> Any:
        if self._completion_fn is not None:
            return await self._completion_fn(**kwargs)
        import litellm

        litellm.suppress_debug_info = True
        return await litellm.acompletion(**kwargs)

    @staticmethod
    def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _normalize_completion(
        self,
        raw: Any,
        provider: str,
        model: str,
        duration_s: float,
        cached: bool = False,
        valid_tools: set[str] | None = None,
    ) -> LLMResponse:
        choices = self._extract_attr_or_key(raw, "choices") or []
        message = self._extract_attr_or_key(choices[0], "message") if choices else {}
        raw_content = str(self._extract_attr_or_key(message, "content") or "")
        thought, visible_content = split_thought_and_text(raw_content)

        tool_calls: list[ToolCall] = []
        raw_calls = self._extract_attr_or_key(message, "tool_calls") or []
        for idx, tc in enumerate(raw_calls):
            fn = self._extract_attr_or_key(tc, "function") or {}
            name = self._extract_attr_or_key(fn, "name")
            args = self._extract_attr_or_key(fn, "arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name:
                call_id = str(self._extract_attr_or_key(tc, "id") or f"call_{idx}")
                tool_calls.append(
                    ToolCall(
                        name=str(name),
                        arguments=args if isinstance(args, dict) else {},
                        call_id=call_id,
                    )
                )

        used_fallback = False
        parse_error: str | None = None
        if not tool_calls and visible_content:
            parsed_call, parse_error = parse_fallback_tool_call(raw_content, valid_tools=valid_tools)
            if parsed_call is not None:
                tool_calls = [parsed_call]
                used_fallback = True

        return LLMResponse(
            content=visible_content,
            provider=provider,
            model=model,
            tool_calls=tool_calls,
            thought=thought,
            cached=cached,
            duration_s=duration_s,
            used_fallback=used_fallback,
            parse_error=parse_error,
        )

    def _to_cache_payload(self, resp: LLMResponse) -> dict[str, Any]:
        return {
            "content": resp.content,
            "provider": resp.provider,
            "model": resp.model,
            "thought": resp.thought,
            "used_fallback": resp.used_fallback,
            "tool_calls": [
                {"name": tc.name, "arguments": tc.arguments, "call_id": tc.call_id}
                for tc in resp.tool_calls
            ],
        }

    def _from_cache_payload(self, payload: dict[str, Any]) -> LLMResponse:
        calls = [
            ToolCall(
                name=str(tc["name"]),
                arguments=dict(tc.get("arguments") or {}),
                call_id=str(tc.get("call_id") or "cached_0"),
            )
            for tc in payload.get("tool_calls", [])
        ]
        return LLMResponse(
            content=str(payload.get("content") or ""),
            provider=str(payload.get("provider") or "cache"),
            model=str(payload.get("model") or "cache"),
            tool_calls=calls,
            thought=str(payload.get("thought") or ""),
            cached=True,
            duration_s=0.0,
            used_fallback=bool(payload.get("used_fallback", False)),
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        valid_tools: set[str] | None = None,
        timeout: int | None = None,
    ) -> LLMResponse:
        """Send chat completion through the free-tier fallback chain with backoff & cache."""
        chain = self.settings.provider_chain()
        if not chain:
            raise LLMUnavailableError(
                "No LLM providers available. Configure at least one key (GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY) or enable Ollama."
            )

        now = time.monotonic()
        errors: list[str] = []

        for provider_cfg in chain:
            provider_name = provider_cfg["name"]
            model = provider_cfg["model"]
            provider_timeout = timeout or (
                max(self.settings.request_timeout, self.settings.ollama_timeout)
                if provider_name == "ollama"
                else self.settings.request_timeout
            )

            # 0. Skip providers permanently disabled for this run (e.g., 404 model missing)
            if provider_name in self._disabled_providers:
                msg = f"{provider_name} disabled for this run (model '{model}' unavailable)"
                logger.info("Skipping %s", msg)
                errors.append(msg)
                continue

            # 1. Serve cached response immediately if caching is enabled for this model+prompt
            cache_key: str | None = None
            if self.cache is not None:
                cache_key = self.cache.build_key(model=model, messages=messages, tools=tools)
                cached_payload = self.cache.get(cache_key)
                if cached_payload is not None:
                    logger.debug("LLM cache hit (%s / %s)", provider_name, model)
                    return self._from_cache_payload(cached_payload)

            # 2. Skip provider temporarily if it hit a rate limit recently
            cooldown_until = self._cooldowns.get(provider_name, 0.0)
            if cooldown_until > now:
                remaining = round(cooldown_until - now, 1)
                msg = f"{provider_name} cooling down after rate limit ({remaining}s remaining)"
                logger.info("Skipping %s", msg)
                errors.append(msg)
                continue

            # 3. Retry with exponential backoff on transient failures / 429s
            attempts = self.settings.max_retries_per_provider + 1
            tried_ollama_without_tools = False
            provider_messages = _prepare_messages_for_provider(provider_name, messages)
            for attempt in range(attempts):
                started = time.perf_counter()
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "messages": provider_messages,
                        "timeout": provider_timeout,
                    }
                    if tools and not tried_ollama_without_tools:
                        kwargs["tools"] = tools
                    if provider_cfg["api_key"]:
                        kwargs["api_key"] = provider_cfg["api_key"]
                    if provider_cfg["api_base"]:
                        kwargs["api_base"] = provider_cfg["api_base"]

                    raw = await asyncio.wait_for(self._call_litellm(**kwargs), timeout=provider_timeout)
                    elapsed = round(time.perf_counter() - started, 3)
                    resp = self._normalize_completion(
                        raw,
                        provider=provider_name,
                        model=model,
                        duration_s=elapsed,
                        valid_tools=valid_tools,
                    )
                    if self.cache is not None and cache_key is not None and not tried_ollama_without_tools:
                        self.cache.put(cache_key, self._to_cache_payload(resp))
                    logger.info("LLM call succeeded via %s (%s) in %.2fs", provider_name, model, elapsed)
                    return resp

                except Exception as exc:  # noqa: BLE001
                    secret_list = [provider_cfg["api_key"]] if provider_cfg.get("api_key") else []
                    safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", secret_list)

                    if _is_not_found_error(exc):
                        logger.error(
                            "Model '%s' not found (404) for provider '%s'; skipping '%s' for the rest of the run: %s",
                            model,
                            provider_name,
                            provider_name,
                            safe_err,
                        )
                        self._disabled_providers.add(provider_name)
                        errors.append(f"{provider_name} model '{model}' not found: {safe_err}")
                        break

                    if (
                        provider_name == "ollama"
                        and tools
                        and not tried_ollama_without_tools
                        and not isinstance(exc, (asyncio.TimeoutError, TimeoutError))
                    ):
                        logger.warning(
                            "Ollama tool calling failed for model '%s' (%s); retrying once without tools.",
                            model,
                            safe_err,
                        )
                        tried_ollama_without_tools = True
                        try:
                            no_tool_kwargs: dict[str, Any] = {
                                "model": model,
                                "messages": messages,
                                "timeout": provider_timeout,
                            }
                            if provider_cfg["api_base"]:
                                no_tool_kwargs["api_base"] = provider_cfg["api_base"]
                            raw_retry = await asyncio.wait_for(
                                self._call_litellm(**no_tool_kwargs),
                                timeout=provider_timeout,
                            )
                            elapsed_retry = round(time.perf_counter() - started, 3)
                            resp_retry = self._normalize_completion(
                                raw_retry,
                                provider=provider_name,
                                model=model,
                                duration_s=elapsed_retry,
                                valid_tools=valid_tools,
                            )
                            logger.info(
                                "LLM call succeeded via %s (%s) without tools in %.2fs",
                                provider_name,
                                model,
                                elapsed_retry,
                            )
                            return resp_retry
                        except Exception as retry_exc:  # noqa: BLE001
                            safe_retry_err = redact_secrets(
                                f"{type(retry_exc).__name__}: {retry_exc}", secret_list
                            )
                            logger.warning(
                                "Ollama retry without tools failed (%s / %s): %s",
                                provider_name,
                                model,
                                safe_retry_err,
                            )
                            errors.append(f"{provider_name}: {safe_retry_err}")
                            break

                    logger.warning(
                        "LLM call failed (%s / %s, attempt %d/%d): %s",
                        provider_name,
                        model,
                        attempt + 1,
                        attempts,
                        safe_err,
                    )

                    if _is_non_retryable_auth_error(exc):
                        errors.append(f"{provider_name}: {safe_err}")
                        break

                    if _is_rate_limit_error(exc):
                        # Put provider on cooldown if rate-limited; retry briefly or fall back
                        if attempt < attempts - 1 and self.settings.retry_base_delay_s > 0:
                            delay = min(self.settings.retry_base_delay_s * (2**attempt), 8.0)
                            await self._sleep(delay)
                            continue
                        if self.settings.provider_cooldown_s > 0:
                            self._cooldowns[provider_name] = time.monotonic() + self.settings.provider_cooldown_s
                        errors.append(f"{provider_name} rate-limited: {safe_err}")
                        break

                    if attempt < attempts - 1:
                        delay = min(self.settings.retry_base_delay_s * (2**attempt), 8.0)
                        if delay > 0:
                            await self._sleep(delay)
                    else:
                        errors.append(f"{provider_name}: {safe_err}")

        raise LLMUnavailableError("All configured LLM providers failed: " + " | ".join(errors))
