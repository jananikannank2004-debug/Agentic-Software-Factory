"""Unit tests for LiteLLM wrapper: fallback chain, rate-limit cooldown, retries, cache."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.core.llm_client import LLMClient, LLMUnavailableError, parse_fallback_tool_call, redact_secrets


class _RateLimit429Error(RuntimeError):
    status_code = 429


class TestProviderChainAndFallback:
    def test_skips_providers_with_missing_keys(self, tmp_path: Path) -> None:
        cfg = Settings(
            groq_api_key=None,
            gemini_api_key="gem-key",
            openrouter_api_key="  ",
            ollama_enabled=True,
            cache_dir=tmp_path / "cache",
        )
        chain = cfg.provider_chain()
        assert [p["name"] for p in chain] == ["gemini", "ollama"]

    async def test_fallback_chain_groq_to_gemini_to_openrouter_to_ollama(self, tmp_path: Path) -> None:
        called_models: list[str] = []

        async def fake_completion(**kwargs: Any) -> dict[str, Any]:
            model = kwargs["model"]
            called_models.append(model)
            if model.startswith("groq/"):
                raise _RateLimit429Error("429 Too Many Requests")
            if model.startswith("gemini/"):
                raise RuntimeError("503 Service Unavailable")
            if model.startswith("openrouter/"):
                raise asyncio.TimeoutError("request timed out")
            return {"choices": [{"message": {"content": '{"summary": "ollama ok"}'}}]}

        cfg = Settings(
            groq_api_key="gsk_test12345678",
            gemini_api_key="AIzaTestKey1234567890",
            openrouter_api_key="sk-or-v1-test12345678",
            ollama_enabled=True,
            max_retries_per_provider=0,
            retry_base_delay_s=0.0,
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
        )
        client = LLMClient(settings=cfg, completion_fn=fake_completion)
        resp = await client.chat([{"role": "user", "content": "hi"}])

        assert called_models == [
            cfg.groq_model,
            cfg.gemini_model,
            cfg.openrouter_model,
            cfg.ollama_model,
        ]
        assert resp.provider == "ollama"
        assert "ollama ok" in resp.content

    async def test_exponential_backoff_retries_and_cooldown(self, tmp_path: Path) -> None:
        attempts = {"groq": 0}
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        async def fake_completion(**kwargs: Any) -> dict[str, Any]:
            model = kwargs["model"]
            if model.startswith("groq/"):
                attempts["groq"] += 1
                raise _RateLimit429Error("429 quota exceeded")
            return {"choices": [{"message": {"content": "gemini fallback"}}]}

        cfg = Settings(
            groq_api_key="gsk_secret",
            gemini_api_key="AIzaTestKey1234567890",
            ollama_enabled=False,
            max_retries_per_provider=2,
            retry_base_delay_s=0.5,
            provider_cooldown_s=60.0,
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
        )
        client = LLMClient(settings=cfg, completion_fn=fake_completion, sleep_fn=fake_sleep)

        resp1 = await client.chat([{"role": "user", "content": "first"}])
        assert resp1.provider == "gemini"
        assert attempts["groq"] == 3
        assert sleeps == [0.5, 1.0]

        # Second call skips Groq immediately because it is on rate-limit cooldown
        resp2 = await client.chat([{"role": "user", "content": "second"}])
        assert resp2.provider == "gemini"
        assert attempts["groq"] == 3

    async def test_raises_when_all_providers_fail(self, tmp_path: Path) -> None:
        async def always_fail(**kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("boom")

        cfg = Settings(
            groq_api_key="gsk_secret",
            ollama_enabled=False,
            max_retries_per_provider=0,
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
        )
        client = LLMClient(settings=cfg, completion_fn=always_fail)
        with pytest.raises(LLMUnavailableError):
            await client.chat([{"role": "user", "content": "hi"}])


class TestDiskCacheAndParsers:
    async def test_disk_cache_saves_free_tier_calls(self, tmp_path: Path) -> None:
        calls = {"count": 0}

        async def fake_completion(**kwargs: Any) -> dict[str, Any]:
            calls["count"] += 1
            return {"choices": [{"message": {"content": "cached answer"}}]}

        cfg = Settings(
            groq_api_key="gsk_key",
            ollama_enabled=False,
            cache_enabled=True,
            cache_dir=tmp_path / "cache",
        )
        client = LLMClient(settings=cfg, completion_fn=fake_completion)

        r1 = await client.chat([{"role": "user", "content": "same prompt"}])
        r2 = await client.chat([{"role": "user", "content": "same prompt"}])
        assert calls["count"] == 1
        assert r1.cached is False
        assert r2.cached is True
        assert r2.content == "cached answer"

    def test_fallback_json_tool_call_and_secret_redaction(self) -> None:
        tc, err = parse_fallback_tool_call(
            '<think>planning</think>\n```json\n{"tool": "write_file", "args": {"path": "a.py", "content": "x=1"}}\n```',
            valid_tools={"write_file"},
        )
        assert err is None
        assert tc is not None
        assert tc.name == "write_file"
        assert tc.arguments["path"] == "a.py"

        scrubbed = redact_secrets("failed with gsk_abcdefghijklmno and Bearer secret_token_123")
        assert "gsk_abcdefghijklmno" not in scrubbed
        assert "secret_token_123" not in scrubbed
