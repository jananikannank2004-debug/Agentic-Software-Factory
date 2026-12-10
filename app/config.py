"""Application configuration loaded from `.env` and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Agentic Software Factory backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Agentic Software Factory"
    app_version: str = "2.0.0"

    # Free-tier provider credentials and default models (fallback chain order):
    # Groq -> Gemini (free tier) -> OpenRouter (:free) -> Ollama (local)
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str = Field(default="groq/llama-3.3-70b-versatile", alias="GROQ_MODEL")

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini/gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(
        default="openrouter/meta-llama/llama-3.3-70b-instruct:free",
        alias="OPENROUTER_MODEL",
    )

    ollama_enabled: bool = Field(default=True, alias="OLLAMA_ENABLED")
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field(default="ollama/qwen2.5-coder:7b", alias="OLLAMA_MODEL")

    # Storage and workspace paths
    database_url: str = Field(
        default="sqlite+aiosqlite:///./factory.db",
        alias="DATABASE_URL",
    )
    workspaces_dir: Path = Field(default=Path("workspaces"), alias="WORKSPACES_DIR")
    cache_dir: Path = Field(default=Path(".llm_cache"), alias="CACHE_DIR")
    cache_enabled: bool = Field(default=True, alias="CACHE_ENABLED")

    # Execution & retry bounds
    request_timeout: int = Field(default=60, ge=1, alias="REQUEST_TIMEOUT")
    ollama_timeout: int = Field(default=180, ge=1, alias="OLLAMA_TIMEOUT")
    max_retries_per_provider: int = Field(default=2, ge=0, alias="MAX_RETRIES_PER_PROVIDER")
    retry_base_delay_s: float = Field(default=1.0, ge=0.0, alias="RETRY_BASE_DELAY_S")
    provider_cooldown_s: float = Field(default=60.0, ge=0.0, alias="PROVIDER_COOLDOWN_S")
    debug_max_loops: int = Field(default=5, ge=1, alias="DEBUG_MAX_LOOPS")
    agent_max_iterations: int = Field(default=6, ge=1, alias="AGENT_MAX_ITERATIONS")
    stage_max_iterations: dict[str, int] = Field(
        default_factory=lambda: {
            "requirements": 6,
            "architect": 6,
            "coder": 25,
            "tester": 15,
            "debugger": 15,
            "reviewer": 8,
            "docs": 8,
        },
        alias="STAGE_MAX_ITERATIONS",
    )
    shell_timeout: int = Field(default=30, ge=1, alias="SHELL_TIMEOUT")
    max_output_chars: int = Field(default=12000, ge=500, alias="MAX_OUTPUT_CHARS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    def max_iterations_for(self, stage: str) -> int:
        """Return configured max iterations for a given SDLC stage."""
        return int(self.stage_max_iterations.get(stage, self.agent_max_iterations))

    def provider_chain(self) -> list[dict[str, Any]]:
        """Return ordered free-tier provider configs, skipping providers without keys.

        Why: Skipping unconfigured providers upfront avoids wasted retries and lets
        the fallback chain flow cleanly from fast cloud free tiers to local Ollama.
        """
        chain: list[dict[str, Any]] = []
        if self.groq_api_key and self.groq_api_key.strip():
            chain.append({
                "name": "groq",
                "model": self.groq_model,
                "api_key": self.groq_api_key.strip(),
                "api_base": None,
            })
        if self.gemini_api_key and self.gemini_api_key.strip():
            chain.append({
                "name": "gemini",
                "model": self.gemini_model,
                "api_key": self.gemini_api_key.strip(),
                "api_base": None,
            })
        if self.openrouter_api_key and self.openrouter_api_key.strip():
            chain.append({
                "name": "openrouter",
                "model": self.openrouter_model,
                "api_key": self.openrouter_api_key.strip(),
                "api_base": None,
            })
        if self.ollama_enabled:
            chain.append({
                "name": "ollama",
                "model": self.ollama_model,
                "api_key": None,
                "api_base": self.ollama_host.rstrip("/"),
            })
        return chain

    def provider_status(self) -> list[dict[str, Any]]:
        """Return sanitized availability metadata for `/api/health`."""
        return [
            {
                "name": "groq",
                "configured": bool(self.groq_api_key and self.groq_api_key.strip()),
                "model": self.groq_model,
            },
            {
                "name": "gemini",
                "configured": bool(self.gemini_api_key and self.gemini_api_key.strip()),
                "model": self.gemini_model,
            },
            {
                "name": "openrouter",
                "configured": bool(self.openrouter_api_key and self.openrouter_api_key.strip()),
                "model": self.openrouter_model,
            },
            {
                "name": "ollama",
                "configured": self.ollama_enabled,
                "model": self.ollama_model,
                "host": self.ollama_host.rstrip("/"),
            },
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
