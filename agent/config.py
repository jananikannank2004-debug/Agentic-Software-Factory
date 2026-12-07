"""Configuration loader for CodeForge.

Loads settings with clear precedence:
1. Built-in defaults on AgentConfig
2. YAML file (config.yaml by default)
3. Environment variables prefixed with CODEFORGE_
4. Explicit overrides (e.g., CLI flags)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _parse_bool(value: Any) -> bool:
    """Convert string/bool config values reliably."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AgentConfig:
    """Runtime configuration for the CodeForge agent."""

    model: str = "qwen3:8b"
    host: str = "http://localhost:11434"
    max_steps: int = 25
    max_retries: int = 5
    workspace: Path = field(default_factory=lambda: Path(".").resolve())
    project_dir: Path | None = None
    token_budget: int = 12000
    shell_timeout: int = 30
    max_output_chars: int = 12000
    auto_approve: bool = False
    log_dir: Path = field(default_factory=lambda: Path("logs"))
    json_fallback_retries: int = 3
    request_timeout: int = 120

    def __post_init__(self) -> None:
        # Canonicalize paths so sandboxing and log creation behave consistently across OSes.
        self.workspace = Path(self.workspace).expanduser().resolve()
        if self.project_dir is None or str(self.project_dir).strip() == "":
            self.project_dir = self.workspace
        else:
            raw_proj = Path(self.project_dir).expanduser()
            candidate = raw_proj if raw_proj.is_absolute() else (self.workspace / raw_proj)
            resolved_proj = candidate.resolve()
            if not resolved_proj.is_relative_to(self.workspace):
                raise ValueError(
                    f"project_dir '{resolved_proj}' must reside inside workspace '{self.workspace}'"
                )
            self.project_dir = resolved_proj
        self.log_dir = Path(self.log_dir).expanduser()
        self.host = self.host.rstrip("/")

        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.token_budget < 500:
            raise ValueError("token_budget must be >= 500")


def load_config(
    config_path: str | Path | None = "config.yaml",
    overrides: dict[str, Any] | None = None,
) -> AgentConfig:
    """Build AgentConfig from YAML, environment variables, and CLI overrides."""
    raw: dict[str, Any] = {}

    # 1. Load YAML file if it exists (missing default config.yaml is non-fatal).
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw.update({k: v for k, v in loaded.items() if v is not None})

    # 2. Apply environment variable overrides (CODEFORGE_<FIELD>).
    env_specs: dict[str, tuple[str, Any]] = {
        "CODEFORGE_MODEL": ("model", str),
        "CODEFORGE_HOST": ("host", str),
        "CODEFORGE_MAX_STEPS": ("max_steps", int),
        "CODEFORGE_MAX_RETRIES": ("max_retries", int),
        "CODEFORGE_WORKSPACE": ("workspace", Path),
        "CODEFORGE_PROJECT_DIR": ("project_dir", Path),
        "CODEFORGE_TOKEN_BUDGET": ("token_budget", int),
        "CODEFORGE_SHELL_TIMEOUT": ("shell_timeout", int),
        "CODEFORGE_MAX_OUTPUT_CHARS": ("max_output_chars", int),
        "CODEFORGE_AUTO_APPROVE": ("auto_approve", _parse_bool),
        "CODEFORGE_LOG_DIR": ("log_dir", Path),
        "CODEFORGE_JSON_FALLBACK_RETRIES": ("json_fallback_retries", int),
        "CODEFORGE_REQUEST_TIMEOUT": ("request_timeout", int),
    }
    for env_key, (field_name, caster) in env_specs.items():
        env_val = os.environ.get(env_key)
        if env_val is not None and env_val != "":
            raw[field_name] = caster(env_val)

    # 3. Apply explicit CLI / caller overrides (ignoring None values).
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                raw[key] = value

    # Coerce types when loaded from YAML or mixed sources.
    if "auto_approve" in raw:
        raw["auto_approve"] = _parse_bool(raw["auto_approve"])

    known_fields = set(AgentConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in known_fields}
    return AgentConfig(**filtered)
