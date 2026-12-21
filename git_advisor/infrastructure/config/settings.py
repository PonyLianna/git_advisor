"""Typed application settings (pydantic-settings) with `.git-advisor.json` overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GIT_ADVISOR_", extra="ignore")

    database: Path | None = None
    index_cache_dir: Path = Field(default_factory=lambda: Path.home() / ".git-advisor" / "indexes")
    log_level: str = "WARNING"
    request_timeout_seconds: float = 30.0
    mcp_preset: str = "review"
    fallback_to_sources: bool = True

    @classmethod
    def for_repo(cls, repo: Path | None = None) -> "Settings":
        values: dict[str, Any] = {}
        if repo is not None:
            config_path = Path(repo) / ".git-advisor.json"
            if config_path.is_file():
                try:
                    data = json.loads(config_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    data = {}
                if isinstance(data, dict):
                    values["database"] = data.get("database") or values.get("database")
        return cls(**values)


def load_project_config(repo: Path) -> dict[str, Any]:
    """Read the optional project config; invalid JSON is ignored rather than crashing CLI startup."""
    config_path = Path(repo) / ".git-advisor.json"
    if not config_path.is_file():
        return {}
    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}
