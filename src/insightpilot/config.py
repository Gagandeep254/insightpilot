"""Application settings, loaded from environment variables or a .env file."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Export KEY=VALUE lines from .env into os.environ (without overriding).

    Needed so the Anthropic SDK sees ANTHROPIC_API_KEY defined in .env.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_dotenv()


class Settings(BaseSettings):
    """All knobs are overridable with INSIGHTPILOT_<NAME> env vars.

    Provider API keys (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY, ...) are
    read from the environment / .env; see insightpilot/providers.py.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_prefix="INSIGHTPILOT_", extra="ignore"
    )

    provider: Literal["gemini", "groq", "openrouter", "ollama", "anthropic",
                      "openai_compatible"] = "gemini"
    model: str | None = None  # None = the provider's default model
    # Comma-separated failover chain, e.g. "ollama" or "ollama:qwen3:4b,groq".
    fallback_providers: str = ""
    base_url: str | None = None  # override the provider's endpoint
    min_seconds_between_calls: float | None = None  # None = provider default
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"  # Claude only
    max_tokens: int = 16000
    enable_refusal_fallback: bool = True

    db_path: Path = PROJECT_ROOT / "data" / "ecommerce.db"
    max_result_rows: int = 200
    max_tool_result_chars: int = 12000
    query_timeout_s: float = 10.0

    max_agent_steps: int = 14
    max_revisions: int = 1

    save_runs: bool = True
    runs_dir: Path = PROJECT_ROOT / "runs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
