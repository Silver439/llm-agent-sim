"""Configuration helpers for DeepSeek-compatible OpenAI calls."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
VALID_THINKING_MODES = {"disabled", "enabled"}


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str
    model: str


class MissingApiKeyError(RuntimeError):
    """Raised when the API key is required but unavailable."""


def load_settings(require_api_key: bool = False) -> Settings:
    """Load settings from .env and process environment variables."""
    load_dotenv(PROJECT_ROOT / ".env")
    settings = Settings(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    )
    if require_api_key and not settings.api_key:
        raise MissingApiKeyError(
            "DEEPSEEK_API_KEY is missing. Create .env from .env.example or set the environment variable."
        )
    return settings


def validate_thinking_mode(thinking: str) -> str:
    """Validate DeepSeek thinking mode used in extra_body."""
    if thinking not in VALID_THINKING_MODES:
        allowed = ", ".join(sorted(VALID_THINKING_MODES))
        raise ValueError(f"Invalid thinking mode '{thinking}'. Expected one of: {allowed}.")
    return thinking

