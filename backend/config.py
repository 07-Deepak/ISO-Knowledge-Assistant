"""Environment-based application configuration."""

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str
    app_env: str
    log_level: str
    gemini_api_key: str | None
    gemini_model: str


def get_settings() -> Settings:
    """Load settings from the environment and an optional local .env file."""
    load_dotenv(override=False)

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    if not isinstance(logging.getLevelName(log_level), int):
        raise ValueError(f"Invalid LOG_LEVEL: {log_level}")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return Settings(
        app_name="AI Cybersecurity Investigation Agent",
        app_env=os.getenv("APP_ENV", "development"),
        log_level=log_level,
        gemini_api_key=api_key or None,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    )
