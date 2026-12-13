"""FastAPI application entry point."""

import logging

from fastapi import FastAPI

from backend.config import get_settings

settings = get_settings()
logging.basicConfig(level=settings.log_level)

app = FastAPI(title=settings.app_name, version="0.1.0")


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report whether the API process is serving requests."""
    return {"status": "ok", "service": "api"}
