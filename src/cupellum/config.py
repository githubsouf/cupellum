"""Settings, read once from the environment (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[2]


def env(name: str, default: str) -> str:
    """Read CUPELLUM_<name>, falling back to the pre-rename SOULFLAME_<name>."""
    return os.getenv(f"CUPELLUM_{name}") or os.getenv(f"SOULFLAME_{name}") or default


@dataclass  # not frozen: tests and scripts override a field on purpose
class Settings:
    mistral_api_key: str | None = os.getenv("MISTRAL_API_KEY") or None
    mistral_model: str = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY") or None
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    openrouter_api_key: str | None = os.getenv("OPENROUTER_API_KEY") or None  # Jev judge
    # where Jev-style judge requests go; point it at a local llm2jev server to judge offline
    jev_url: str = env("JEV_URL", "https://openrouter.ai/api/v1/systemone")
    judge_model: str = env("JUDGE_MODEL", "claude-haiku-5-5")
    db_path: Path = ROOT / env("DB", "results/cupellum.db")
    max_calls_per_run: int = int(env("MAX_CALLS_PER_RUN", "200"))
    request_timeout_s: float = float(env("TIMEOUT", "60"))


settings = Settings()
