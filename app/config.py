"""Application settings loaded from environment variables / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: str) -> Path:
    raw = os.getenv(name, "").strip() or default
    path = Path(raw)
    return path if path.is_absolute() else (ROOT / path)


def _keys() -> tuple[str, ...]:
    raw = os.getenv("API_KEYS", "dev-key-pilot")
    return tuple(k.strip() for k in raw.split(",") if k.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = "Multiseek"
    version: str = "0.2.0"
    demo_mode: bool = _bool("DEMO_MODE", True)
    api_keys: tuple[str, ...] = _keys()
    secret_key: str = os.getenv("SECRET_KEY", "change-me-in-production")

    media_root: Path = _path("MEDIA_ROOT", "data/media")
    runs_root: Path = _path("RUNS_ROOT", "data/media/runs")
    dataset_root: Path = _path("DATASET_ROOT", "data/media/dataset")
    profile_dir: Path = ROOT / "profiles"

    max_photos_per_side: int = _int("MAX_PHOTOS_PER_SIDE", 12)
    max_image_bytes: int = _int("MAX_IMAGE_BYTES", 15 * 1024 * 1024)
    max_total_bytes: int = _int("MAX_TOTAL_BYTES", 90 * 1024 * 1024)
    fetch_timeout_s: float = _float("FETCH_TIMEOUT_S", 15.0)
    fetch_concurrency: int = 4

    allow_http: bool = _bool("ALLOW_HTTP", True)
    allow_private_hosts: bool = _bool("ALLOW_PRIVATE_HOSTS", True)

    rate_limit_per_minute: int = _int("RATE_LIMIT_PER_MINUTE", 60)
    max_concurrency: int = _int("MAX_CONCURRENCY", 2)

    retention_days: int = _int("RETENTION_DAYS", 30)
    max_image_side: int = _int("MAX_IMAGE_SIDE", 1440)
    artifact_ttl_s: int = _int("ARTIFACT_TTL_S", 3600)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()


def ensure_dirs() -> None:
    for path in (settings.media_root, settings.runs_root, settings.dataset_root):
        path.mkdir(parents=True, exist_ok=True)
