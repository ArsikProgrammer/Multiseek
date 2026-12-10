"""Run storage, retention and deletion."""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path

from .config import settings, ensure_dirs

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_act_id(act_id: str) -> str:
    cleaned = _SAFE.sub("_", act_id).strip("._")[:60]
    return cleaned or "act"


def new_run_dir(act_id: str) -> Path:
    ensure_dirs()
    name = f"{safe_act_id(act_id)}__{uuid.uuid4().hex[:10]}"
    path = settings.runs_root / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def runs_for_act(act_id: str) -> list[Path]:
    if not settings.runs_root.is_dir():
        return []
    prefix = f"{safe_act_id(act_id)}__"
    found = [p for p in settings.runs_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    return sorted(found, key=lambda p: p.stat().st_mtime)


def latest_run(act_id: str) -> Path | None:
    runs = runs_for_act(act_id)
    return runs[-1] if runs else None


def save_json(run_dir: Path, name: str, payload: dict) -> Path:
    path = run_dir / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def delete_runs(act_id: str) -> int:
    deleted = 0
    for path in runs_for_act(act_id):
        shutil.rmtree(path, ignore_errors=True)
        deleted += 1
    return deleted


def cleanup_expired(days: int | None = None) -> int:
    retention = settings.retention_days if days is None else days
    if retention <= 0 or not settings.runs_root.is_dir():
        return 0
    cutoff = time.time() - retention * 86400
    removed = 0
    for path in settings.runs_root.iterdir():
        if not path.is_dir():
            continue
        try:
            if path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed
