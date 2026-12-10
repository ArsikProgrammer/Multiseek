"""Per-equipment detection profiles loaded from YAML."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import settings

DEFAULT: dict = {
    # detection sensitivity (higher = detects weaker differences)
    "sensitivity": 1.0,
    # structural (luminance) detector
    "structural_min_delta": 0.020,
    "structural_z": 5.0,
    # chromatic detector (stains, contamination)
    "chroma_min_delta": 7.0,
    # ridge detector (thin lines / scratches), 0-255 units
    "ridge_min_delta": 9.0,
    # edge loss detector (missing parts)
    "edge_gap": 0.16,
    # sorting / filtering
    "min_area_fraction": 0.00006,
    "min_blob_px": 36,
    "min_report_confidence": 0.30,
    "verdict_min_confidence": 0.56,
    "max_differences": 10,
    # guards
    "reflection_value": 246,
    "texture_guard": 0.18,
    "merge_iou": 0.18,
    # classification hints
    "glossy": False,
}


@dataclass(frozen=True)
class Profile:
    name: str
    values: dict

    def __getitem__(self, key: str):
        return self.values[key]

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def merged(self, override: dict | None) -> "Profile":
        if not override:
            return self
        values = dict(self.values)
        values.update(override)
        return Profile(self.name, values)


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


@lru_cache(maxsize=32)
def load_profile(equipment_type: str) -> Profile:
    values = dict(DEFAULT)
    values.update(_read_yaml(settings.profile_dir / "default.yaml"))
    name = "default"
    safe_type = "".join(c for c in equipment_type if c.isalnum() or c in "._-")
    path = settings.profile_dir / f"{safe_type}.yaml"
    if safe_type and path.is_file():
        values.update(_read_yaml(path))
        name = safe_type
    return Profile(name, values)
