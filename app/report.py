"""Standalone HTML report with embedded images."""
from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import ROOT, settings
from .pipeline.engine import ActAnalysis

CATEGORY_RU = {
    "scratch": "Царапина",
    "chip": "Скол",
    "dent": "Вмятина",
    "missing_part": "Отсутствует деталь",
    "contamination": "Загрязнение",
    "other": "Прочее",
}

_env = Environment(
    loader=FileSystemLoader(str(ROOT / "app" / "templates")),
    autoescape=select_autoescape(["html"]),
)


def _b64(path: Path) -> str:
    if not path.is_file():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_report(
    analysis: ActAnalysis,
    run_dir: Path,
    response: dict,
    artifacts: list[dict[str, str]],
    unit_id: str,
    equipment_type: str,
    processing_ms: float,
) -> Path:
    pairs = []
    for pair, files in zip(analysis.pairs, artifacts):
        images = {}
        for label, key in (
            ("Выдача", "handover"),
            ("Возврат (совмещён)", "return"),
            ("Разметка различий", "overlay"),
            ("Карта различий", "heatmap"),
        ):
            filename = files.get(key)
            if filename:
                encoded = _b64(run_dir / filename)
                if encoded:
                    images[label] = encoded
        pairs.append(
            {
                "angle": pair.angle,
                "status": pair.status,
                "alignment": pair.alignment,
                "warnings": pair.warnings,
                "timings_ms": pair.timings,
                "images": images,
            }
        )

    max_confidence = max(
        (d.confidence for d in analysis.differences), default=0.0
    )
    template = _env.get_template("report.html")
    html = template.render(
        act_id=analysis.act_id,
        unit_id=unit_id,
        equipment_type=equipment_type,
        profile=analysis.profile.name,
        verdict=analysis.verdict,
        differences=analysis.differences,
        reasons=analysis.reasons,
        pairs=pairs,
        max_confidence=max_confidence,
        processing_ms=processing_ms,
        response_json=json.dumps(response, ensure_ascii=False, indent=2),
        category_ru=CATEGORY_RU,
        created_at=datetime.now().strftime("%d.%m.%Y %H:%M"),
        version=settings.version,
    )
    path = run_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
