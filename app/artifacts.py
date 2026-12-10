"""Save visual artifacts for each compared pair."""
from __future__ import annotations

from pathlib import Path

from .pipeline.engine import ActAnalysis
from .pipeline.types import PairAnalysis
from .render import draw_overlay, heatmap, montage, save_jpeg


def save_artifacts(analysis: ActAnalysis, run_dir: Path) -> list[dict[str, str]]:
    saved: list[dict[str, str]] = []
    for index, pair in enumerate(analysis.pairs, start=1):
        entry: dict[str, str] = {}
        prefix = f"pair_{index:02d}"
        handover = save_jpeg(run_dir / f"{prefix}_handover.jpg", pair.handover.image)
        entry["handover"] = handover.name

        if pair.warped_return is None:
            raw = save_jpeg(run_dir / f"{prefix}_return.jpg", pair.return_photo.image)
            entry["return"] = raw.name
            saved.append(entry)
            continue

        aligned = save_jpeg(run_dir / f"{prefix}_return.jpg", pair.warped_return)
        entry["return"] = aligned.name
        overlay_image = draw_overlay(pair.handover.image, pair.differences)
        overlay = save_jpeg(run_dir / f"{prefix}_overlay.jpg", overlay_image)
        entry["overlay"] = overlay.name

        heat = heatmap(pair.residual, pair.overlap_mask)
        if heat is not None:
            heat_path = save_jpeg(run_dir / f"{prefix}_heatmap.jpg", heat)
            entry["heatmap"] = heat_path.name
        summary = montage(pair, overlay_image, heat)
        entry["montage"] = save_jpeg(run_dir / f"{prefix}_montage.jpg", summary).name
        saved.append(entry)
    return saved


def pair_report_images(
    pair: PairAnalysis, files: dict[str, str]
) -> dict[str, str]:
    return {
        "Выдача": files.get("handover", ""),
        "Возврат": files.get("return", ""),
        "Разметка": files.get("overlay", ""),
        "Карта различий": files.get("heatmap", ""),
    }
