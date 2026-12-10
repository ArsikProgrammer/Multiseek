"""Visual artifacts: bounding boxes, heatmap and a three-panel montage."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .pipeline.types import DiffItem, PairAnalysis

COLORS = {
    "scratch": (230, 60, 60),
    "chip": (240, 140, 40),
    "dent": (230, 200, 50),
    "missing_part": (200, 80, 220),
    "contamination": (60, 200, 220),
    "other": (220, 220, 220),
}
LABELS = {
    "scratch": "SCRATCH",
    "chip": "CHIP",
    "dent": "DENT",
    "missing_part": "MISSING PART",
    "contamination": "STAIN",
    "other": "OTHER",
}


def draw_overlay(image_rgb: np.ndarray, items: list[DiffItem]) -> np.ndarray:
    canvas = image_rgb.copy()
    for item in items:
        x1, y1, x2, y2 = item.bbox_work
        color = COLORS.get(item.category, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        text = f"{LABELS.get(item.category, 'OTHER')} {item.confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        ty = max(y1 - 6, th + 6)
        cv2.rectangle(
            canvas,
            (x1, ty - th - 5),
            (x1 + tw + 8, ty + 4),
            color,
            thickness=-1,
        )
        cv2.putText(
            canvas,
            text,
            (x1 + 4, ty),
            font,
            scale,
            (20, 20, 20),
            thickness,
            lineType=cv2.LINE_AA,
        )
    return canvas


def heatmap(residual: np.ndarray | None, mask: np.ndarray | None) -> np.ndarray | None:
    if residual is None or mask is None:
        return None
    magnitude = np.abs(residual)
    valid = magnitude[mask > 0]
    if valid.size == 0:
        return None
    scale = float(np.percentile(valid, 99.5))
    scale = max(scale, 0.04)
    normalized = np.clip(magnitude / scale, 0.0, 1.0)
    colored = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[mask == 0] = (26, 28, 34)
    return colored


def _resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = height / max(h, 1)
    return cv2.resize(
        image, (max(1, int(w * scale)), height), interpolation=cv2.INTER_AREA
    )


def montage(pair: PairAnalysis, overlay: np.ndarray, heat: np.ndarray | None) -> np.ndarray:
    panels = [pair.handover.image, pair.warped_return if pair.warped_return is not None else pair.return_photo.image]
    panels.append(overlay)
    if heat is not None:
        panels.append(heat)
    height = 520
    resized = [_resize_to_height(p, height) for p in panels]
    separator = np.full((height, 6, 3), (18, 20, 24), dtype=np.uint8)
    out = resized[0]
    for panel in resized[1:]:
        out = np.hstack([out, separator, panel])
    labels = ["HANDOVER", "RETURN (ALIGNED)", "DETECTIONS", "RESIDUAL HEATMAP"]
    for index, panel in enumerate(resized):
        x = sum(p.shape[1] + 6 for p in resized[:index])
        cv2.putText(
            out,
            labels[index],
            (x + 10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            lineType=cv2.LINE_AA,
        )
    return out


def save_jpeg(path: Path, image_rgb: np.ndarray, quality: int = 88) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return path
