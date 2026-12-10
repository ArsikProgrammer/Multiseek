"""Capture quality estimation for input photos."""
from __future__ import annotations

import math

import cv2
import numpy as np


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def analyze_quality(image_rgb: np.ndarray) -> dict:
    """Estimate sharpness, exposure and a combined quality score in 0..1."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    scale = 800.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    sharpness = float(cv2.Laplacian(small, cv2.CV_32F).var())
    bright = float(gray.mean()) / 255.0
    clipped_dark = float((gray <= 3).mean())
    clipped_bright = float((gray >= 252).mean())

    sharp_norm = _clamp(math.log1p(sharpness) / math.log1p(700.0))
    clipped = _clamp((clipped_dark + clipped_bright) / 0.25)
    exposure = _clamp(1.0 - abs(bright - 0.48) / 0.42)
    score = 0.55 * sharp_norm + 0.25 * (1.0 - clipped) + 0.20 * exposure

    return {
        "sharpness": round(sharpness, 1),
        "brightness": round(bright, 3),
        "clipped_dark": round(clipped_dark, 4),
        "clipped_bright": round(clipped_bright, 4),
        "score": round(_clamp(score), 3),
    }


def quality_warnings(return_quality: dict, handover_quality: dict) -> list[str]:
    warnings: list[str] = []
    if return_quality["sharpness"] < 25.0:
        warnings.append("return photo is blurry")
    elif return_quality["sharpness"] < handover_quality["sharpness"] * 0.30:
        warnings.append("return photo is much softer than handover photo")
    if return_quality["clipped_bright"] > 0.12:
        warnings.append("return photo has large overexposed areas")
    if return_quality["clipped_dark"] > 0.20:
        warnings.append("return photo has large underexposed areas")
    if return_quality["brightness"] < 0.16:
        warnings.append("return photo is very dark")
    return warnings
