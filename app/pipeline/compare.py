"""Core comparison of one aligned photo pair.

The detector is an ensemble of four independent cues:

* photometric residual (after robust illumination matching and detrending)
* chromatic residual (contamination, stains)
* ridge / thin-line response (scratches)
* edge-loss response (missing parts, heavy damage)

Each blob is described by geometric and photometric features, then scored
against category profiles. The service never makes a final verdict on damage:
it returns evidence and a confidence for a human reviewer.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

from .align import register
from .profiles import Profile
from .quality import quality_warnings
from .types import DiffItem, PairAnalysis, Photo

EPS = 1e-6
DEBUG = os.getenv("Multiseek_DEBUG") == "1"
CATEGORIES = ("scratch", "chip", "dent", "missing_part", "contamination", "other")


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if value >= high else 0.0
    return _clamp((value - low) / (high - low))


def _fall(value: float, high: float, low: float) -> float:
    return 1.0 - _ramp(value, low, high)


def _robust_linear(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Fit target ~ k * source + b with two trimming passes."""
    k, b = 1.0, 0.0
    keep = np.ones(source.shape, dtype=bool)
    for _ in range(3):
        if keep.sum() < 800:
            break
        design = np.stack([source[keep], np.ones(int(keep.sum()))], axis=1)
        solution, *_ = np.linalg.lstsq(design, target[keep], rcond=None)
        k, b = float(solution[0]), float(solution[1])
        residual = target - (k * source + b)
        mad = float(np.median(np.abs(residual)))
        keep = np.abs(residual) <= max(2.5, 4.0 * mad)
    return float(np.clip(k, 0.45, 2.2)), float(np.clip(b, -70.0, 70.0))


def _match_illumination(
    lab_a: np.ndarray, lab_b: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    flat_mask = mask.ravel().astype(bool)
    flat_a = lab_a.reshape(-1, 3)
    flat_b = lab_b.reshape(-1, 3)
    idx = np.flatnonzero(flat_mask)
    if idx.size < 500:
        return lab_b
    step = max(1, idx.size // 120_000)
    sel = idx[::step]
    out = lab_b.copy()
    for channel in range(3):
        k, b = _robust_linear(flat_b[sel, channel], flat_a[sel, channel])
        out[..., channel] = np.clip(out[..., channel] * k + b, 0.0, 255.0)
    return out


def _detrend(residual: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove a smooth second-order lighting field, keep local damage."""
    h, w = residual.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 400:
        return residual, np.zeros_like(residual)
    step = max(1, ys.size // 60_000)
    ys, xs = ys[::step], xs[::step]
    xn = (xs / max(w - 1, 1)) * 2.0 - 1.0
    yn = (ys / max(h - 1, 1)) * 2.0 - 1.0
    basis = np.stack(
        [np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=1
    )
    values = residual[ys, xs]
    keep = np.ones(values.shape, dtype=bool)
    coef = np.zeros(6)
    for _ in range(3):
        if keep.sum() < 300:
            break
        coef, *_ = np.linalg.lstsq(basis[keep], values[keep], rcond=None)
        fit = basis @ coef
        deviation = values - fit
        mad = float(np.median(np.abs(deviation - np.median(deviation))))
        keep = np.abs(deviation) <= max(0.015, 4.5 * mad)

    yy, xx = np.mgrid[0:h, 0:w]
    X = (xx / max(w - 1, 1)) * 2.0 - 1.0
    Y = (yy / max(h - 1, 1)) * 2.0 - 1.0
    field = (
        coef[0]
        + coef[1] * X
        + coef[2] * Y
        + coef[3] * X * X
        + coef[4] * X * Y
        + coef[5] * Y * Y
    )
    return residual - field, field


def _ridge_map(gray: np.ndarray) -> np.ndarray:
    out = np.zeros(gray.shape, dtype=np.float32)
    for size in (3, 5, 7, 9):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
        black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        out = np.maximum(out, np.maximum(top, black))
    return out


def _clean_mask(mask: np.ndarray, min_px: int, open_size: int = 3) -> np.ndarray:
    """Remove speckle before clustering so detectors do not flood into one blob."""
    u8 = mask.astype(np.uint8) * 255
    if open_size > 0:
        kernel = np.ones((open_size, open_size), np.uint8)
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    out = np.zeros_like(u8)
    for index in range(1, count):
        if stats[index, 4] >= min_px:
            out[labels == index] = 255
    return out > 0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _classify(
    f: dict, p: Profile, threshold: float
) -> tuple[str, float, str]:
    elongation = f["elongation"]
    thin_shape = _ramp(elongation, 1.8, 4.0) * _ramp(f["fill"], 0.20, 0.50)
    ridge_ev = _ramp(f["ridge"], p["ridge_min_delta"] * 0.5, p["ridge_min_delta"] * 2.0)
    small = _fall(f["area_frac"], 0.05, 0.012)
    compact = _fall(elongation, 3.2, 1.7)
    hard = _ramp(f["edge_b"], 0.02, 0.10)
    contrast = _ramp(f["mean_abs"], threshold * 1.2, 0.16)
    chroma_ev = _ramp(
        f["mean_chroma"], p["chroma_min_delta"] * 1.1, p["chroma_min_delta"] * 2.4
    )
    chroma_share = f["mean_chroma"] / (
        f["mean_chroma"] + f["mean_abs"] * 160.0 + EPS
    )
    smooth = _fall(f["smoothness"], 0.55, 0.14)
    big = _ramp(f["area_frac"], 0.004, 0.030)
    lost_detail = _ramp(f["edge_a"] - f["edge_b"], 0.03, 0.14)
    rim_ev = _ramp(f.get("rim", 0.0), 0.02, 0.12)
    sharp = _ramp(f.get("ring_ratio", 1.0), 1.5, 3.0)

    scores = {
        "scratch": 0.50 * thin_shape + 0.30 * ridge_ev + 0.20 * small,
        "chip": (
            0.26 * compact
            + 0.26 * hard
            + 0.25 * contrast
            + 0.13 * small
            + 0.10 * sharp
        )
        * (1.0 - 0.35 * _ramp(f["area_frac"], 0.0025, 0.01))
        * (1.0 - 0.45 * lost_detail)
        * (1.0 - 0.35 * smooth),
        "dent": (
            0.34 * smooth
            + 0.22 * compact
            + 0.16 * contrast
            + 0.12 * small
            + 0.06 * _fall(hard, 0.075, 0.02)
            + 0.16 * _ramp(f["area_frac"], 0.0015, 0.010)
        )
        * (1.0 - 0.40 * rim_ev)
        * (0.62 + 0.38 * _fall(f.get("ring_ratio", 1.0), 2.4, 1.2))
        * (1.0 - 0.35 * lost_detail),
        "missing_part": (
            0.18 * big
            + 0.30 * lost_detail
            + 0.22 * rim_ev
            + 0.12 * hard
            + 0.10 * contrast
            + 0.08 * _ramp(lost_detail, 0.10, 0.35)
        ),
        "contamination": (
            0.50 * chroma_share
            + 0.32 * chroma_ev
            + 0.18 * smooth
        )
        * (1.0 - 0.30 * hard),
        "other": 0.08,
    }
    category = max(scores, key=scores.get)
    best = scores[category]
    reason_map = {
        "scratch": "thin elongated ridge",
        "chip": "compact hard-edged spot",
        "dent": "smooth shading change",
        "missing_part": "loss of edges and structure",
        "contamination": "color shift with soft shape",
        "other": "unclassified difference",
    }
    return category, float(best), reason_map[category]


def _confidence(
    f: dict,
    category_score: float,
    threshold: float,
    ridge_thr: float,
    chroma_thr: float,
    edge_gap: float,
    align_quality: float,
    photo_quality: float,
) -> float:
    structural = _ramp(f["mean_abs"], threshold, threshold * 2.6)
    ridge = _ramp(f["ridge"], ridge_thr, ridge_thr * 3.0)
    chroma = _ramp(f["mean_chroma"], chroma_thr, chroma_thr * 2.6)
    lost = _ramp(f["edge_a"] - f["edge_b"], edge_gap, edge_gap * 2.2)
    strength = max(structural, 0.92 * ridge, 0.88 * chroma, 0.92 * lost)
    peak = _ramp(f["peak_abs"], threshold * 1.2, threshold * 5.0)
    size_support = _ramp(f["area_frac"], 0.0003, 0.004)
    base = (
        0.08
        + 0.30 * category_score
        + 0.34 * strength
        + 0.12 * size_support
        + 0.16 * peak
    )
    base *= 0.72 + 0.28 * align_quality
    base *= 0.86 + 0.14 * photo_quality
    # Differences that sit almost entirely on textured edges are usually
    # resampling ghosts, not damage.
    base *= 1.0 - 0.45 * _ramp(f.get("edge_frac", 0.0), 0.55, 0.9)
    return _clamp(base, 0.05, 0.97)


def _blob_features(
    comp: np.ndarray,
    residual: np.ndarray,
    chroma: np.ndarray,
    dens_a: np.ndarray,
    dens_b: np.ndarray,
    ridge_delta: np.ndarray,
    grad_r: np.ndarray,
    sat: np.ndarray,
    texture: np.ndarray,
    image_area: int,
) -> dict | None:
    ys, xs = np.nonzero(comp)
    if ys.size == 0:
        return None
    area = int(ys.size)
    points = np.column_stack([xs, ys]).astype(np.int32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(points)
    rw, rh = max(rw, 1.0), max(rh, 1.0)
    elongation = max(rw, rh) / max(min(rw, rh), 1.0)
    fill = area / (rw * rh)

    values = residual[comp]
    mean_abs = float(np.mean(np.abs(values)))
    peak_abs = float(np.percentile(np.abs(values), 95))
    chroma_mean = float(np.mean(chroma[comp]))
    grad_median = float(np.median(grad_r[comp]))

    ring = cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring &= ~comp
    if ring.any():
        rim = float(np.mean(dens_b[ring])) - float(np.mean(dens_b[comp]))
        ring_residual = float(np.mean(np.abs(residual[ring])))
    else:
        rim = 0.0
        ring_residual = mean_abs
    ring_ratio = mean_abs / max(ring_residual, 1e-4)

    return {
        "area": area,
        "area_frac": area / image_area,
        "elongation": float(elongation),
        "fill": float(min(1.0, fill)),
        "mean_abs": mean_abs,
        "peak_abs": peak_abs,
        "mean_chroma": chroma_mean,
        "edge_a": float(np.mean(dens_a[comp])),
        "edge_b": float(np.mean(dens_b[comp])),
        "ridge": float(np.mean(ridge_delta[comp])),
        "smoothness": float(grad_median / (mean_abs + EPS)),
        "polarity": int(np.sign(float(np.mean(values)))),
        "sat_frac": float(np.mean(sat[comp])),
        "edge_frac": float(np.mean(texture[comp] > 0.12)),
        "rim": max(0.0, rim),
        "ring_ratio": float(ring_ratio),
        "signed_mean": float(np.mean(values)),
    }


def _boxes_close(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 12) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        ax2 + pad < bx1
        or bx2 + pad < ax1
        or ay2 + pad < by1
        or by2 + pad < ay1
    )


def _merge(items: list[DiffItem], merge_iou: float) -> list[DiffItem]:
    items = sorted(items, key=lambda d: d.confidence, reverse=True)
    merged: list[DiffItem] = []
    for item in items:
        target = None
        for kept in merged:
            if (
                _iou(kept.bbox_work, item.bbox_work) >= merge_iou
                or _boxes_close(kept.bbox_work, item.bbox_work)
            ):
                target = kept
                break
        if target is None:
            merged.append(item)
            continue
        x1 = min(target.bbox_work[0], item.bbox_work[0])
        y1 = min(target.bbox_work[1], item.bbox_work[1])
        x2 = max(target.bbox_work[2], item.bbox_work[2])
        y2 = max(target.bbox_work[3], item.bbox_work[3])
        target.bbox_work = (x1, y1, x2, y2)
        target.confidence = max(target.confidence, item.confidence)
    return merged


def compare_pair(photo_a: Photo, photo_b: Photo, profile: Profile, angle: str) -> PairAnalysis:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    H, alignment, warped, mask = register(photo_a.image, photo_b.image)
    timings["align"] = (time.perf_counter() - t_start) * 1000.0

    warnings = quality_warnings(photo_b.quality, photo_a.quality)
    if not alignment.ok or warped is None or mask is None:
        if alignment.note:
            warnings.append(alignment.note)
        return PairAnalysis(
            angle=angle,
            handover=photo_a,
            return_photo=photo_b,
            alignment=alignment,
            status="alignment_failed",
            differences=[],
            warnings=warnings,
            residual=None,
            overlap_mask=None,
            warped_return=None,
            timings=timings,
        )

    mask_bool = mask > 0
    ref_lab = cv2.cvtColor(photo_a.image, cv2.COLOR_RGB2LAB).astype(np.float32)
    mov_lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)

    t0 = time.perf_counter()
    mov_lab = _match_illumination(ref_lab, mov_lab, mask_bool)

    # Structural comparison runs at reduced resolution: downsampling suppresses
    # resampling and JPEG texture noise, while visible damage stays visible.
    h, w = mask_bool.shape
    ds = 2 if min(h, w) >= 800 else 1
    sw, sh = max(1, w // ds), max(1, h // ds)
    ref_small = cv2.resize(ref_lab[..., 0], (sw, sh), interpolation=cv2.INTER_AREA)
    mov_small = cv2.resize(mov_lab[..., 0], (sw, sh), interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    residual_small = (mov_small - ref_small) / 255.0
    residual_small, _ = _detrend(residual_small.astype(np.float32), mask_small)
    residual_small = residual_small.astype(np.float32)
    small_values = (
        residual_small[mask_small] if mask_small.any() else np.zeros(1, np.float32)
    )
    sigma = max(float(np.median(np.abs(small_values))) * 1.4826, 0.0030)
    threshold = max(
        profile["structural_min_delta"], profile["structural_z"] * sigma
    ) / profile["sensitivity"]

    if ds > 1:
        residual = cv2.resize(
            residual_small, (w, h), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        struct_small = (np.abs(residual_small) > threshold) & mask_small
        struct = cv2.resize(
            struct_small.astype(np.uint8) * 255, (w, h),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    else:
        residual = residual_small.astype(np.float32)
        struct = (np.abs(residual) > threshold) & mask_bool

    reflection = int(profile["reflection_value"])
    saturated = (photo_a.image.max(axis=2) >= reflection) | (
        warped.max(axis=2) >= reflection
    )
    sat = cv2.dilate(saturated.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    ref_l = ref_lab[..., 0]
    mov_l = mov_lab[..., 0]
    gx = cv2.Sobel(ref_l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ref_l, cv2.CV_32F, 0, 1, ksize=3)
    grad_ref = np.sqrt(gx * gx + gy * gy) / 255.0
    gx2 = cv2.Sobel(mov_l, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(mov_l, cv2.CV_32F, 0, 1, ksize=3)
    grad_mov = np.sqrt(gx2 * gx2 + gy2 * gy2) / 255.0
    texture = cv2.blur(np.minimum(grad_ref, grad_mov), (9, 9))

    struct &= mask_bool & ~sat
    guard = (texture > profile["texture_guard"]) & (
        np.abs(residual) < threshold * 1.7
    )
    struct &= ~guard

    d_a = mov_lab[..., 1] - ref_lab[..., 1]
    d_b = mov_lab[..., 2] - ref_lab[..., 2]
    # Remove smooth color drift (white balance, tint), keep local stains.
    d_a = d_a - cv2.GaussianBlur(d_a, (0, 0), 18)
    d_b = d_b - cv2.GaussianBlur(d_b, (0, 0), 18)
    chroma_full = np.sqrt(d_a * d_a + d_b * d_b)
    chroma_thr = profile["chroma_min_delta"] / profile["sensitivity"]
    if ds > 1:
        sat_small = cv2.resize(
            sat.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
        ) > 0
        chroma_small = cv2.resize(
            chroma_full, (sw, sh), interpolation=cv2.INTER_AREA
        )
        chroma_small = cv2.GaussianBlur(chroma_small, (0, 0), 1.2)
        chroma_mask_small = (
            (chroma_small > chroma_thr) & mask_small & ~sat_small
        )
        chroma_mask = cv2.resize(
            chroma_mask_small.astype(np.uint8) * 255, (w, h),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        chroma = cv2.resize(chroma_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        chroma = cv2.GaussianBlur(chroma_full, (0, 0), 1.2)
        chroma_mask = (chroma > chroma_thr) & mask_bool & ~sat

    ref_gray = cv2.cvtColor(photo_a.image, cv2.COLOR_RGB2GRAY)
    mov_gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    ridge_a = _ridge_map(ref_gray)
    ridge_b = _ridge_map(mov_gray)
    ridge_delta = np.maximum(ridge_b - ridge_a, 0.0)
    ridge_thr = profile["ridge_min_delta"] / profile["sensitivity"]
    ridge_mask = (ridge_delta > ridge_thr) & mask_bool & ~sat
    ridge_mask = cv2.dilate(
        ridge_mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)

    edges_a = cv2.Canny(ref_gray, 40, 110).astype(np.float32) / 255.0
    edges_b = cv2.Canny(mov_gray, 40, 110).astype(np.float32) / 255.0
    dens_a = cv2.boxFilter(edges_a, -1, (31, 31))
    dens_b = cv2.boxFilter(edges_b, -1, (31, 31))
    edge_mask = ((dens_a - dens_b) > profile["edge_gap"]) & mask_bool & ~sat

    timings["detectors"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    h, w = residual.shape
    image_area = h * w
    min_area = max(
        int(profile["min_blob_px"]), int(profile["min_area_fraction"] * image_area)
    )
    gxr = cv2.Sobel(residual, cv2.CV_32F, 1, 0, ksize=3)
    gyr = cv2.Sobel(residual, cv2.CV_32F, 0, 1, ksize=3)
    grad_r = np.sqrt(gxr * gxr + gyr * gyr)
    align_q = alignment.quality
    photo_q = min(photo_a.quality["score"], photo_b.quality["score"])
    margin = max(6, int(0.025 * min(h, w)))

    def collect(
        detector_mask: np.ndarray,
        min_px: int,
        open_size: int,
        require_line: bool = False,
    ) -> list[DiffItem]:
        u8 = detector_mask.astype(np.uint8) * 255
        if open_size > 0:
            u8 = cv2.morphologyEx(
                u8, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8)
            )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        found: list[DiffItem] = []
        for index in range(1, count):
            x, y, bw, bh, area = stats[index]
            if area < min_px or area > image_area * 0.35:
                continue
            comp = labels[y : y + bh, x : x + bw] == index
            features = _blob_features(
                comp,
                residual[y : y + bh, x : x + bw],
                chroma[y : y + bh, x : x + bw],
                dens_a[y : y + bh, x : x + bw],
                dens_b[y : y + bh, x : x + bw],
                ridge_delta[y : y + bh, x : x + bw],
                grad_r[y : y + bh, x : x + bw],
                sat[y : y + bh, x : x + bw],
                texture[y : y + bh, x : x + bw],
                image_area,
            )
            if features is None or features["sat_frac"] > 0.35:
                continue
            if require_line and features["elongation"] < 2.2:
                continue

            near_border = (
                x <= margin
                or y <= margin
                or x + bw >= w - margin
                or y + bh >= h - margin
            )
            long_streak = bw >= 0.22 * w or bh >= 0.22 * h
            if near_border and (long_streak or features["area_frac"] < 0.0008):
                continue

            lost = features["edge_a"] - features["edge_b"]
            structural_ok = features["mean_abs"] >= threshold * 0.70
            chroma_ok = (
                features["mean_chroma"] >= chroma_thr * 1.7
                and features["area_frac"] >= 0.0006
            )
            ridge_ok = (
                features["ridge"] >= ridge_thr * 1.6
                and features["elongation"] >= 2.2
            )
            lost_ok = (
                lost > profile["edge_gap"] * 1.2
                and features["area_frac"] > 0.003
                and features["mean_abs"] >= threshold * 0.7
            )
            if not (structural_ok or chroma_ok or ridge_ok or lost_ok):
                continue
            if (
                features["area_frac"] < 0.0004
                and features["mean_abs"] < threshold * 2.0
                and not ridge_ok
            ):
                continue

            category, score, reason = _classify(features, profile, threshold)
            confidence = _confidence(
                features,
                score,
                threshold,
                ridge_thr,
                chroma_thr,
                float(profile["edge_gap"]),
                align_q,
                photo_q,
            )
            if confidence < profile["min_report_confidence"]:
                continue

            pad = 3
            x1, y1 = max(0, int(x) - pad), max(0, int(y) - pad)
            x2, y2 = min(w, int(x + bw) + pad), min(h, int(y + bh) + pad)
            bbox_work = (x1, y1, x2, y2)
            bbox_original = (
                int(round(x1 * photo_a.scale_x)),
                int(round(y1 * photo_a.scale_y)),
                int(round(x2 * photo_a.scale_x)),
                int(round(y2 * photo_a.scale_y)),
            )
            evidence = {
                "area_px": features["area"],
                "area_fraction": round(features["area_frac"], 5),
                "elongation": round(features["elongation"], 2),
                "fill": round(features["fill"], 2),
                "mean_delta": round(features["mean_abs"], 4),
                "chroma_delta": round(features["mean_chroma"], 2),
                "edge_density_handover": round(features["edge_a"], 4),
                "edge_density_return": round(features["edge_b"], 4),
                "ridge": round(features["ridge"], 2),
                "smoothness": round(features["smoothness"], 3),
                "rim": round(features.get("rim", 0.0), 4),
                "ring_ratio": round(features.get("ring_ratio", 0.0), 3),
                "edge_fraction": round(features["edge_frac"], 2),
                "polarity": features["polarity"],
                "alignment_quality": align_q,
            }
            found.append(
                DiffItem(
                    category=category,
                    angle=angle,
                    bbox=bbox_original,
                    confidence=round(confidence, 3),
                    evidence=evidence,
                    reason=reason,
                    mask=comp,
                    bbox_work=bbox_work,
                )
            )
        return found

    items: list[DiffItem] = []
    items.extend(collect(struct, max(36, int(min_area * 0.5)), 3))
    items.extend(collect(chroma_mask, max(60, int(min_area * 0.6)), 5))
    items.extend(collect(ridge_mask, max(80, min_area), 0, require_line=True))
    items.extend(collect(edge_mask, max(150, min_area), 5))

    items = _merge(items, float(profile["merge_iou"]))
    items.sort(key=lambda d: d.confidence, reverse=True)
    items = items[: int(profile["max_differences"])]

    if items:
        timings["detectors"] = timings.get("detectors", 0.0)
    timings["postprocess"] = (time.perf_counter() - t0) * 1000.0
    timings["total"] = (time.perf_counter() - t_start) * 1000.0

    return PairAnalysis(
        angle=angle,
        handover=photo_a,
        return_photo=photo_b,
        alignment=alignment,
        status="ok",
        differences=items,
        warnings=warnings,
        residual=residual,
        overlap_mask=mask,
        warped_return=warped,
        timings=timings,
    )
