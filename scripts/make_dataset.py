#!/usr/bin/env python
"""Build a synthetic calibration set with exact damage masks.

The generator paints plausible damage on clean product photos, then captures
the "return" photo with a different viewpoint, illumination, blur, noise and
JPEG quality. Ground truth masks stay in the handover coordinate frame.

Usage:
    python scripts/make_dataset.py
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASET = ROOT / "data" / "media" / "dataset"
BASE_DIR = DATASET / "base"
CASES_DIR = DATASET / "cases"
DEMO_DIR = DATASET / "demo_acts"

BASES = [
    {"file": "camera_front.jpg", "type": "camera", "angle": "front", "unit": "camera"},
    {"file": "camera_back.jpg", "type": "camera", "angle": "back", "unit": "camera"},
    {"file": "laptop_lid.jpg", "type": "laptop", "angle": "lid", "unit": "laptop"},
    {"file": "laptop_deck.jpg", "type": "laptop", "angle": "deck", "unit": "laptop"},
    {"file": "drone_top.jpg", "type": "drone", "angle": "top", "unit": "drone"},
    {"file": "drone_folded.jpg", "type": "drone", "angle": "folded", "unit": "drone"},
    {"file": "monitor_front.jpg", "type": "monitor", "angle": "front", "unit": "monitor"},
    {"file": "monitor_back.jpg", "type": "monitor", "angle": "back", "unit": "monitor"},
]
CATEGORIES = [
    "scratch", "scratch", "chip", "chip",
    "dent", "missing_part", "contamination", "other",
]
DEMO_DAMAGE = {"camera": "scratch", "laptop": "chip", "drone": "dent", "monitor": "contamination"}


# --------------------------------------------------------------------------
# damage painters (all work in RGB uint8 and return a clean binary mask)
# --------------------------------------------------------------------------
def _center(rng: np.random.Generator, w: int, h: int) -> tuple[float, float]:
    return rng.uniform(0.22, 0.78) * w, rng.uniform(0.24, 0.76) * h


def _sample_region(img: np.ndarray, cx: float, cy: float, r: int) -> np.ndarray:
    h, w = img.shape[:2]
    x1, x2 = max(0, int(cx - r)), min(w, int(cx + r))
    y1, y2 = max(0, int(cy - r)), min(h, int(cy + r))
    patch = img[y1:y2, x1:x2].reshape(-1, 3)
    return np.median(patch, axis=0) if patch.size else np.array([128, 128, 128])


def _bezier(p0, p1, p2, steps: int = 24):
    t = np.linspace(0.0, 1.0, steps)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2


def paint_scratch(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    x0, y0 = _center(rng, w, h)
    angle = rng.uniform(-0.9, 0.9)
    length = rng.uniform(0.16, 0.34) * w
    p0 = np.array([x0, y0], dtype=np.float32)
    p2 = np.array([x0 + np.cos(angle) * length, y0 + np.sin(angle) * length], dtype=np.float32)
    p1 = (p0 + p2) / 2 + rng.uniform(-18, 18, size=2).astype(np.float32)
    pts = _bezier(p0, p1, p2).astype(np.int32).reshape(-1, 1, 2)
    thickness = int(rng.integers(2, 5))
    mask = np.zeros((h, w), np.uint8)
    cv2.polylines(mask, [pts], False, 255, thickness, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    alpha = (mask.astype(np.float32) / 255.0) * rng.uniform(0.7, 0.95)
    delta = float(rng.choice([-1, 1]) * rng.uniform(35, 80))
    color = np.clip(img.astype(np.float32) + delta, 0, 255)
    out = img.astype(np.float32) * (1 - alpha[..., None]) + color * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), (mask > 50).astype(np.uint8) * 255


def paint_chip(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    cx, cy = _center(rng, w, h)
    radius = rng.uniform(9, 20)
    angles = np.sort(rng.uniform(0, 2 * math.pi, 9))
    radii = radius * rng.uniform(0.55, 1.2, 9)
    pts = np.stack(
        [cx + np.cos(angles) * radii, cy + np.sin(angles) * radii], axis=1
    ).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    base = _sample_region(img, cx, cy, int(radius * 2.5))
    light = np.array([1.1, 1.1, 1.1])
    color = np.clip(base * light + rng.uniform(45, 90), 0, 255)
    alpha = (mask.astype(np.float32) / 255.0) * 0.92
    out = img.astype(np.float32) * (1 - alpha[..., None]) + color * alpha[..., None]
    # thin dark rim
    rim = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ra = (rim.astype(np.float32) / 255.0) * 0.55
    out = out * (1 - ra[..., None]) + (base * 0.45) * ra[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), mask


def paint_dent(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    cx, cy = _center(rng, w, h)
    rx, ry = rng.uniform(38, 90), rng.uniform(32, 78)
    amp = rng.uniform(0.24, 0.44)
    angle = rng.uniform(-0.6, 0.6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    ca, sa = math.cos(angle), math.sin(angle)
    xr = (dx * ca + dy * sa) / rx
    yr = (-dx * sa + dy * ca) / ry
    g = np.exp(-2.0 * (xr * xr + yr * yr))
    shade = 1.0 - amp * g
    out = img.astype(np.float32) * shade[..., None]
    mask = (g > 0.22).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), mask


def paint_missing_part(img: np.ndarray, rng: np.random.Generator):
    """Erase a textured detail: the part is gone, local edges disappear."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 120)
    best = None
    for _ in range(40):
        cx, cy = _center(rng, w, h)
        radius = rng.uniform(18, 40)
        x1, x2 = int(max(0, cx - radius)), int(min(w, cx + radius))
        y1, y2 = int(max(0, cy - radius)), int(min(h, cy + radius))
        density = float(edges[y1:y2, x1:x2].mean()) / 255.0
        if best is None or density > best[0]:
            best = (density, cx, cy, radius)
    _, cx, cy, radius = best
    mask = np.zeros((h, w), np.uint8)
    pts = np.array(
        [
            [cx - radius, cy - radius * 0.8],
            [cx, cy - radius],
            [cx + radius, cy - radius * 0.7],
            [cx + radius * 0.9, cy + radius * 0.8],
            [cx, cy + radius],
            [cx - radius * 0.8, cy + radius * 0.6],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    smooth = cv2.GaussianBlur(img, (0, 0), 16)
    tone = np.array([-8, -6, -4], dtype=np.float32)
    patch = np.clip(smooth.astype(np.float32) + tone, 0, 255)
    alpha = (mask.astype(np.float32) / 255.0) * 0.97
    out = img.astype(np.float32) * (1 - alpha[..., None]) + patch * alpha[..., None]
    shadow = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    sa = (shadow.astype(np.float32) / 255.0) * 0.30
    out = out * (1 - sa[..., None]) + patch * 0.55 * sa[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), mask


def paint_contamination(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    cx, cy = _center(rng, w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    field = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(2, 4))):
        ox, oy = cx + rng.uniform(-25, 25), cy + rng.uniform(-25, 25)
        sx, sy = rng.uniform(18, 48), rng.uniform(14, 40)
        field += np.exp(-2.0 * (((xx - ox) / sx) ** 2 + ((yy - oy) / sy) ** 2))
    field = np.clip(field, 0, 1.4) / 1.4
    alpha = field * rng.uniform(0.45, 0.70)
    stain = np.array([35, 65, 175], dtype=np.float32)
    out = img.astype(np.float32) * (1 - alpha[..., None]) + stain * alpha[..., None]
    mask = (field > 0.18).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), mask


def paint_other(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    cx, cy = _center(rng, w, h)
    r = rng.uniform(12, 28)
    mask = np.zeros((h, w), np.uint8)
    pts = np.array(
        [
            [cx - r, cy - r * 0.5],
            [cx, cy - r],
            [cx + r * 0.9, cy],
            [cx + r * 0.2, cy + r],
            [cx - r * 0.8, cy + r * 0.5],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    base = _sample_region(img, cx, cy, int(r * 2))
    color = np.clip(base * 0.35, 0, 255)
    alpha = (mask.astype(np.float32) / 255.0) * 0.75
    out = img.astype(np.float32) * (1 - alpha[..., None]) + color * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), mask


PAINTERS = {
    "scratch": paint_scratch,
    "chip": paint_chip,
    "dent": paint_dent,
    "missing_part": paint_missing_part,
    "contamination": paint_contamination,
    "other": paint_other,
}


def _jpeg(image_rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def capture(
    img: np.ndarray, rng: np.random.Generator, distort: bool = True
) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if distort:
        jx, jy = rng.uniform(0.008, 0.025) * w, rng.uniform(0.008, 0.025) * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(
            [
                [jx, jy * rng.uniform(0.3, 1.0)],
                [w - jx * rng.uniform(0.4, 1.2), jy * rng.uniform(0.2, 0.8)],
                [w - jx * rng.uniform(0.2, 1.0), h - jy * rng.uniform(0.4, 1.2)],
                [jx * rng.uniform(0.4, 1.2), h - jy * rng.uniform(0.2, 1.0)],
            ]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(
            out, matrix, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    out = out.astype(np.float32)
    gain = rng.uniform(0.90, 1.09)
    bias = rng.uniform(-9, 12)
    tint = rng.normal(0, 3.5, size=3).astype(np.float32)
    out = out * gain + bias + tint
    sigma = rng.uniform(0.0, 1.0)
    if sigma > 0.15:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    out = out + rng.normal(0, rng.uniform(0.8, 3.0), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return _jpeg(out, int(rng.integers(82, 93)))


def _prepare(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    target = 1280
    if max(h, w) == target:
        return img
    scale = target / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def build_cases(rng: np.random.Generator, per_base: int) -> list[dict]:
    if CASES_DIR.exists():
        shutil.rmtree(CASES_DIR)
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    index = 0
    for base in BASES:
        path = BASE_DIR / base["file"]
        if not path.is_file():
            print(f"skip missing base: {path}")
            continue
        image = _prepare(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        plan = list(CATEGORIES)
        while len(plan) < per_base:
            plan.append(str(rng.choice(CATEGORIES)))
        plan = plan[: max(per_base, len(plan))]
        clean_count = max(2, per_base // 4)
        plan = plan[: max(1, per_base - clean_count)] + [None] * clean_count

        for category in plan:
            index += 1
            case_id = f"case_{index:04d}"
            case_dir = CASES_DIR / case_id
            case_dir.mkdir(parents=True, exist_ok=True)

            handover = capture(image, rng, distort=False)
            if category is None:
                damaged = image
                mask = np.zeros(image.shape[:2], np.uint8)
            else:
                damaged, mask = PAINTERS[category](image, rng)
            returned = capture(damaged, rng, distort=True)

            ys, xs = np.nonzero(mask > 0)
            if ys.size:
                bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                area_fraction = float(ys.size) / float(mask.size)
            else:
                bbox = [0, 0, 0, 0]
                area_fraction = 0.0

            cv2.imwrite(
                str(case_dir / "handover.jpg"),
                cv2.cvtColor(handover, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            cv2.imwrite(
                str(case_dir / "return.jpg"),
                cv2.cvtColor(returned, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )
            cv2.imwrite(str(case_dir / "mask.png"), mask)

            meta = {
                "case_id": case_id,
                "base": base["file"],
                "unit": base["unit"],
                "equipment_type": base["type"],
                "angle": base["angle"],
                "category": category,
                "clean": category is None,
                "bbox": bbox,
                "area_fraction": round(area_fraction, 5),
                "paths": {
                    "handover": f"dataset/cases/{case_id}/handover.jpg",
                    "return": f"dataset/cases/{case_id}/return.jpg",
                    "mask": f"dataset/cases/{case_id}/mask.png",
                },
            }
            (case_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            manifest.append(meta)
    return manifest


def build_demo_acts(rng: np.random.Generator) -> list[dict]:
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    (DEMO_DIR / "img").mkdir(parents=True, exist_ok=True)
    acts: list[dict] = []
    by_unit: dict[str, list[dict]] = {}
    for base in BASES:
        by_unit.setdefault(base["unit"], []).append(base)

    for unit, bases in by_unit.items():
        images = {}
        for base in bases:
            path = BASE_DIR / base["file"]
            if not path.is_file():
                continue
            images[base["angle"]] = _prepare(
                cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            )
        if len(images) < 2:
            continue

        angles = list(images)
        damage_angle = angles[0]
        category = DEMO_DAMAGE.get(unit, "scratch")
        damaged, _ = PAINTERS[category](images[damage_angle], rng)

        act_id = f"act-demo-{unit}"
        handover_photos, return_photos = [], []
        for angle in angles:
            clean = capture(images[angle], rng, distort=False)
            hurt = damaged if angle == damage_angle else images[angle]
            ret = capture(hurt, rng, distort=True)
            h_name = f"{unit}_{angle}_handover.jpg"
            r_name = f"{unit}_{angle}_return.jpg"
            cv2.imwrite(
                str(DEMO_DIR / "img" / h_name),
                cv2.cvtColor(clean, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            cv2.imwrite(
                str(DEMO_DIR / "img" / r_name),
                cv2.cvtColor(ret, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )
            handover_photos.append(
                {"angle": angle, "url": f"demo://dataset/demo_acts/img/{h_name}"}
            )
            return_photos.append(
                {"angle": angle, "url": f"demo://dataset/demo_acts/img/{r_name}"}
            )

        payload = {
            "label": f"{unit} · {category}",
            "expected": {"verdict": "review_needed", "categories": [category]},
            "request": {
                "act_id": act_id,
                "unit_id": f"unit-demo-{unit}",
                "equipment_type": unit,
                "handover_photos": handover_photos,
                "return_photos": return_photos,
            },
        }
        (DEMO_DIR / f"{act_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        acts.append(payload)
    return acts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-base", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not BASE_DIR.is_dir():
        raise SystemExit(f"base images not found: {BASE_DIR}")

    rng = np.random.default_rng(args.seed)
    cases = build_cases(rng, args.per_base)
    acts = build_demo_acts(rng)
    DATASET.mkdir(parents=True, exist_ok=True)
    (DATASET / "manifest.json").write_text(
        json.dumps(
            {
                "generated_with": "scripts/make_dataset.py",
                "seed": args.seed,
                "cases": cases,
                "demo_acts": [a["request"]["act_id"] for a in acts],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    damaged = sum(1 for c in cases if not c["clean"])
    print(f"cases: {len(cases)} (damaged {damaged}, clean {len(cases) - damaged})")
    print(f"demo acts: {len(acts)}")
    print(f"dataset: {DATASET}")


if __name__ == "__main__":
    main()
