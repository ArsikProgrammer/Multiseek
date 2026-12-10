"""Act-level orchestration: angle pairing, per-pair comparison, verdict."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .compare import compare_pair
from .profiles import Profile, load_profile
from .types import DiffItem, PairAnalysis, Photo

MIN_VIEW_MATCHES = 28


@dataclass
class ActAnalysis:
    act_id: str
    verdict: str
    differences: list[DiffItem]
    pairs: list[PairAnalysis]
    reasons: list[str]
    profile: Profile
    missing_angles: list[str] = field(default_factory=list)


def _view_score(a: Photo, b: Photo) -> int:
    """Cheap ORB match count used only to pair unlabeled angles."""
    try:

        def small(rgb: np.ndarray) -> np.ndarray:
            h, w = rgb.shape[:2]
            scale = 480.0 / max(h, w)
            resized = cv2.resize(
                rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            return cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

        orb = cv2.ORB_create(nfeatures=1500)
        ka, da = orb.detectAndCompute(small(a.image), None)
        kb, db = orb.detectAndCompute(small(b.image), None)
        if da is None or db is None or len(da) < 10 or len(db) < 10:
            return 0
        knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2)
        good = 0
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good += 1
        return good
    except cv2.error:
        return 0


def _pair_photos(
    handover: list[Photo], returned: list[Photo]
) -> tuple[list[tuple[Photo, Photo]], list[str], list[str]]:
    by_angle = {p.angle.strip().lower(): p for p in handover}
    pairs: list[tuple[Photo, Photo]] = []
    used_handover: set[int] = set()
    used_return: set[int] = set()

    for ret in returned:
        key = ret.angle.strip().lower()
        candidate = by_angle.get(key)
        if candidate is not None and id(candidate) not in used_handover:
            pairs.append((candidate, ret))
            used_handover.add(id(candidate))
            used_return.add(id(ret))

    leftover_h = [p for p in handover if id(p) not in used_handover]
    leftover_r = [p for p in returned if id(p) not in used_return]

    if leftover_h and leftover_r:
        scored: list[tuple[int, int, int]] = []
        for i, hp in enumerate(leftover_h):
            for j, rp in enumerate(leftover_r):
                scored.append((_view_score(hp, rp), i, j))
        scored.sort(reverse=True)
        for score, i, j in scored:
            if score < MIN_VIEW_MATCHES:
                continue
            hp, rp = leftover_h[i], leftover_r[j]
            if id(hp) in used_handover or id(rp) in used_return:
                continue
            pairs.append((hp, rp))
            used_handover.add(id(hp))
            used_return.add(id(rp))

    missing: list[str] = []
    for hp in handover:
        if id(hp) not in used_handover:
            missing.append(f"no return photo for angle '{hp.angle}'")
    for rp in returned:
        if id(rp) not in used_return:
            missing.append(f"no handover photo for angle '{rp.angle}'")
    return pairs, missing, []


def analyze_act(
    act_id: str,
    equipment_type: str,
    handover: list[Photo],
    returned: list[Photo],
) -> ActAnalysis:
    profile = load_profile(equipment_type)
    pairs_photos, missing, reasons = _pair_photos(handover, returned)
    pairs = [
        compare_pair(hp, rp, profile, hp.angle) for hp, rp in pairs_photos
    ]

    differences: list[DiffItem] = []
    for pair in pairs:
        differences.extend(pair.differences)
    differences.sort(key=lambda d: d.confidence, reverse=True)
    differences = differences[:16]

    failed = [p for p in pairs if not p.alignment.ok]
    if not pairs:
        reasons.append("no comparable photo pairs")
    if missing:
        reasons.extend(missing)
    if failed:
        reasons.append("one or more views could not be aligned")
    for pair in pairs:
        for warning in pair.warnings:
            if warning not in reasons:
                reasons.append(f"{pair.angle}: {warning}")

    threshold = float(profile["verdict_min_confidence"])
    strong = [d for d in differences if d.confidence >= threshold]
    review = bool(strong or failed or missing or not pairs)
    if not review:
        for pair in pairs:
            if pair.return_photo.quality["score"] < 0.15:
                review = True
                reasons.append(f"{pair.angle}: return photo quality is too low")
                break

    verdict = "review_needed" if review else "no_differences"
    return ActAnalysis(
        act_id=act_id,
        verdict=verdict,
        differences=differences,
        pairs=pairs,
        reasons=reasons,
        profile=profile,
        missing_angles=missing,
    )
