"""View registration: SIFT + RANSAC homography with ECC fallback."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .types import AlignmentReport

MAX_WORK_SIDE = 1440
_RATIO = 0.75
_MIN_INLIERS = 14


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _match_features(gray_a: np.ndarray, gray_b: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.006, edgeThreshold=15)
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return None

    try:
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        knn = flann.knnMatch(db, da, k=2)
    except cv2.error:
        knn = cv2.BFMatcher().knnMatch(db, da, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < _RATIO * n.distance:
            good.append(m)
    if len(good) < 8:
        return None

    src = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(
        src, dst, cv2.RANSAC, 3.5, maxIters=6000, confidence=0.9995
    )
    if H is None or inlier_mask is None:
        return None
    inliers = int(inlier_mask.sum())
    if inliers < 4:
        return None
    projected = cv2.perspectiveTransform(src, H)
    errors = np.linalg.norm(projected - dst, axis=2).ravel()
    reproj = float(np.median(errors))
    return H, inliers, len(good), reproj


def _ecc_fallback(gray_a: np.ndarray, gray_b: np.ndarray):
    if gray_b.shape != gray_a.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]))
    a = cv2.GaussianBlur(gray_a, (5, 5), 0).astype(np.float32) / 255.0
    b = cv2.GaussianBlur(gray_b, (5, 5), 0).astype(np.float32) / 255.0
    warp = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 250, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(
            a, b, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5
        )
    except cv2.error:
        return None, 0.0
    return warp, float(cc)


def _degenerate(H: np.ndarray, shape: tuple[int, int]) -> bool:
    det = float(np.linalg.det(H[:2, :2]))
    if not np.isfinite(H).all() or abs(det) < 1e-4:
        return True
    h, w = shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    area = cv2.contourArea(warped.astype(np.float32))
    return area < 0.15 * w * h or area > 6.0 * w * h


def register(ref_rgb: np.ndarray, mov_rgb: np.ndarray):
    """Map ``mov`` into the frame of ``ref``. Returns H, report, warped, mask."""
    t0 = time.perf_counter()
    h, w = ref_rgb.shape[:2]
    gray_a, gray_b = _gray(ref_rgb), _gray(mov_rgb)

    matched = _match_features(gray_a, gray_b)
    method = "sift_homography"
    inliers = matches = 0
    reproj = 0.0
    H = None

    if matched is not None:
        H, inliers, matches, reproj = matched
        if _degenerate(H, (h, w)) or inliers < _MIN_INLIERS:
            H = None

    note = ""
    if H is None:
        H, cc = _ecc_fallback(gray_a, gray_b)
        method = "ecc_homography"
        if H is not None and cc >= 0.30 and not _degenerate(H, (h, w)):
            inliers = max(1, int(cc * 100))
            matches = max(matches, inliers)
            reproj = float("nan")
            note = f"ecc correlation {cc:.2f}"
        else:
            H = None
            note = "views could not be matched"

    if H is None:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return None, AlignmentReport(
            ok=False,
            method=method,
            inliers=inliers,
            matches=matches,
            reprojection_error=0.0,
            overlap=0.0,
            quality=0.0,
            note=note or "no stable feature match",
        ), None, None

    warped = cv2.warpPerspective(
        mov_rgb, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    ones = np.ones(mov_rgb.shape[:2], dtype=np.uint8)
    mask = cv2.warpPerspective(ones, H, (w, h), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((17, 17), np.uint8), iterations=1)
    border = 6
    if h > 2 * border and w > 2 * border:
        mask[:border, :] = 0
        mask[-border:, :] = 0
        mask[:, :border] = 0
        mask[:, -border:] = 0
    overlap = float(mask.mean())

    inlier_ratio = inliers / max(matches, 1)
    quality = (
        0.40 * min(1.0, inliers / 80.0)
        + 0.35 * min(1.0, inlier_ratio / 0.55)
        + 0.25 * min(1.0, overlap / 0.75)
    )
    if method == "ecc_homography":
        quality = 0.65 * min(1.0, inliers / 100.0) + 0.35 * min(1.0, overlap / 0.75)

    ok = inliers >= _MIN_INLIERS and overlap >= 0.25
    if np.isfinite(reproj) and reproj > 6.0:
        ok = False
        note = (note + f"; high reprojection error {reproj:.1f}px").strip("; ")

    report = AlignmentReport(
        ok=ok,
        method=method,
        inliers=inliers,
        matches=matches,
        reprojection_error=0.0 if not np.isfinite(reproj) else round(reproj, 2),
        overlap=round(overlap, 3),
        quality=round(max(0.0, min(1.0, quality)), 3),
        note=note,
    )
    return H, report, warped, mask
