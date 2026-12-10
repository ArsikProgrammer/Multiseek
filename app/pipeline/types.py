"""Internal data structures of the comparison pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Photo:
    angle: str
    url: str
    image: np.ndarray  # RGB uint8 at working resolution
    original_width: int
    original_height: int
    quality: dict
    bytes_len: int = 0

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def scale_x(self) -> float:
        return self.original_width / max(self.width, 1)

    @property
    def scale_y(self) -> float:
        return self.original_height / max(self.height, 1)


@dataclass
class AlignmentReport:
    ok: bool
    method: str
    inliers: int
    matches: int
    reprojection_error: float
    overlap: float
    quality: float
    note: str = ""


@dataclass
class DiffItem:
    category: str
    angle: str
    bbox: tuple[int, int, int, int]  # original handover pixels
    confidence: float
    evidence: dict
    reason: str
    mask: np.ndarray | None = field(default=None, repr=False)
    bbox_work: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class PairAnalysis:
    angle: str
    handover: Photo
    return_photo: Photo
    alignment: AlignmentReport
    status: str
    differences: list[DiffItem]
    warnings: list[str]
    residual: np.ndarray | None
    overlap_mask: np.ndarray | None
    warped_return: np.ndarray | None
    timings: dict[str, float]
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def align_mask(self) -> np.ndarray | None:
        return self.overlap_mask
