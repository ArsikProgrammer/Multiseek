"""Request / response schemas of the public v1 API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import settings

CATEGORIES = (
    "scratch",
    "chip",
    "dent",
    "missing_part",
    "contamination",
    "other",
)
Category = Literal[
    "scratch",
    "chip",
    "dent",
    "missing_part",
    "contamination",
    "other",
]
Verdict = Literal["no_differences", "review_needed"]


class PhotoRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    angle: str = Field(min_length=1, max_length=48)
    url: str = Field(min_length=8, max_length=4096)

    @field_validator("angle")
    @classmethod
    def _clean_angle(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("angle must not be empty")
        return value

    @field_validator("url")
    @classmethod
    def _clean_url(cls, value: str) -> str:
        return value.strip()


class ActCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    act_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._:-]+$")
    unit_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._:-]+$")
    equipment_type: str = Field(
        min_length=1, max_length=40, pattern=r"^[A-Za-z0-9._-]+$"
    )
    handover_photos: list[PhotoRef] = Field(min_length=1)
    return_photos: list[PhotoRef] = Field(min_length=1)

    @field_validator("equipment_type")
    @classmethod
    def _lower_type(cls, value: str) -> str:
        return value.strip().lower()

    @model_validator(mode="after")
    def _limits(self) -> "ActCheckRequest":
        limit = settings.max_photos_per_side
        if len(self.handover_photos) > limit or len(self.return_photos) > limit:
            from .errors import too_large

            raise too_large(
                f"At most {limit} photos per set are allowed",
                {
                    "handover": len(self.handover_photos),
                    "return": len(self.return_photos),
                },
            )
        angles = [p.angle.strip().lower() for p in self.handover_photos]
        if len(set(angles)) != len(angles):
            raise ValueError("handover_photos contains duplicate angles")
        angles = [p.angle.strip().lower() for p in self.return_photos]
        if len(set(angles)) != len(angles):
            raise ValueError("return_photos contains duplicate angles")
        return self


class Difference(BaseModel):
    category: Category
    angle: str
    bbox: list[int] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0.0, le=1.0)


class CheckResponse(BaseModel):
    act_id: str
    verdict: Verdict
    differences: list[Difference]


class AlignmentInfo(BaseModel):
    ok: bool
    method: str
    inliers: int
    matches: int
    reprojection_error: float
    overlap: float
    quality: float
    note: str = ""


class PhotoInfo(BaseModel):
    angle: str
    url: str
    width: int
    height: int
    sharpness: float
    brightness: float
    clipped_dark: float
    clipped_bright: float
    quality: float


class DifferenceDetail(Difference):
    evidence: dict = Field(default_factory=dict)
    reason: str = ""


class PairDiagnostics(BaseModel):
    angle: str
    status: str
    alignment: AlignmentInfo
    handover: PhotoInfo
    return_photo: PhotoInfo
    differences: list[DifferenceDetail]
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)


class CheckResponseDetailed(CheckResponse):
    processing_ms: float
    profile: str
    reasons: list[str] = Field(default_factory=list)
    pairs: list[PairDiagnostics] = Field(default_factory=list)
    request_id: str = ""
