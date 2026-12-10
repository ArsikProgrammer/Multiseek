"""Secure photo download with hard byte limits and EXIF normalization."""
from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps

from .config import settings
from .errors import ApiError, bad_request, too_large
from .models import PhotoRef
from .pipeline.quality import analyze_quality
from .pipeline.types import Photo
from .security import validate_source

IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


class _Budget:
    def __init__(self, total: int) -> None:
        self.total = total
        self.used = 0

    def add(self, size: int) -> None:
        if self.used + size > self.total:
            raise too_large("Total size of the photo set exceeds the limit")
        self.used += size


def _decode(data: bytes) -> tuple[np.ndarray, int, int]:
    try:
        with Image.open(BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = img.convert("RGB")
            width, height = rgb.size
            array = np.asarray(rgb)
    except Exception as exc:  # noqa: BLE001 - any decoder failure is a client error
        raise bad_request("Photo could not be decoded as an image") from exc
    return array, width, height


def _prepare(array: np.ndarray) -> np.ndarray:
    h, w = array.shape[:2]
    limit = settings.max_image_side
    if max(h, w) <= limit:
        return array
    scale = limit / max(h, w)
    return cv2.resize(
        array,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _demo_path(url: str) -> Path:
    relative = url[len("demo://") :].lstrip("/")
    root = settings.media_root.resolve()
    path = (root / relative).resolve()
    if root not in path.parents and path != root:
        raise bad_request("demo:// link escapes the media root")
    if not path.is_file():
        raise bad_request(f"demo photo not found: {relative}")
    return path


async def _download(url: str, budget: _Budget, client: httpx.AsyncClient) -> bytes:
    if url.startswith("demo://"):
        path = _demo_path(url)
        data = await asyncio.to_thread(path.read_bytes)
        if len(data) > settings.max_image_bytes:
            raise too_large("Photo is larger than the limit")
        budget.add(len(data))
        return data

    try:
        async with client.stream(
            "GET",
            url,
            headers={
                "Accept": "image/jpeg,image/png;q=0.9,image/webp;q=0.8",
                "User-Agent": f"{settings.app_name}/{settings.version}",
            },
        ) as response:
            if response.status_code != 200:
                raise bad_request(
                    f"Photo is not available (HTTP {response.status_code})"
                )
            content_type = (
                response.headers.get("content-type", "").split(";")[0].strip().lower()
            )
            if content_type and content_type not in IMAGE_TYPES:
                raise bad_request(f"Unsupported photo content type: {content_type}")
            declared = response.headers.get("content-length")
            if declared and int(declared) > settings.max_image_bytes:
                raise too_large("Photo is larger than the limit")

            chunks: list[bytes] = []
            size = 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > settings.max_image_bytes:
                    raise too_large("Photo is larger than the limit")
                chunks.append(chunk)
            budget.add(size)
            return b"".join(chunks)
    except httpx.TimeoutException as exc:
        raise ApiError(400, "photo_unavailable", "Photo download timed out") from exc
    except httpx.HTTPError as exc:
        raise ApiError(400, "photo_unavailable", f"Photo download failed: {exc}") from exc


async def fetch_photos(refs: list[PhotoRef]) -> list[Photo]:
    budget = _Budget(settings.max_total_bytes)
    semaphore = asyncio.Semaphore(settings.fetch_concurrency)
    timeout = httpx.Timeout(settings.fetch_timeout_s, connect=5.0)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=settings.demo_mode,
        limits=httpx.Limits(max_connections=8),
    ) as client:

        async def one(ref: PhotoRef) -> Photo:
            async with semaphore:
                await validate_source(ref.url)
                data = await _download(ref.url, budget, client)
            array, width, height = _decode(data)
            image = _prepare(array)
            quality = analyze_quality(image)
            return Photo(
                angle=ref.angle,
                url=ref.url,
                image=image,
                original_width=width,
                original_height=height,
                quality=quality,
                bytes_len=len(data),
            )

        return list(await asyncio.gather(*[one(ref) for ref in refs]))
