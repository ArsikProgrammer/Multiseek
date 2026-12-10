"""FastAPI service: POST /v1/acts/check plus report, media and demo endpoints."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .artifacts import save_artifacts
from .config import ROOT, settings, ensure_dirs
from .errors import ApiError, bad_request, too_many_requests
from .fetcher import fetch_photos
from .models import (
    ActCheckRequest,
    AlignmentInfo,
    CheckResponse,
    CheckResponseDetailed,
    Difference,
    DifferenceDetail,
    PairDiagnostics,
    PhotoInfo,
)
from .pipeline.engine import ActAnalysis, analyze_act
from .report import build_report
from .security import RateLimiter, require_api_key, sign_artifact, verify_artifact
from .storage import (
    cleanup_expired,
    delete_runs,
    latest_run,
    new_run_dir,
    save_json,
)

logger = logging.getLogger("multiseek")
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

limiter = RateLimiter(settings.rate_limit_per_minute)
analysis_semaphore = asyncio.Semaphore(max(1, settings.max_concurrency))
WEB_DIR = ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    try:
        removed = cleanup_expired()
        if removed:
            logger.info("retention: removed %s expired runs", removed)
    except OSError:
        logger.warning("retention cleanup failed", exc_info=True)
    yield


app = FastAPI(
    title="Multiseek",
    version=settings.version,
    description="Automatic comparison of equipment condition photos.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-Id"] = request.state.request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    headers: dict[str, str] = {}
    if exc.status_code == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if exc.status_code == 429:
        headers["Retry-After"] = "60"
    payload = exc.payload()
    payload["error"]["request_id"] = getattr(request.state, "request_id", "")
    return JSONResponse(payload, status_code=exc.status_code, headers=headers)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [
        {"field": ".".join(str(part) for part in error.get("loc", [])), "message": error.get("msg", "")}
        for error in exc.errors()
    ]
    payload = ApiError(400, "invalid_request", "Request does not match the schema", details).payload()
    payload["error"]["request_id"] = getattr(request.state, "request_id", "")
    return JSONResponse(payload, status_code=400)


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("unhandled error: %s", exc)
    payload = ApiError(500, "internal_error", "Internal error").payload()
    payload["error"]["request_id"] = getattr(request.state, "request_id", "")
    return JSONResponse(payload, status_code=500)


def _photo_info(photo) -> PhotoInfo:
    quality = photo.quality
    return PhotoInfo(
        angle=photo.angle,
        url=photo.url,
        width=photo.original_width,
        height=photo.original_height,
        sharpness=float(quality["sharpness"]),
        brightness=float(quality["brightness"]),
        clipped_dark=float(quality["clipped_dark"]),
        clipped_bright=float(quality["clipped_bright"]),
        quality=float(quality["score"]),
    )


def _artifact_urls(run_name: str, files: dict[str, str]) -> dict[str, str]:
    result = {}
    for key, filename in files.items():
        relative = f"runs/{run_name}/{filename}"
        result[key] = f"/media/{relative}{sign_artifact(relative)}"
    return result


def _build_detailed(
    analysis: ActAnalysis,
    processing_ms: float,
    run_dir: Path,
    artifacts: list[dict[str, str]],
    request_id: str,
) -> CheckResponseDetailed:
    pairs = []
    for pair, files in zip(analysis.pairs, artifacts):
        pairs.append(
            PairDiagnostics(
                angle=pair.angle,
                status=pair.status,
                alignment=AlignmentInfo(**asdict(pair.alignment)),
                handover=_photo_info(pair.handover),
                return_photo=_photo_info(pair.return_photo),
                differences=[
                    DifferenceDetail(
                        category=item.category,
                        angle=item.angle,
                        bbox=list(item.bbox),
                        confidence=item.confidence,
                        evidence=item.evidence,
                        reason=item.reason,
                    )
                    for item in pair.differences
                ],
                warnings=pair.warnings,
                timings_ms={key: round(value, 1) for key, value in pair.timings.items()},
                artifacts=_artifact_urls(run_dir.name, files),
            )
        )

    standard = CheckResponse(
        act_id=analysis.act_id,
        verdict=analysis.verdict,
        differences=[
            Difference(
                category=item.category,
                angle=item.angle,
                bbox=list(item.bbox),
                confidence=item.confidence,
            )
            for item in analysis.differences
        ],
    )
    return CheckResponseDetailed(
        **standard.model_dump(),
        processing_ms=round(processing_ms, 1),
        profile=analysis.profile.name,
        reasons=analysis.reasons,
        pairs=pairs,
        request_id=request_id,
    )


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "version": settings.version}


@app.post("/v1/acts/check")
async def check_act(
    payload: ActCheckRequest,
    request: Request,
    explain: bool = False,
    key: str = Depends(require_api_key),
):
    if not limiter.allow(key):
        raise too_many_requests()

    started = time.perf_counter()
    request_id = getattr(request.state, "request_id", "")
    try:
        handover, returned = await asyncio.gather(
            fetch_photos(payload.handover_photos),
            fetch_photos(payload.return_photos),
        )
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("photo fetch failed")
        raise ApiError(500, "internal_error", "Photo processing failed") from exc

    try:
        async with analysis_semaphore:
            analysis = await asyncio.to_thread(
                analyze_act,
                payload.act_id,
                payload.equipment_type,
                handover,
                returned,
            )
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("comparison failed")
        raise ApiError(500, "internal_error", "Comparison failed") from exc

    processing_ms = (time.perf_counter() - started) * 1000.0
    run_dir = new_run_dir(payload.act_id)
    save_json(run_dir, "request.json", payload.model_dump())
    artifacts = await asyncio.to_thread(save_artifacts, analysis, run_dir)

    detailed = _build_detailed(analysis, processing_ms, run_dir, artifacts, request_id)
    standard = CheckResponse(
        act_id=detailed.act_id,
        verdict=detailed.verdict,
        differences=detailed.differences,
    )
    save_json(
        run_dir,
        "result.json",
        {
            "response": standard.model_dump(),
            "diagnostics": detailed.model_dump(),
        },
    )

    try:
        await asyncio.to_thread(
            build_report,
            analysis,
            run_dir,
            standard.model_dump(),
            artifacts,
            payload.unit_id,
            payload.equipment_type,
            processing_ms,
        )
    except Exception:  # noqa: BLE001 - a report must not break the API response
        logger.exception("report build failed")

    body = detailed.model_dump() if explain else standard.model_dump()
    headers = {
        "X-Processing-Time-Ms": f"{processing_ms:.0f}",
        "X-Profile": analysis.profile.name,
    }
    return JSONResponse(body, headers=headers)


@app.get("/v1/acts/{act_id}/report")
async def act_report(act_id: str, key: str = Depends(require_api_key)):
    run = latest_run(act_id)
    if run is None or not (run / "report.html").is_file():
        raise ApiError(404, "not_found", "Report not found for this act")
    return FileResponse(
        run / "report.html",
        media_type="text/html",
        headers={"Content-Disposition": f'inline; filename="multiseek-{run.name}.html"'},
    )


@app.delete("/v1/acts/{act_id}")
async def act_delete(act_id: str, key: str = Depends(require_api_key)):
    deleted = await asyncio.to_thread(delete_runs, act_id)
    return {"act_id": act_id, "deleted_runs": deleted}


@app.get("/v1/acts/{act_id}/result")
async def act_result(act_id: str, key: str = Depends(require_api_key)):
    run = latest_run(act_id)
    if run is None or not (run / "result.json").is_file():
        raise ApiError(404, "not_found", "Result not found for this act")
    return JSONResponse(json.loads((run / "result.json").read_text(encoding="utf-8")))


@app.get("/media/{path:path}")
async def media(path: str, request: Request):
    root = settings.media_root.resolve()
    full = (root / path).resolve()
    if root not in full.parents and full != root:
        raise ApiError(404, "not_found", "Not found")
    if not full.is_file():
        raise ApiError(404, "not_found", "Not found")
    if path.replace("\\", "/").startswith("runs/"):
        if not verify_artifact(path.replace("\\", "/"), request.url.query):
            raise ApiError(401, "unauthorized", "Link expired or not valid")
    return FileResponse(full)


@app.post("/v1/uploads")
async def upload_photo(
    file: UploadFile = File(...), key: str = Depends(require_api_key)
):
    """Demo helper: accept a phone photo and return a demo:// link."""
    if not settings.demo_mode:
        raise ApiError(404, "not_found", "Uploads are available in demo mode only")
    if not limiter.allow(key):
        raise too_many_requests()
    data = await file.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise too_large("Photo is larger than the limit")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((settings.max_image_side, settings.max_image_side))
            buffer = io.BytesIO()
            img.save(buffer, "JPEG", quality=90)
    except Exception as exc:  # noqa: BLE001
        raise bad_request("File could not be decoded as an image") from exc
    uploads = settings.media_root / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.jpg"
    (uploads / name).write_bytes(buffer.getvalue())
    stem = Path(file.filename or "photo").stem
    return {"url": f"demo://uploads/{name}", "angle_hint": stem[:32]}


@app.get("/demo/acts")
async def demo_acts():
    if not settings.demo_mode:
        raise ApiError(404, "not_found", "Demo is disabled")
    folder = settings.dataset_root / "demo_acts"
    if not folder.is_dir():
        raise ApiError(404, "not_found", "Demo set is not generated yet")
    items = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items.append({"id": path.stem, "label": data.get("label", path.stem), "act": data})
    if not items:
        raise ApiError(404, "not_found", "Demo set is empty")
    return {"acts": items}


@app.get("/", response_class=HTMLResponse)
async def index():
    page = WEB_DIR / "index.html"
    if not page.is_file():
        return HTMLResponse("<h1>Multiseek</h1><p>UI is not installed.</p>")
    return FileResponse(page)


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
else:  # pragma: no cover - UI is part of the repo
    logger.warning("web directory is missing: %s", WEB_DIR)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
