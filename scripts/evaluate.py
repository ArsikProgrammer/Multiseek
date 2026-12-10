#!/usr/bin/env python
"""Measure quality on the synthetic calibration set.

Metrics: detection recall per damage category, precision, false positives on
clean cases, verdict accuracy, category accuracy, confidence calibration (ECE)
and processing time.

Usage:
    python scripts/evaluate.py [--limit N] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.pipeline.engine import analyze_act  # noqa: E402
from app.pipeline.quality import analyze_quality  # noqa: E402
from app.pipeline.types import Photo  # noqa: E402

DATASET = settings.dataset_root
REPORTS = ROOT / "reports"


def _load_photo(relative: str, angle: str) -> Photo:
    path = settings.media_root / relative
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return Photo(
        angle=angle,
        url=str(path),
        image=image,
        original_width=image.shape[1],
        original_height=image.shape[0],
        quality=analyze_quality(image),
    )


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(area, 1)


def evaluate_case(meta: dict) -> dict:
    handover = _load_photo(meta["paths"]["handover"], meta["angle"])
    returned = _load_photo(meta["paths"]["return"], meta["angle"])

    started = time.perf_counter()
    analysis = analyze_act(
        meta["case_id"], meta["equipment_type"], [handover], [returned]
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    mask_path = settings.media_root / meta["paths"]["mask"]
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        mask = np.zeros((handover.height, handover.width), np.uint8)
    mask_bool = mask > 0
    dilated = (
        cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if mask_bool.any()
        else np.zeros_like(mask_bool)
    )

    predictions = analysis.differences
    best = None
    best_score = -1.0
    for pred in predictions:
        x1, y1, x2, y2 = pred.bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        inside = (
            0 <= cy < dilated.shape[0]
            and 0 <= cx < dilated.shape[1]
            and bool(dilated[cy, cx])
        )
        iou = _iou(pred.bbox, meta["bbox"]) if not meta["clean"] else 0.0
        matched = inside or iou >= 0.15
        if matched:
            score = iou + pred.confidence * 0.01
            if score > best_score:
                best_score = score
                best = pred

    tp = 1 if (best is not None and not meta["clean"]) else 0
    fp = len(predictions) - tp
    fn = 1 if (meta["clean"] is False and tp == 0) else 0
    category_ok = bool(tp and best.category == meta["category"])
    expected_verdict = "no_differences" if meta["clean"] else "review_needed"
    verdict_ok = analysis.verdict == expected_verdict

    return {
        "case_id": meta["case_id"],
        "equipment_type": meta["equipment_type"],
        "angle": meta["angle"],
        "category": meta["category"],
        "clean": meta["clean"],
        "predicted": [p.category for p in predictions],
        "confidences": [p.confidence for p in predictions],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "category_ok": category_ok,
        "verdict": analysis.verdict,
        "verdict_ok": verdict_ok,
        "alignment_quality": analysis.pairs[0].alignment.quality if analysis.pairs else 0.0,
        "elapsed_ms": round(elapsed_ms, 1),
        "best_confidence": best.confidence if best else None,
    }


def _safe_div(a: float, b: float) -> float:
    return round(a / b, 4) if b else 0.0


def aggregate(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    total = len(rows)
    clean_rows = [r for r in rows if r["clean"]]
    damaged_rows = [r for r in rows if not r["clean"]]

    per_category: dict[str, dict] = {}
    for category in ("scratch", "chip", "dent", "missing_part", "contamination", "other"):
        subset = [r for r in damaged_rows if r["category"] == category]
        if not subset:
            continue
        hits = sum(1 for r in subset if r["tp"])
        cat_ok = sum(1 for r in subset if r["category_ok"])
        per_category[category] = {
            "cases": len(subset),
            "recall": _safe_div(hits, len(subset)),
            "category_accuracy": _safe_div(cat_ok, len(subset)),
        }

    per_type: dict[str, dict] = {}
    for equipment in sorted({r["equipment_type"] for r in rows}):
        subset = [r for r in damaged_rows if r["equipment_type"] == equipment]
        clean_subset = [r for r in clean_rows if r["equipment_type"] == equipment]
        s_tp = sum(r["tp"] for r in subset)
        s_fp = sum(r["fp"] for r in subset + clean_subset)
        per_type[equipment] = {
            "damaged_cases": len(subset),
            "recall": _safe_div(s_tp, len(subset)),
            "false_positives": s_fp,
            "clean_cases": len(clean_subset),
            "clean_false_alarms": sum(1 for r in clean_subset if r["fp"] > 0),
        }

    matched_conf = []
    for r in rows:
        for confidence in r["confidences"]:
            matched_conf.append((confidence, 1.0 if r["tp"] else 0.0))

    bins = [[] for _ in range(10)]
    for confidence, correct in matched_conf:
        index = min(9, int(confidence * 10))
        bins[index].append((confidence, correct))
    ece = 0.0
    total_conf = len(matched_conf)
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = statistics.mean(c for c, _ in bucket)
        accuracy = statistics.mean(y for _, y in bucket)
        ece += len(bucket) / max(total_conf, 1) * abs(avg_conf - accuracy)

    times = [r["elapsed_ms"] for r in rows]
    p95 = float(np.percentile(times, 95)) if times else 0.0

    return {
        "cases": total,
        "damaged_cases": len(damaged_rows),
        "clean_cases": len(clean_rows),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "clean_false_alarm_rate": _safe_div(
            sum(1 for r in clean_rows if r["fp"] > 0), len(clean_rows)
        ),
        "false_positives_per_clean_case": _safe_div(
            sum(r["fp"] for r in clean_rows), len(clean_rows)
        ),
        "verdict_accuracy": _safe_div(sum(1 for r in rows if r["verdict_ok"]), total),
        "category_accuracy": _safe_div(sum(1 for r in rows if r["category_ok"] and r["tp"]), tp),
        "ece": round(ece, 4),
        "latency_ms_mean": round(statistics.mean(times), 1) if times else 0.0,
        "latency_ms_p95": round(p95, 1),
        "per_category": per_category,
        "per_type": per_type,
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_markdown(summary: dict, rows: list[dict]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "evaluation.md"
    lines = [
        "# Оценка качества Multiseek",
        "",
        f"Дата: {datetime.now(timezone.utc).astimezone().strftime('%d.%m.%Y %H:%M')}",
        "Набор: синтетический калибровочный набор с точными масками повреждений.",
        "",
        "## Итоги",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| Кейсов (повреждённых / чистых) | {summary['cases']} ({summary['damaged_cases']} / {summary['clean_cases']}) |",
        f"| Полнота (recall) | {_pct(summary['recall'])} |",
        f"| Точность (precision) | {_pct(summary['precision'])} |",
        f"| F1 | {summary['f1']:.3f} |",
        f"| Доля чистых кадров с ложной тревогой | {_pct(summary['clean_false_alarm_rate'])} |",
        f"| Ложных срабатываний на чистый кадр | {summary['false_positives_per_clean_case']:.2f} |",
        f"| Точность итоговой рекомендации | {_pct(summary['verdict_accuracy'])} |",
        f"| Точность категории (среди найденных) | {_pct(summary['category_accuracy'])} |",
        f"| Калибровка уверенности, ECE | {summary['ece']:.3f} |",
        f"| Время на акт, среднее / p95 | {summary['latency_ms_mean']:.0f} / {summary['latency_ms_p95']:.0f} мс |",
        "",
        "## По категориям",
        "",
        "| Категория | Кейсов | Полнота | Точность категории |",
        "|---|---|---|---|",
    ]
    names = {
        "scratch": "царапина",
        "chip": "скол",
        "dent": "вмятина",
        "missing_part": "отсутствует деталь",
        "contamination": "загрязнение",
        "other": "прочее",
    }
    for category, data in summary["per_category"].items():
        lines.append(
            f"| {names.get(category, category)} | {data['cases']} | "
            f"{_pct(data['recall'])} | {_pct(data['category_accuracy'])} |"
        )

    lines += [
        "",
        "## По типам оборудования",
        "",
        "| Тип | Повреждённых | Полнота | Чистых | Ложные тревоги |",
        "|---|---|---|---|---|",
    ]
    for equipment, data in summary["per_type"].items():
        lines.append(
            f"| {equipment} | {data['damaged_cases']} | {_pct(data['recall'])} | "
            f"{data['clean_cases']} | {data['clean_false_alarms']} |"
        )

    failures = [r for r in rows if not r["verdict_ok"]]
    lines += ["", "## Ошибки рекомендации", ""]
    if failures:
        lines += ["| Кейс | Категория | Ожидалось | Получено |", "|---|---|---|---|"]
        for row in failures:
            expected = "clean" if row["clean"] else "review_needed"
            lines.append(
                f"| {row['case_id']} | {row['category']} | {expected} | "
                f"{row['verdict']} |"
            )
    else:
        lines.append("Нет.")

    lines += [
        "",
        "## Ограничения",
        "",
        "Набор синтетический: повреждения нанесены программно на фотографии",
        "оборудования. Он проверяет пайплайн, но не заменяет оценку на реальных",
        "обезличенных снимках заказчика. Целевые значения следует согласовать и",
        "перепроверить на реальном наборе.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    manifest_path = DATASET / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("dataset is missing: run scripts/make_dataset.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if args.limit:
        cases = cases[: args.limit]

    rows: list[dict] = []
    started = time.perf_counter()
    for index, meta in enumerate(cases, 1):
        rows.append(evaluate_case(meta))
        if index % 10 == 0 or index == len(cases):
            print(f"  {index}/{len(cases)} cases")

    summary = aggregate(rows)
    summary["dataset"] = {
        "cases": len(manifest["cases"]),
        "seed": manifest.get("seed"),
        "synthetic": True,
    }
    summary["total_wall_s"] = round(time.perf_counter() - started, 1)

    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORTS / f"eval_{stamp}.json"
    json_path.write_text(
        json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path = write_markdown(summary, rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nmarks: {md_path}")
    print(f"json: {json_path}")


if __name__ == "__main__":
    main()
