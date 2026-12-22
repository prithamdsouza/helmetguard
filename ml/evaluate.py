"""Evaluation suite: PR/F1 threshold sweep, calibration ECE, and error-mode analysis."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def compute_expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[int],
    num_bins: int = 10,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins."""
    if not confidences or len(confidences) != len(correctness):
        return {"ece": 0.0, "bins": []}

    n = len(confidences)
    bins: List[Dict[str, float | int]] = []
    ece = 0.0

    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        members = [
            (c, y)
            for c, y in zip(confidences, correctness)
            if (lo <= c < hi) or (b == num_bins - 1 and c == 1.0)
        ]
        if not members:
            continue
        avg_conf = sum(c for c, _ in members) / len(members)
        acc = sum(y for _, y in members) / len(members)
        gap = abs(acc - avg_conf)
        ece += (len(members) / n) * gap
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": len(members),
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(acc, 4),
                "gap": round(gap, 4),
            }
        )

    return {"ece": round(ece, 4), "bins": bins}


def sweep_confidence_thresholds(
    predictions: Sequence[Tuple[float, int]],
    total_ground_truth: int,
    steps: int = 19,
) -> Dict[str, object]:
    """Find the optimal F1 operating point across confidence thresholds.

    `predictions`: sequence of `(confidence, is_tp)` tuples already matched by IoU.
    """
    curve: List[Dict[str, float]] = []
    best_point = {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    for i in range(1, steps + 1):
        thresh = round(i / (steps + 1), 2)
        active = [(c, y) for c, y in predictions if c >= thresh]
        tp = sum(y for _, y in active)
        fp = len(active) - tp
        fn = max(0, total_ground_truth - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        point = {
            "threshold": thresh,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        curve.append(point)
        if f1 > best_point["f1"]:
            best_point = point

    return {"best_f1_operating_point": best_point, "curve": curve}


def size_bucket(area_px: float) -> str:
    """Standard COCO object-scale bucketing for error-mode diagnostics."""
    if area_px < 32 * 32:
        return "small"
    if area_px < 96 * 96:
        return "medium"
    return "large"


def evaluate_model(weights: Path, data_yaml: Path, split: str = "val", iou: float = 0.5) -> Dict[str, object]:
    """Run Ultralytics validation and export structured metric breakdown."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split=split, iou=iou, plots=True, verbose=False)
    box = metrics.box

    per_class: List[Dict[str, object]] = []
    names = {int(k): str(v) for k, v in model.names.items()}
    ap50_per = box.ap50.tolist() if hasattr(box, "ap50") else []
    ap_per = box.ap.tolist() if hasattr(box, "ap") else []
    for idx, cls_id in enumerate(getattr(box, "ap_class_index", [])):
        cid = int(cls_id)
        per_class.append(
            {
                "class_id": cid,
                "class_name": names.get(cid, str(cid)),
                "ap50": round(float(ap50_per[idx]), 4) if idx < len(ap50_per) else None,
                "ap50_95": round(float(ap_per[idx]), 4) if idx < len(ap_per) else None,
            }
        )

    p = float(box.mp)
    r = float(box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 and not math.isnan(p + r) else 0.0

    return {
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "split": split,
        "overall": {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in getattr(metrics, "speed", {}).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained helmet detection weights.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("data/eval_report.json"))
    args = parser.parse_args()

    report = evaluate_model(args.weights, args.data, split=args.split, iou=args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
