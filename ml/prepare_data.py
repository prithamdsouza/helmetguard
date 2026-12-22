"""Dataset quality gate: annotation validation, duplicate hashing, and stratified splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class AnnotationIssue:
    file: str
    line_no: int
    reason: str


@dataclass
class DatasetAuditReport:
    total_images: int = 0
    total_labels: int = 0
    empty_label_images: int = 0
    missing_label_files: int = 0
    exact_duplicate_groups: int = 0
    class_counts: Dict[int, int] = field(default_factory=dict)
    issues: List[AnnotationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_images": self.total_images,
            "total_labels": self.total_labels,
            "empty_label_images": self.empty_label_images,
            "missing_label_files": self.missing_label_files,
            "exact_duplicate_groups": self.exact_duplicate_groups,
            "class_counts": {str(k): v for k, v in sorted(self.class_counts.items())},
            "issue_count": len(self.issues),
            "issues": [
                {"file": i.file, "line_no": i.line_no, "reason": i.reason}
                for i in self.issues[:100]
            ],
        }


def validate_yolo_label_line(
    line: str, num_classes: int | None = None
) -> Tuple[int | None, str | None]:
    """Validate a single YOLO normalized annotation line: `cls cx cy w h`."""
    parts = line.strip().split()
    if len(parts) != 5:
        return None, f"expected 5 tokens, got {len(parts)}"
    try:
        cls_id = int(parts[0])
        cx, cy, w, h = (float(p) for p in parts[1:])
    except ValueError:
        return None, "non-numeric annotation field"

    if cls_id < 0 or (num_classes is not None and cls_id >= num_classes):
        return None, f"class id {cls_id} out of valid range"
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None, f"box center ({cx:.3f}, {cy:.3f}) outside [0, 1]"
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None, f"box dimensions ({w:.3f}, {h:.3f}) invalid or degenerate"
    if (w * h) < 1e-5:
        return None, "box area below minimum sanity threshold"
    return cls_id, None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_dataset(
    images_dir: Path,
    labels_dir: Path,
    num_classes: int | None = None,
) -> DatasetAuditReport:
    """Audit paired image/label folders for corrupt annotations and exact duplicates."""
    report = DatasetAuditReport()
    class_counter: Counter[int] = Counter()
    hashes: Dict[str, List[Path]] = defaultdict(list)

    image_files = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    report.total_images = len(image_files)

    for img_path in image_files:
        hashes[sha256_file(img_path)].append(img_path)
        rel = img_path.relative_to(images_dir)
        label_path = (labels_dir / rel).with_suffix(".txt")
        if not label_path.exists():
            report.missing_label_files += 1
            continue

        lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            report.empty_label_images += 1
            continue

        for idx, line in enumerate(lines, start=1):
            cls_id, err = validate_yolo_label_line(line, num_classes=num_classes)
            if err is not None or cls_id is None:
                report.issues.append(AnnotationIssue(str(label_path), idx, err or "invalid"))
            else:
                class_counter[cls_id] += 1
                report.total_labels += 1

    report.exact_duplicate_groups = sum(1 for group in hashes.values() if len(group) > 1)
    report.class_counts = dict(class_counter)
    return report


def stratified_split(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, int]:
    """Create reproducible deduplicated train/val/test splits stratified by rarest class."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and (train_ratio + val_ratio) < 1.0):
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    rng = random.Random(seed)
    seen_hashes: Set[str] = set()
    by_class: Dict[int, List[Path]] = defaultdict(list)
    background_imgs: List[Path] = []
    global_counts: Counter[int] = Counter()

    records: List[Tuple[Path, Set[int]]] = []
    for img_path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        digest = sha256_file(img_path)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        lbl_path = (labels_dir / img_path.relative_to(images_dir)).with_suffix(".txt")
        present: Set[int] = set()
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                cls_id, err = validate_yolo_label_line(line)
                if err is None and cls_id is not None:
                    present.add(cls_id)
                    global_counts[cls_id] += 1
        records.append((img_path, present))

    for img_path, present in records:
        if not present:
            background_imgs.append(img_path)
        else:
            rarest_cls = min(present, key=lambda c: global_counts[c])
            by_class[rarest_cls].append(img_path)

    split_buckets: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    for group in list(by_class.values()) + [background_imgs]:
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        split_buckets["train"].extend(group[:n_train])
        split_buckets["val"].extend(group[n_train : n_train + n_val])
        split_buckets["test"].extend(group[n_train + n_val :])

    for split_name, files in split_buckets.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_path in files:
            shutil.copy2(img_path, img_out / img_path.name)
            lbl_path = (labels_dir / img_path.relative_to(images_dir)).with_suffix(".txt")
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_out / f"{img_path.stem}.txt")
            else:
                (lbl_out / f"{img_path.stem}.txt").write_text("", encoding="utf-8")

    return {k: len(v) for k, v in split_buckets.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and split a YOLO helmet dataset.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--report-out", type=Path, default=Path("data/dataset_audit.json"))
    parser.add_argument("--split-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = audit_dataset(args.images_dir, args.labels_dir, num_classes=args.num_classes)
    payload = report.to_dict()

    if args.split_out is not None:
        payload["split_counts"] = stratified_split(
            args.images_dir, args.labels_dir, args.split_out, seed=args.seed
        )

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
