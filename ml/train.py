"""Reproducible multi-class training CLI with experiment manifest logging."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def load_recipe(path: Path) -> Dict[str, Any]:
    """Load training hyperparameters from a YAML recipe."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Training recipe must be a mapping: {path}")
    return data


def train_from_recipe(recipe_path: Path, data_yaml: Path | None = None, overrides: Dict[str, Any] | None = None) -> Path:
    """Execute reproducible training and save an experiment manifest JSON."""
    from ultralytics import YOLO

    cfg = load_recipe(recipe_path)
    if data_yaml is not None:
        cfg["data"] = str(data_yaml)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})

    base_model = cfg.pop("base_model", "yolo11n.pt")
    run_name = cfg.get("name", f"helmetguard_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    cfg["name"] = run_name

    model = YOLO(base_model)
    results = model.train(**cfg)
    save_dir = Path(results.save_dir)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "recipe": str(recipe_path),
        "base_model": base_model,
        "hyperparameters": cfg,
        "save_dir": str(save_dir),
        "best_weights": str(save_dir / "weights" / "best.pt"),
    }
    manifest_path = save_dir / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-class HelmetGuard detector.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/helmet_multi.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Path to dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    overrides = {
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "name": args.name,
    }
    manifest_path = train_from_recipe(args.config, data_yaml=args.data, overrides=overrides)
    print(f"Training complete. Experiment manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
