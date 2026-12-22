"""Download the verified multi-class helmet vs. bare-face weights into models/."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://huggingface.co/leeyunjai/yolo11-helmet/resolve/main/helmet-11s.pt"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "helmet_face_11s.pt"


def download_weights(url: str = DEFAULT_URL, dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"Weights already present at {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading multi-class helmet/face weights to {dest}...")
    req = urllib.request.Request(url, headers={"User-Agent": "HelmetGuard/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(f"Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch verified multi-class helmet/face weights.")
    parser.add_argument("--url", type=str, default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_weights(args.url, args.output, force=args.force)


if __name__ == "__main__":
    main()
