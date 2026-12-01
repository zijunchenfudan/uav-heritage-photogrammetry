#!/usr/bin/env python3
"""Write a synthetic YOLOv5 dataset under ``data/synthetic``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heritage_uav.dataset import write_synthetic_dataset, yolov5_train_command  # noqa: E402


def main() -> None:
    dest = ROOT / "data" / "synthetic"
    yaml_path = write_synthetic_dataset(dest, n=48, val_ratio=0.2, seed=7)
    print(f"wrote {yaml_path}")
    print(" ".join(yolov5_train_command(yaml_path)))


if __name__ == "__main__":
    main()
