"""YOLO-format dataset writer used to build a heritage detection set.

Labels are the normalized ``class cx cy w h`` rows expected by YOLOv5.
Images here are synthetic ellipses with known boxes, so the labels are exact
by construction. A field dataset replaces the images and keeps this layout.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from heritage_uav.taxonomy import TAXONOMY, names
from heritage_uav.types import ClassSpec


def yolo_line(class_id: int, x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> str:
    bw = max(x1 - x0, 1.0) / width
    bh = max(y1 - y0, 1.0) / height
    cx = ((x0 + x1) / 2.0) / width
    cy = ((y0 + y1) / 2.0) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def parse_yolo_line(line: str, width: int, height: int) -> tuple[int, tuple[float, float, float, float]]:
    cls_s, cx_s, cy_s, bw_s, bh_s = line.split()
    cx, cy, bw, bh = float(cx_s), float(cy_s), float(bw_s), float(bh_s)
    x0 = (cx - bw / 2.0) * width
    y0 = (cy - bh / 2.0) * height
    x1 = (cx + bw / 2.0) * width
    y1 = (cy + bh / 2.0) * height
    return int(cls_s), (x0, y0, x1, y1)


def split_indices(n: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    order = list(range(n))
    random.Random(seed).shuffle(order)
    n_val = int(round(n * val_ratio))
    if n > 1:
        n_val = min(max(n_val, 1), n - 1)
    else:
        n_val = 0
    return order[n_val:], order[:n_val]


def _bgr(spec: ClassSpec) -> tuple[int, int, int]:
    pixel = np.uint8([[[spec.hue, 180, 230]]])
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_instance(image: np.ndarray, spec: ClassSpec, rng: np.random.Generator) -> tuple[float, float, float, float] | None:
    height, width = image.shape[:2]
    bw = int(rng.integers(48, 120))
    bh = int(rng.integers(48, 140))
    if bw >= width - 4 or bh >= height - 4:
        return None
    x0 = int(rng.integers(2, width - bw - 2))
    y0 = int(rng.integers(2, height - bh - 2))
    center = (x0 + bw // 2, y0 + bh // 2)
    cv2.ellipse(image, center, (bw // 2, bh // 2), 0, 0, 360, _bgr(spec), thickness=-1, lineType=cv2.LINE_8)
    return float(x0), float(y0), float(x0 + bw), float(y0 + bh)


def write_synthetic_dataset(root: Path, n: int = 40, val_ratio: float = 0.2, seed: int = 7, image_size: tuple[int, int] = (640, 480)) -> Path:
    root = Path(root)
    width, height = image_size[0], image_size[1]
    rng = np.random.default_rng(seed)
    train_ids, val_ids = split_indices(n, val_ratio, seed)
    split_of = {i: "train" for i in train_ids}
    split_of.update({i: "val" for i in val_ids})
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index in range(n):
        image = np.zeros((height, width, 3), np.uint8)
        image[:] = (96, 102, 108)
        noise = rng.normal(0.0, 6.0, image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        lines = []
        for _ in range(int(rng.integers(1, 4))):
            spec = TAXONOMY[int(rng.integers(0, len(TAXONOMY)))]
            box = _draw_instance(image, spec, rng)
            if box is None:
                continue
            lines.append(yolo_line(spec.class_id, *box, width, height))
        split = split_of[index]
        stem = f"heritage_{index:04d}"
        cv2.imwrite(str(root / "images" / split / f"{stem}.png"), image)
        (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    yaml_path = root / "heritage.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {root.resolve()}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(TAXONOMY)}",
                "names:",
                *[f"  {i}: {name}" for i, name in enumerate(names())],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def yolov5_train_command(data_yaml: Path, weights: str = "yolov5s.pt", epochs: int = 50, imgsz: int = 640, batch: int = 8) -> list[str]:
    """Argument vector for the official Ultralytics YOLOv5 ``train.py``.

    This repository does not vendor YOLOv5 and does not download weights.
    Clone https://github.com/ultralytics/yolov5 and run the returned command
    from that checkout, pointing ``--data`` at the yaml written above.
    """

    return [
        "python",
        "train.py",
        "--img",
        str(imgsz),
        "--batch",
        str(batch),
        "--epochs",
        str(epochs),
        "--data",
        str(data_yaml),
        "--weights",
        weights,
        "--name",
        "heritage",
    ]
