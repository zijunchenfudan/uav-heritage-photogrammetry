"""Detectors that share one output type.

``ChromaticDetector`` is the closed-loop stand-in used when no YOLOv5 weights
are present. ``YoloV5Detector`` loads an official YOLOv5 checkpoint through
``torch.hub`` only when ``load()`` is called.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from heritage_uav.taxonomy import TAXONOMY, by_id
from heritage_uav.types import ClassSpec, Detection


def _hue_mask(hsv: np.ndarray, spec: ClassSpec) -> np.ndarray:
    low_h = spec.hue - spec.hue_tol
    high_h = spec.hue + spec.hue_tol
    if low_h < 0 or high_h > 179:
        a = cv2.inRange(hsv, np.array([0, 80, 80], np.uint8), np.array([high_h % 180, 255, 255], np.uint8))
        b = cv2.inRange(hsv, np.array([low_h % 180, 80, 80], np.uint8), np.array([179, 255, 255], np.uint8))
        return cv2.bitwise_or(a, b)
    return cv2.inRange(hsv, np.array([low_h, 80, 80], np.uint8), np.array([high_h, 255, 255], np.uint8))


class ChromaticDetector:
    """Per-class hue blobs. This is a simulation detector, not a field model."""

    def __init__(self, min_area: float = 180.0, taxonomy: tuple[ClassSpec, ...] = TAXONOMY) -> None:
        self.min_area = min_area
        self.taxonomy = taxonomy

    def detect(self, image: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        found: list[Detection] = []
        for spec in self.taxonomy:
            mask = _hue_mask(hsv, spec)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                found.append(
                    Detection(
                        class_id=spec.class_id,
                        name=spec.name,
                        u=x + w / 2.0,
                        v=y + h / 2.0,
                        width=float(w),
                        height=float(h),
                        score=area,
                    )
                )
        found.sort(key=lambda det: det.score, reverse=True)
        return found


class YoloV5Detector:
    """Optional adapter. Construction does not import torch or download weights."""

    def __init__(self, weights: Path, conf: float = 0.25, iou: float = 0.45) -> None:
        self.weights = Path(weights)
        self.conf = conf
        self.iou = iou
        self._model = None

    def available(self) -> bool:
        return self.weights.is_file()

    def load(self) -> None:
        if not self.available():
            raise FileNotFoundError(f"YOLOv5 weights not found: {self.weights}")
        import torch

        model = torch.hub.load("ultralytics/yolov5", "custom", path=str(self.weights), trust_repo=True, verbose=False)
        model.conf = self.conf
        model.iou = self.iou
        self._model = model

    def detect(self, image: np.ndarray) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("call load() before detect()")
        results = self._model(image[:, :, ::-1])  # YOLOv5 hub expects RGB
        rows = results.xyxy[0].detach().cpu().numpy()
        detections: list[Detection] = []
        for x0, y0, x1, y1, score, cls in rows:
            spec = by_id(int(cls))
            detections.append(
                Detection(
                    class_id=spec.class_id,
                    name=spec.name,
                    u=float((x0 + x1) / 2.0),
                    v=float((y0 + y1) / 2.0),
                    width=float(x1 - x0),
                    height=float(y1 - y0),
                    score=float(score),
                )
            )
        return detections
