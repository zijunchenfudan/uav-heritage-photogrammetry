from pathlib import Path

from heritage_uav.dataset import parse_yolo_line, split_indices, write_synthetic_dataset, yolo_line, yolov5_train_command
from heritage_uav.detector import ChromaticDetector, YoloV5Detector
from heritage_uav.taxonomy import TAXONOMY


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union else 0.0


def test_yolo_label_roundtrip_and_split():
    line = yolo_line(3, 10, 20, 110, 80, 640, 480)
    cls, box = parse_yolo_line(line, 640, 480)
    assert cls == 3
    assert all(abs(p - q) < 1e-3 for p, q in zip(box, (10, 20, 110, 80)))
    train, val = split_indices(10, 0.2, seed=1)
    assert len(val) == 2 and len(train) == 8
    assert set(train).isdisjoint(val)


def test_synthetic_dataset_layout(tmp_path):
    yaml_path = write_synthetic_dataset(tmp_path, n=8, val_ratio=0.25, seed=3)
    assert yaml_path.is_file()
    labels = list((tmp_path / "labels").rglob("*.txt"))
    images = list((tmp_path / "images").rglob("*.png"))
    assert len(labels) == 8 and len(images) == 8
    paired = 0
    for label_path in labels:
        image_path = label_path.parents[1].parent / "images" / label_path.parent.name / f"{label_path.stem}.png"
        assert image_path.is_file()
        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        _cls, _box = parse_yolo_line(text.splitlines()[0], 640, 480)
        assert 0 <= _cls < len(TAXONOMY)
        paired += 1
    assert paired == 8
    command = yolov5_train_command(yaml_path, epochs=20)
    assert "train.py" in command and str(yaml_path) in command
    assert YoloV5Detector(tmp_path / "missing.pt").available() is False


def test_chromatic_detector_matches_a_painted_ellipse():
    import cv2
    import numpy as np

    spec = TAXONOMY[1]
    image = np.zeros((480, 640, 3), np.uint8)
    image[:] = (96, 102, 108)
    x0, y0, bw, bh = 90, 70, 110, 130
    pixel = np.uint8([[[spec.hue, 180, 230]]])
    color = tuple(int(c) for c in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])
    cv2.ellipse(image, (x0 + bw // 2, y0 + bh // 2), (bw // 2, bh // 2), 0, 0, 360, color, thickness=-1)
    dets = ChromaticDetector().detect(image)
    assert len(dets) == 1 and dets[0].class_id == spec.class_id
    det = dets[0]
    det_box = (det.u - det.width / 2, det.v - det.height / 2, det.u + det.width / 2, det.v + det.height / 2)
    assert _iou(det_box, (x0, y0, x0 + bw, y0 + bh)) > 0.85
