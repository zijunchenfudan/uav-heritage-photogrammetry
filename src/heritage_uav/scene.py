"""Image formation for the heritage flight simulator."""

from __future__ import annotations

import cv2
import numpy as np

from heritage_uav.geometry import project, world_to_camera
from heritage_uav.taxonomy import by_id
from heritage_uav.types import Artifact, Intrinsics, Pose


def _bgr(hue: int) -> tuple[int, int, int]:
    pixel = np.uint8([[[hue, 180, 230]]])
    color = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(color[0]), int(color[1]), int(color[2])


def render_artifact(pose: Pose, artifact: Artifact, camera: Intrinsics) -> np.ndarray:
    """Draw the artifact as a frontal ellipse in the current camera.

    There is no self-occlusion: the ellipse is painted whenever the center
    lies in front of the camera. The flight stack is what this simulator is
    for; it is not a radiometric renderer.
    """

    image = np.zeros((camera.height, camera.width, 3), np.uint8)
    image[:] = (96, 102, 108)
    x_c, y_c, z_c = world_to_camera(pose, (artifact.x, artifact.y, artifact.z))
    if z_c <= 0.35:
        return image
    width_px = camera.fx * artifact.width_m / z_c
    height_px = camera.fy * artifact.height_m / z_c
    if width_px < 6 or height_px < 6:
        return image
    u, v = project((x_c, y_c, z_c), camera)
    if u < -width_px or u > camera.width + width_px or v < -height_px or v > camera.height + height_px:
        return image
    spec = by_id(artifact.class_id)
    cv2.ellipse(
        image,
        (int(round(u)), int(round(v))),
        (max(int(round(width_px / 2.0)), 1), max(int(round(height_px / 2.0)), 1)),
        0,
        0,
        360,
        _bgr(spec.hue),
        thickness=-1,
        lineType=cv2.LINE_8,
    )
    return image
