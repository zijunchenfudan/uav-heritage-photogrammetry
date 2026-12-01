"""Pinhole projection and the rigid mapping between camera, body, and world."""

from __future__ import annotations

import math

from heritage_uav.types import Intrinsics, Pose


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def horizontal_fov(camera: Intrinsics) -> float:
    return 2.0 * math.atan(camera.width / (2.0 * camera.fx))


def project(point_cam: tuple[float, float, float], camera: Intrinsics) -> tuple[float, float]:
    x, y, z = point_cam
    if z <= 1e-6:
        raise ValueError("camera point is behind or on the image plane")
    return camera.fx * x / z + camera.cx, camera.fy * y / z + camera.cy


def backproject_width(
    u: float,
    v: float,
    width_px: float,
    object_width_m: float,
    camera: Intrinsics,
) -> tuple[float, float, float]:
    """Metric camera-frame point from a known object width.

    Assumes the measured pixel width is the object's frontal width, so
    ``z = fx * W / w``. This is a size prior, not a stereo measurement.
    """

    if width_px <= 1.0:
        raise ValueError("pixel width is too small to invert")
    z = camera.fx * object_width_m / width_px
    x = (u - camera.cx) * z / camera.fx
    y = (v - camera.cy) * z / camera.fy
    return x, y, z


def world_to_camera(pose: Pose, point: tuple[float, float, float]) -> tuple[float, float, float]:
    dx = point[0] - pose.x
    dy = point[1] - pose.y
    dz = point[2] - pose.z
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    forward = c * dx + s * dy
    left = -s * dx + c * dy
    up = dz
    # Camera: x right, y down, z forward.
    return -left, -up, forward


def camera_to_world(pose: Pose, point_cam: tuple[float, float, float]) -> tuple[float, float, float]:
    x_c, y_c, z_c = point_cam
    forward, left, up = z_c, -x_c, -y_c
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return (
        pose.x + c * forward - s * left,
        pose.y + s * forward + c * left,
        pose.z + up,
    )


def localize_detection(pose: Pose, u: float, v: float, width_px: float, object_width_m: float, camera: Intrinsics) -> tuple[float, float, float]:
    point_cam = backproject_width(u, v, width_px, object_width_m, camera)
    return camera_to_world(pose, point_cam)
