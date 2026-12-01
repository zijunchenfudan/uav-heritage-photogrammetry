"""Tello-shaped vehicle interface and a kinematic mock.

Real ``djitellopy.Tello.send_rc_control`` is continuous: the last stick
command is held by the aircraft. The mock integrates one control tick per
call, and the mission loop is responsible for calling it at ``dt``.

RC signs follow the Tello SDK: ``lr > 0`` right, ``fb > 0`` forward,
``ud > 0`` up, ``yaw > 0`` clockwise.
"""

from __future__ import annotations

import math

from heritage_uav.geometry import wrap_angle
from heritage_uav.types import Fence, Pose


def _clip_unit(value: float) -> int:
    return int(max(-100, min(100, round(value))))


def body_to_rc(forward: float, left: float, vz: float, yaw_rate: float, v_max: float, yaw_max: float) -> tuple[int, int, int, int]:
    lr = _clip_unit((-left / v_max) * 100.0)
    fb = _clip_unit((forward / v_max) * 100.0)
    ud = _clip_unit((vz / v_max) * 100.0)
    yaw = _clip_unit((-yaw_rate / yaw_max) * 100.0)
    return lr, fb, ud, yaw


def limit_body_velocity(
    pose: Pose,
    forward: float,
    left: float,
    vz: float,
    fence: Fence,
    home: Pose,
    dt: float,
) -> tuple[float, float, float]:
    """Drop the component of the step that would leave the box."""

    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    pred_x = pose.x + (c * forward - s * left) * dt
    pred_y = pose.y + (s * forward + c * left) * dt
    pred_z = pose.z + vz * dt
    if math.hypot(pred_x - home.x, pred_y - home.y) > fence.max_range_m:
        forward, left = 0.0, 0.0
    if pred_z > fence.max_alt_m and vz > 0.0:
        vz = 0.0
    if pred_z < fence.min_alt_m and vz < 0.0:
        vz = 0.0
    return forward, left, vz


class MockTello:
    def __init__(self, dt: float = 0.1, v_max: float = 1.1, yaw_max: float = 1.2, battery: float = 100.0) -> None:
        self.dt = dt
        self.v_max = v_max
        self.yaw_max = yaw_max
        self.battery = battery
        self.pose = Pose()
        self.airborne = False

    def takeoff(self) -> None:
        self.airborne = True
        self.pose.z = max(self.pose.z, 1.0)

    def land(self) -> None:
        self.airborne = False
        self.pose.z = 0.0

    def send_rc_control(self, lr: int, fb: int, ud: int, yaw: int) -> None:
        if not self.airborne:
            return
        lr_c = max(-100, min(100, int(lr)))
        fb_c = max(-100, min(100, int(fb)))
        ud_c = max(-100, min(100, int(ud)))
        yaw_c = max(-100, min(100, int(yaw)))
        forward = fb_c / 100.0 * self.v_max
        left = -lr_c / 100.0 * self.v_max
        vz = ud_c / 100.0 * self.v_max
        yaw_rate = -yaw_c / 100.0 * self.yaw_max
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        self.pose.x += (c * forward - s * left) * self.dt
        self.pose.y += (s * forward + c * left) * self.dt
        self.pose.z += vz * self.dt
        self.pose.yaw = wrap_angle(self.pose.yaw + yaw_rate * self.dt)

    def get_battery(self) -> float:
        return self.battery


class TelloSDK:
    """Lazy wrapper around ``djitellopy.Tello``. Import happens in ``connect``."""

    def __init__(self) -> None:
        self._tello = None

    def connect(self) -> None:
        from djitellopy import Tello

        tello = Tello()
        tello.connect()
        tello.streamon()
        self._tello = tello

    def takeoff(self) -> None:
        self._require().takeoff()

    def land(self) -> None:
        self._require().land()

    def send_rc_control(self, lr: int, fb: int, ud: int, yaw: int) -> None:
        self._require().send_rc_control(int(lr), int(fb), int(ud), int(yaw))

    def read_frame(self):
        return self._require().get_frame_read().frame

    def get_battery(self) -> float:
        return float(self._require().get_battery())

    def _require(self):
        if self._tello is None:
            raise RuntimeError("TelloSDK.connect() has not been called")
        return self._tello
