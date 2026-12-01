"""Search, orbit, capture, and return for one compact artifact."""

from __future__ import annotations

import math
from enum import Enum

from heritage_uav.geometry import localize_detection, wrap_angle
from heritage_uav.planner import cylindrical_orbit
from heritage_uav.types import Capture, Command, Detection, MissionConfig, Pose, Viewpoint
from heritage_uav.vehicle import body_to_rc, limit_body_velocity


class Phase(str, Enum):
    PREFLIGHT = "preflight"
    TAKEOFF = "takeoff"
    SEARCH = "search"
    ORBIT = "orbit"
    CAPTURE = "capture"
    RTL = "rtl"
    LAND = "land"
    DONE = "done"


class HeritageMission:
    def __init__(self, cfg: MissionConfig, object_width_m: float, class_id: int) -> None:
        self.cfg = cfg
        self.object_width_m = object_width_m
        self.class_id = class_id
        self.phase = Phase.PREFLIGHT
        self.views: list[Viewpoint] = []
        self.view_index = 0
        self.captures: list[Capture] = []
        self.estimate: tuple[float, float, float] | None = None
        self.abort_reason: str | None = None

    def step(self, pose: Pose, detections: list[Detection], battery: float) -> Command:
        self._consider_battery(battery)
        if self.phase is Phase.PREFLIGHT:
            self.phase = Phase.TAKEOFF
            return Command(kind="takeoff")
        if self.phase is Phase.TAKEOFF:
            if pose.z >= self.cfg.takeoff_alt - 0.05:
                self.phase = Phase.SEARCH
            return Command(kind="hover")
        if self.phase is Phase.SEARCH:
            return self._search(pose, detections)
        if self.phase is Phase.ORBIT:
            goal = self.views[self.view_index]
            if _arrived(pose, goal, self.cfg.arrive_m, self.cfg.arrive_yaw):
                self.phase = Phase.CAPTURE
                return Command(kind="hover")
            return self._track(pose, goal)
        if self.phase is Phase.CAPTURE:
            goal = self.views[self.view_index]
            self.captures.append(Capture(index=self.view_index, pose=Pose(pose.x, pose.y, pose.z, pose.yaw), azimuth=goal.azimuth))
            self.view_index += 1
            self.phase = Phase.RTL if self.view_index >= len(self.views) else Phase.ORBIT
            return Command(kind="hover", note="capture")
        if self.phase is Phase.RTL:
            if pose.z < 0.15:
                self.phase = Phase.DONE
                return Command(kind="land")
            goal = Viewpoint(self.cfg.home.x, self.cfg.home.y, self.cfg.takeoff_alt, yaw=0.0)
            if _arrived(pose, goal, self.cfg.arrive_m, 0.45):
                self.phase = Phase.LAND
                return Command(kind="land")
            return self._track(pose, goal)
        if self.phase is Phase.LAND:
            self.phase = Phase.DONE
            return Command(kind="land")
        return Command(kind="hover")

    def _consider_battery(self, battery: float) -> None:
        if self.abort_reason == "battery":
            return
        if battery < self.cfg.fence.min_battery and self.phase not in (Phase.RTL, Phase.LAND, Phase.DONE):
            self.phase = Phase.RTL
            self.abort_reason = "battery"

    def _search(self, pose: Pose, detections: list[Detection]) -> Command:
        chosen = next((det for det in detections if det.class_id == self.class_id and det.width > 8.0), None)
        if chosen is not None:
            estimate = localize_detection(pose, chosen.u, chosen.v, chosen.width, self.object_width_m, self.cfg.camera)
            self.estimate = estimate
            self.views = cylindrical_orbit(estimate, self.cfg.orbit_radius_m, self.cfg.orbit_height_m, self.cfg.n_views)
            self.view_index = 0
            self.phase = Phase.ORBIT
            return Command(kind="hover")
        return self._rc(pose, 0.0, 0.0, 0.0, self.cfg.search_yaw)

    def _track(self, pose: Pose, goal: Viewpoint) -> Command:
        dx = goal.x - pose.x
        dy = goal.y - pose.y
        dz = goal.z - pose.z
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        forward = c * dx + s * dy
        left = -s * dx + c * dy
        cfg = self.cfg
        forward = _clip(cfg.kp * forward, -cfg.v_max, cfg.v_max)
        left = _clip(cfg.kp * left, -cfg.v_max, cfg.v_max)
        vz = _clip(cfg.kp * dz, -cfg.v_max, cfg.v_max)
        yaw_rate = _clip(cfg.kyaw * wrap_angle(goal.yaw - pose.yaw), -cfg.yaw_max, cfg.yaw_max)
        forward, left, vz = limit_body_velocity(pose, forward, left, vz, cfg.fence, cfg.home, cfg.dt)
        return self._rc(pose, forward, left, vz, yaw_rate)

    def _rc(self, pose: Pose, forward: float, left: float, vz: float, yaw_rate: float) -> Command:
        rc = body_to_rc(forward, left, vz, yaw_rate, self.cfg.v_max, self.cfg.yaw_max)
        return Command(kind="rc", rc=rc)


def _arrived(pose: Pose, goal: Viewpoint, pos_tol: float, yaw_tol: float) -> bool:
    err = math.sqrt((goal.x - pose.x) ** 2 + (goal.y - pose.y) ** 2 + (goal.z - pose.z) ** 2)
    return err < pos_tol and abs(wrap_angle(goal.yaw - pose.yaw)) < yaw_tol


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
