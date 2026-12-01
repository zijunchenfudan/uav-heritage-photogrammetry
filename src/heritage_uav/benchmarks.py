"""Closed-loop capture simulation and the metrics written to disk."""

from __future__ import annotations

import math

import cv2
import numpy as np

from heritage_uav.detector import ChromaticDetector
from heritage_uav.mission import HeritageMission, Phase
from heritage_uav.planner import coverage_fraction, sequential_overlap
from heritage_uav.scene import render_artifact
from heritage_uav.taxonomy import by_id
from heritage_uav.types import Artifact, MissionConfig, Pose
from heritage_uav.vehicle import MockTello


def default_artifact() -> Artifact:
    spec = by_id(0)
    return Artifact(x=2.30, y=0.10, z=0.85, width_m=spec.width_m, height_m=spec.height_m, class_id=spec.class_id)


def apply_command(vehicle: MockTello, kind: str, rc: tuple[int, int, int, int]) -> None:
    if kind == "takeoff":
        vehicle.takeoff()
    elif kind == "land":
        vehicle.land()
    elif kind == "rc":
        vehicle.send_rc_control(*rc)
    elif kind == "hover" and vehicle.airborne:
        vehicle.send_rc_control(0, 0, 0, 0)


def simulate_mission(
    cfg: MissionConfig | None = None,
    artifact: Artifact | None = None,
    battery: float = 100.0,
) -> dict:
    cfg = cfg or MissionConfig()
    artifact = artifact or default_artifact()
    spec = by_id(artifact.class_id)
    vehicle = MockTello(dt=cfg.dt, v_max=cfg.v_max, yaw_max=cfg.yaw_max, battery=battery)
    mission = HeritageMission(cfg, object_width_m=spec.width_m, class_id=spec.class_id)
    detector = ChromaticDetector()
    path = [(vehicle.pose.x, vehicle.pose.y, vehicle.pose.z)]
    steps = 0
    for _ in range(cfg.max_steps):
        if mission.phase is Phase.DONE:
            break
        use_vision = mission.phase in (Phase.SEARCH, Phase.TAKEOFF)
        detections = detector.detect(render_artifact(vehicle.pose, artifact, cfg.camera)) if use_vision else []
        command = mission.step(vehicle.pose, detections, vehicle.battery)
        apply_command(vehicle, command.kind, command.rc)
        path.append((vehicle.pose.x, vehicle.pose.y, vehicle.pose.z))
        steps += 1
    estimate = mission.estimate
    estimate_error = None
    if estimate is not None:
        estimate_error = math.sqrt(
            (estimate[0] - artifact.x) ** 2 + (estimate[1] - artifact.y) ** 2 + (estimate[2] - artifact.z) ** 2
        )
    final = vehicle.pose
    home_error = math.hypot(final.x - cfg.home.x, final.y - cfg.home.y)
    overlap = sequential_overlap(cfg.camera, cfg.n_views)
    coverage = coverage_fraction(mission.views, cfg.n_views) if mission.views else 0.0
    complete = (
        mission.abort_reason is None
        and len(mission.captures) == cfg.n_views
        and home_error < 0.30
        and final.z == 0.0
        and mission.phase is Phase.DONE
    )
    return {
        "steps": steps,
        "phase": mission.phase.value,
        "abort_reason": mission.abort_reason,
        "n_views": cfg.n_views,
        "captures": len(mission.captures),
        "estimate_error_m": estimate_error,
        "overlap": overlap,
        "azimuth_coverage": coverage,
        "home_error_m": home_error,
        "final_z": final.z,
        "complete": complete,
        "path": path,
        "views": [(view.x, view.y, view.z) for view in mission.views],
        "artifact": (artifact.x, artifact.y, artifact.z),
    }


def draw_mission(path: list[tuple[float, float, float]], views: list[tuple[float, float, float]], artifact: tuple[float, float, float]) -> np.ndarray:
    canvas = np.full((520, 520, 3), 244, np.uint8)

    def pix(x: float, y_left: float) -> tuple[int, int]:
        px = int(round(40 + (x + 0.5) / 6.0 * 450))
        py = int(round(260 - y_left / 4.0 * 220))
        return px, py

    if len(path) >= 2:
        cv2.polylines(canvas, [np.array([pix(p[0], p[1]) for p in path], np.int32)], False, (22, 92, 168), 2)
    for view in views:
        cv2.circle(canvas, pix(view[0], view[1]), 4, (40, 140, 70), -1)
    cv2.circle(canvas, pix(0.0, 0.0), 5, (30, 30, 30), -1)
    cv2.circle(canvas, pix(artifact[0], artifact[1]), 6, (0, 140, 200), -1)
    cv2.putText(canvas, "home", (pix(0, 0)[0] + 6, pix(0, 0)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)
    label = pix(artifact[0], artifact[1])
    cv2.putText(canvas, "artifact", (label[0] + 6, label[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 170), 1)
    return canvas
