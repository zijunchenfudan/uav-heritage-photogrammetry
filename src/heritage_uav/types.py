from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Intrinsics:
    """Pinhole camera. Pixel x grows right, pixel y grows down."""

    fx: float = 400.0
    fy: float = 400.0
    cx: float = 320.0
    cy: float = 240.0
    width: int = 640
    height: int = 480


@dataclass
class Pose:
    """World pose. x forward, y left, z up. Yaw is CCW from +x toward +y."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0


@dataclass
class Detection:
    class_id: int
    u: float
    v: float
    width: float
    height: float
    score: float = 1.0
    name: str = ""


@dataclass
class Viewpoint:
    x: float
    y: float
    z: float
    yaw: float
    azimuth: float = 0.0


@dataclass
class Artifact:
    x: float
    y: float
    z: float
    width_m: float
    height_m: float
    class_id: int


@dataclass
class Capture:
    index: int
    pose: Pose
    azimuth: float


@dataclass
class Command:
    kind: str = "rc"  # takeoff, land, rc, hover
    rc: tuple[int, int, int, int] = (0, 0, 0, 0)
    note: str = ""


@dataclass
class ClassSpec:
    class_id: int
    name: str
    width_m: float
    height_m: float
    hue: int
    hue_tol: int = 8
    # Order-of-magnitude size prior for monocular ranging, not a surveyed dimension.
    note: str = ""


@dataclass
class Fence:
    max_range_m: float = 8.0
    max_alt_m: float = 4.0
    min_alt_m: float = 0.35
    min_battery: float = 20.0


@dataclass
class MissionConfig:
    camera: Intrinsics = field(default_factory=Intrinsics)
    fence: Fence = field(default_factory=Fence)
    dt: float = 0.1
    v_max: float = 1.1
    yaw_max: float = 1.2
    kp: float = 1.6
    kyaw: float = 2.2
    arrive_m: float = 0.18
    arrive_yaw: float = 0.25
    orbit_radius_m: float = 1.45
    orbit_height_m: float = 0.75
    n_views: int = 12
    takeoff_alt: float = 1.0
    search_yaw: float = 0.5
    max_steps: int = 2200
    home: Pose = field(default_factory=Pose)
