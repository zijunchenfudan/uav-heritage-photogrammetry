"""Cylindrical viewpoint rings for a compact artifact.

A fixed-overlap orbit is the scan pattern used when the object is small
relative to the site and a full next-best-view search is unnecessary.
``sequential_overlap`` is the fraction of the horizontal field of view shared
by adjacent azimuths, ``1 - (2π/n) / hfov``, which is the quantity a
photogrammetry flight usually sets above about 0.6.
"""

from __future__ import annotations

import math

from heritage_uav.geometry import horizontal_fov
from heritage_uav.types import Fence, Intrinsics, Pose, Viewpoint


def sequential_overlap(camera: Intrinsics, n_views: int) -> float:
    if n_views < 2:
        return 0.0
    step = 2.0 * math.pi / n_views
    fov = horizontal_fov(camera)
    if fov <= 1e-6:
        return 0.0
    return 1.0 - step / fov


def yaw_toward(x: float, y: float, target_x: float, target_y: float) -> float:
    return math.atan2(target_y - y, target_x - x)


def cylindrical_orbit(
    center: tuple[float, float, float],
    radius: float,
    height_offset: float,
    n_views: int,
) -> list[Viewpoint]:
    views: list[Viewpoint] = []
    for index in range(n_views):
        azimuth = 2.0 * math.pi * index / n_views
        x = center[0] + radius * math.cos(azimuth)
        y = center[1] + radius * math.sin(azimuth)
        z = center[2] + height_offset
        views.append(Viewpoint(x=x, y=y, z=z, yaw=yaw_toward(x, y, center[0], center[1]), azimuth=azimuth))
    return views


def inside_fence(view: Viewpoint, fence: Fence, home: Pose) -> bool:
    horizontal = math.hypot(view.x - home.x, view.y - home.y)
    return horizontal <= fence.max_range_m + 1e-6 and fence.min_alt_m <= view.z <= fence.max_alt_m


def coverage_fraction(views: list[Viewpoint], n_bins: int | None = None) -> float:
    """Fraction of equal azimuth bins that contain at least one viewpoint."""

    if not views:
        return 0.0
    bins = n_bins or len(views)
    occupied: set[int] = set()
    for view in views:
        azimuth = view.azimuth % (2.0 * math.pi)
        # The epsilon keeps an azimuth that lands on a bin edge from falling into the previous bin.
        occupied.add(int(math.floor(azimuth / (2.0 * math.pi) * bins + 1e-9)) % bins)
    return len(occupied) / bins
