import math

from heritage_uav.geometry import (
    backproject_width,
    camera_to_world,
    horizontal_fov,
    localize_detection,
    project,
    world_to_camera,
)
from heritage_uav.planner import coverage_fraction, cylindrical_orbit, sequential_overlap
from heritage_uav.types import Fence, Intrinsics, Pose
from heritage_uav.vehicle import MockTello, limit_body_velocity


def test_projection_roundtrip_and_size_prior():
    camera = Intrinsics()
    pose = Pose(0.4, -0.2, 1.2, yaw=0.3)
    point = (2.5, 0.7, 1.6)
    z = world_to_camera(pose, point)[2]
    width_px = camera.fx * 0.40 / z
    u, v = project(world_to_camera(pose, point), camera)
    got = localize_detection(pose, u, v, width_px, 0.40, camera)
    assert math.dist(got, point) < 1e-6
    ray = backproject_width(u, v, width_px, 0.40, camera)
    assert camera_to_world(pose, ray)[2] > 0
    assert horizontal_fov(camera) > 1.0


def test_orbit_overlap_and_coverage():
    camera = Intrinsics()
    overlap = sequential_overlap(camera, 12)
    assert overlap >= 0.60
    views = cylindrical_orbit((2.0, 0.0, 0.8), radius=1.4, height_offset=0.7, n_views=12)
    assert coverage_fraction(views, 12) == 1.0
    # Every viewpoint looks at the object, so the optical axis meets the center.
    for view in views:
        pose = Pose(view.x, view.y, view.z, view.yaw)
        forward = world_to_camera(pose, (2.0, 0.0, 0.8))[2]
        lateral = world_to_camera(pose, (2.0, 0.0, 0.8))[0]
        assert forward > 0.5
        assert abs(lateral) < 1e-6


def test_tello_rc_signs_and_geofence():
    vehicle = MockTello(dt=0.1, v_max=1.0, yaw_max=1.0)
    vehicle.takeoff()
    vehicle.send_rc_control(0, 100, 0, 0)
    assert vehicle.pose.x > 0
    assert abs(vehicle.pose.y) < 1e-9
    vehicle.send_rc_control(100, 0, 0, 0)
    assert vehicle.pose.y < 0  # right stick, y is left-positive
    home = Pose()
    pose = Pose(x=7.95, y=0.0, z=1.0, yaw=0.0)
    forward, left, vz = limit_body_velocity(pose, 1.0, 0.0, 0.0, Fence(max_range_m=8.0), home, dt=0.1)
    assert forward == 0.0 and left == 0.0
