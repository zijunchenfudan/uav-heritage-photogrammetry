from heritage_uav.benchmarks import simulate_mission
from heritage_uav.types import MissionConfig


def test_mission_covers_the_orbit_and_returns():
    report = simulate_mission(MissionConfig())
    assert report["complete"]
    assert report["captures"] == 12
    assert report["azimuth_coverage"] == 1.0
    assert report["overlap"] >= 0.60
    assert report["estimate_error_m"] is not None and report["estimate_error_m"] < 0.25
    assert report["home_error_m"] < 0.30


def test_low_battery_aborts_before_the_orbit():
    report = simulate_mission(MissionConfig(), battery=10.0)
    assert report["abort_reason"] == "battery"
    assert report["captures"] == 0
    assert report["phase"] == "done"
