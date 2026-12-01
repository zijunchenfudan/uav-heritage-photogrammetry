#!/usr/bin/env python3
"""Run the simulated capture mission and archive the metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heritage_uav.benchmarks import draw_mission, simulate_mission  # noqa: E402
from heritage_uav.types import MissionConfig  # noqa: E402


def main() -> None:
    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    report = simulate_mission(MissionConfig())
    path = report.pop("path")
    views = report.pop("views")
    artifact = report.pop("artifact")
    cv2.imwrite(str(out / "orbit.png"), draw_mission(path, views, artifact))
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "complete={complete} captures={captures}/{n_views} overlap={overlap:.3f} "
        "coverage={azimuth_coverage:.3f} estimate_error_m={estimate_error_m} "
        "home_error_m={home_error_m:.3f} steps={steps}".format(**report)
    )


if __name__ == "__main__":
    main()
