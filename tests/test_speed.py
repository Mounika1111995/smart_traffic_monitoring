"""
Unit tests for Speed Estimation and Homography Calibration (Module F)
"""
import pytest
from core.speed_estimator import SpeedEstimator
from core.tracker import TrackedVehicle

def test_homography_and_speed_estimation():
    # Source quad (pixel coordinates on road)
    source_points = [
        [400, 300],
        [880, 300],
        [1100, 650],
        [180, 650]
    ]
    # Real world 12m wide, 30m long
    estimator = SpeedEstimator(
        source_points=source_points,
        real_world_width_m=12.0,
        real_world_length_m=30.0,
        fps=30.0,
        speed_limit_kmh=50.0
    )

    veh = TrackedVehicle(
        track_id=1,
        category="Car",
        box=[600, 450, 680, 500],
        confidence=0.9
    )

    # Frame 1 to 10: vehicle moves down road at calibrated speed
    for f in range(10):
        # Update box y coordinate simulating movement down the road
        veh.box = [600, 400 + f * 12, 680, 450 + f * 12]
        speed = estimator.estimate_speed(veh, frame_idx=f)

    # Speed should be positive and in realistic km/h range
    assert veh.speed_kmh > 0.0
    assert 10.0 <= veh.speed_kmh <= 120.0

def test_speeding_violation_flag():
    source_points = [
        [400, 300],
        [880, 300],
        [1100, 650],
        [180, 650]
    ]
    estimator = SpeedEstimator(
        source_points=source_points,
        real_world_width_m=12.0,
        real_world_length_m=30.0,
        fps=30.0,
        speed_limit_kmh=30.0  # Low speed limit to trigger violation
    )

    veh = TrackedVehicle(
        track_id=2,
        category="Motorcycle",
        box=[600, 400, 640, 440],
        confidence=0.92
    )

    # Fast movement
    for f in range(8):
        veh.box = [600, 400 + f * 25, 640, 440 + f * 25]
        estimator.estimate_speed(veh, frame_idx=f)

    if veh.speed_kmh > 30.0:
        assert veh.violation is True

