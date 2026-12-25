"""
Unit tests for Vehicle Tracking (Module C)
"""
import pytest
from core.tracker import VehicleTracker, calculate_iou, TrackedVehicle

def test_iou_calculation():
    box1 = [100, 100, 200, 200]
    box2 = [100, 100, 200, 200]
    assert calculate_iou(box1, box2) == 1.0

    box3 = [300, 300, 400, 400]
    assert calculate_iou(box1, box3) == 0.0

def test_tracker_assignment_and_direction():
    tracker = VehicleTracker(min_hits=1)

    # Frame 1: Car appears at y=180
    dets_f1 = [{"box": [180, 180, 220, 220], "category": "Car", "confidence": 0.85}]
    tracks_f1 = tracker.update(dets_f1)
    assert len(tracks_f1) == 1
    t1_id = tracks_f1[0].track_id

    # Frame 2: Car moves downwards smoothly by 6px to y=186
    dets_f2 = [{"box": [180, 186, 220, 226], "category": "Car", "confidence": 0.86}]
    tracks_f2 = tracker.update(dets_f2)
    assert len(tracks_f2) == 1
    assert tracks_f2[0].track_id == t1_id

    # Frame 3: Car moves downwards to y=192
    dets_f3 = [{"box": [180, 192, 220, 232], "category": "Car", "confidence": 0.88}]
    tracks_f3 = tracker.update(dets_f3)

    # Frame 4: Car moves downwards to y=198
    dets_f4 = [{"box": [180, 198, 220, 238], "category": "Car", "confidence": 0.89}]
    tracks_f4 = tracker.update(dets_f4)

    # Direction should be identified as INCOMING (moving downward towards camera)
    assert tracks_f4[0].direction == "INCOMING"
