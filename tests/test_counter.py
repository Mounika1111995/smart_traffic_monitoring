"""
Unit tests for Vehicle Counting (Module E)
"""
import pytest
from core.counter import VehicleCounter
from core.tracker import TrackedVehicle

def test_counter_line_crossing():
    # Horizontal line at y=400 from x=0 to x=1000
    counter = VehicleCounter(line_coords=((0, 400), (1000, 400)))

    # Vehicle moving from y=380 to y=420 (crosses line)
    veh = TrackedVehicle(
        track_id=1,
        category="Bus",
        box=[200, 380, 300, 420],
        confidence=0.9,
        history=[(250, 380), (250, 420)],
        direction="INCOMING"
    )

    crossed = counter.check_crossing(veh)
    assert crossed is True
    assert counter.total_count == 1
    assert counter.counts_by_category["Bus"] == 1
    assert counter.incoming_count == 1

    # Second check for same vehicle should prevent duplicate counting
    crossed_again = counter.check_crossing(veh)
    assert crossed_again is False
    assert counter.total_count == 1

