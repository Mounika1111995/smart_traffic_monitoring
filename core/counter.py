"""
Vehicle Counting Module
Implements virtual line-crossing detection with direction discrimination,
category aggregation, and strict duplicate prevention.
"""
from typing import List, Dict, Tuple, Set
from collections import defaultdict
from core.tracker import TrackedVehicle

def ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    """Return True if points A, B, C are in counter-clockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def intersect(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float], D: Tuple[float, float]) -> bool:
    """Return True if line segment AB intersects line segment CD."""
    return (ccw(A, C, D) != ccw(B, C, D)) and (ccw(A, B, C) != ccw(A, B, D))

class VehicleCounter:
    def __init__(self, line_coords: Tuple[Tuple[int, int], Tuple[int, int]] = ((160, 420), (1120, 420))):
        """
        line_coords: ((x1, y1), (x2, y2)) representing the virtual tripwire line.
        """
        self.line_coords = line_coords
        self.counted_ids: Set[int] = set()
        self.total_count: int = 0
        self.incoming_count: int = 0
        self.outgoing_count: int = 0
        self.counts_by_category: Dict[str, int] = defaultdict(int)

    def set_line(self, pt1: Tuple[int, int], pt2: Tuple[int, int]):
        """Dynamically configure virtual counting line coordinates."""
        self.line_coords = (pt1, pt2)

    def check_crossing(self, vehicle: TrackedVehicle) -> bool:
        """
        Check if vehicle crossed the virtual line.
        Strictly prevents duplicate counting per unique vehicle.
        """
        if vehicle.counted or (vehicle.track_id in self.counted_ids):
            return False

        if len(vehicle.history) < 2:
            return False

        p_prev = vehicle.history[-2]
        p_curr = vehicle.history[-1]
        line_p1 = (float(self.line_coords[0][0]), float(self.line_coords[0][1]))
        line_p2 = (float(self.line_coords[1][0]), float(self.line_coords[1][1]))

        # Check line segment intersection
        if intersect(p_prev, p_curr, line_p1, line_p2):
            self.counted_ids.add(vehicle.track_id)
            vehicle.counted = True
            self.total_count += 1
            self.counts_by_category[vehicle.category] += 1

            # Update incoming / outgoing
            if vehicle.direction == "INCOMING":
                self.incoming_count += 1
            elif vehicle.direction == "OUTGOING":
                self.outgoing_count += 1
            else:
                if p_curr[1] > p_prev[1]:
                    self.incoming_count += 1
                    vehicle.direction = "INCOMING"
                else:
                    self.outgoing_count += 1
                    vehicle.direction = "OUTGOING"

            return True

        return False

    def update(self, vehicles: List[TrackedVehicle]) -> List[TrackedVehicle]:
        """
        Evaluate all active vehicles against counting line.
        Returns list of vehicles that crossed during this step.
        """
        crossed_vehicles = []
        for veh in vehicles:
            if self.check_crossing(veh):
                crossed_vehicles.append(veh)
        return crossed_vehicles

    def get_stats(self) -> Dict:
        """Return aggregated counting stats."""
        return {
            "total_count": self.total_count,
            "incoming_count": self.incoming_count,
            "outgoing_count": self.outgoing_count,
            "counts_by_category": dict(self.counts_by_category),
            "line_coords": self.line_coords
        }

    def reset(self):
        """Reset counting stats."""
        self.counted_ids.clear()
        self.total_count = 0
        self.incoming_count = 0
        self.outgoing_count = 0
        self.counts_by_category.clear()
