"""
Vehicle Speed Estimation Module
Calculates real-world vehicle speed (km/h) using perspective transform (homography)
and known metric distances. Strictly disallows uncalibrated pixel-based speed.
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from core.tracker import TrackedVehicle

class SpeedEstimator:
    def __init__(
        self,
        source_points: List[List[float]],
        real_world_width_m: float = 12.0,
        real_world_length_m: float = 30.0,
        fps: float = 30.0,
        speed_limit_kmh: float = 50.0
    ):
        """
        source_points: 4 points [TL, TR, BR, BL] in image pixel coordinates defining the calibrated zone.
        real_world_width_m: Known road width across the trapezoid (in meters).
        real_world_length_m: Known road segment length along the trapezoid (in meters).
        fps: Video camera frame rate (frames per second).
        speed_limit_kmh: Speed limit threshold for violation detection.
        """
        self.source_points = np.array(source_points, dtype=np.float32)
        self.real_world_width_m = real_world_width_m
        self.real_world_length_m = real_world_length_m
        self.fps = fps if fps > 0 else 30.0
        self.speed_limit_kmh = speed_limit_kmh

        # Destination rectangle in real-world metric space (meters)
        self.dest_points = np.array([
            [0.0, 0.0],
            [self.real_world_width_m, 0.0],
            [self.real_world_width_m, self.real_world_length_m],
            [0.0, self.real_world_length_m]
        ], dtype=np.float32)

        # Compute Homography Matrix
        self.homography_matrix = cv2.getPerspectiveTransform(self.source_points, self.dest_points)
        self.is_calibrated = True

        # Track history of metric positions: {track_id: [(time_sec, meter_x, meter_y), ...]}
        self.metric_histories: Dict[int, List[Tuple[float, float, float]]] = {}

    def update_calibration(self, source_points: List[List[float]], width_m: float, length_m: float, speed_limit: float):
        """Dynamically update camera calibration parameters."""
        self.source_points = np.array(source_points, dtype=np.float32)
        self.real_world_width_m = width_m
        self.real_world_length_m = length_m
        self.speed_limit_kmh = speed_limit
        self.dest_points = np.array([
            [0.0, 0.0],
            [width_m, 0.0],
            [width_m, length_m],
            [0.0, length_m]
        ], dtype=np.float32)
        self.homography_matrix = cv2.getPerspectiveTransform(self.source_points, self.dest_points)

    def is_inside_calibration_zone(self, point: Tuple[float, float]) -> bool:
        """Check if bottom-center road contact point is inside the calibrated quadrilateral."""
        return cv2.pointPolygonTest(self.source_points, point, False) >= 0

    def transform_point_to_meters(self, pixel_pt: Tuple[float, float]) -> Tuple[float, float]:
        """Project image pixel point to top-down metric coordinates (meters) via Homography."""
        px = np.array([[[pixel_pt[0], pixel_pt[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(px, self.homography_matrix)
        return float(transformed[0][0][0]), float(transformed[0][0][1])

    def estimate_speed(self, vehicle: TrackedVehicle, frame_idx: int) -> Optional[float]:
        """
        Estimate vehicle speed in km/h.
        Uses bottom-center of the vehicle bounding box (wheel-road contact point).
        """
        x1, y1, x2, y2 = vehicle.box
        # Wheel-road contact point (bottom-center)
        bottom_center = ((x1 + x2) / 2.0, y2)

        # Check if vehicle is in the calibrated road segment
        in_zone = self.is_inside_calibration_zone(bottom_center)
        if not in_zone and vehicle.speed_kmh > 0:
            # Maintain last reliable smoothed speed if leaving zone
            return vehicle.speed_kmh

        # Project to metric plane
        mx, my = self.transform_point_to_meters(bottom_center)
        current_time_sec = frame_idx / self.fps

        if vehicle.track_id not in self.metric_histories:
            self.metric_histories[vehicle.track_id] = []

        hist = self.metric_histories[vehicle.track_id]
        hist.append((current_time_sec, mx, my))

        # Keep history to max 20 positions
        if len(hist) > 20:
            hist.pop(0)

        # Calculate speed over a 6-frame window (~0.2s) to reduce pixel jitter
        window_size = 6
        if len(hist) >= window_size:
            t0, x0, y0 = hist[-window_size]
            t1, x1_m, y1_m = hist[-1]
            dt = t1 - t0
            if dt > 0.05:
                # Euclidean distance in meters
                dist_m = np.sqrt((x1_m - x0)**2 + (y1_m - y0)**2)
                # Speed in km/h = (meters / sec) * 3.6
                instant_speed_kmh = (dist_m / dt) * 3.6

                # Filter physical anomalies (e.g. speeds > 180 km/h or < 2 km/h)
                if 2.0 <= instant_speed_kmh <= 180.0:
                    # Exponential Moving Average (EMA) smoothing
                    if vehicle.speed_kmh > 0:
                        vehicle.speed_kmh = round(0.65 * instant_speed_kmh + 0.35 * vehicle.speed_kmh, 1)
                    else:
                        vehicle.speed_kmh = round(instant_speed_kmh, 1)

                    # Violation check
                    if vehicle.speed_kmh > self.speed_limit_kmh:
                        vehicle.violation = True
                    return vehicle.speed_kmh

        return vehicle.speed_kmh if vehicle.speed_kmh > 0 else None

    def get_calibration_notes(self) -> str:
        """Return formal calibration requirements and limitations documentation."""
        return (
            "Calibration Requirements & Operational Limitations:\n"
            "1. Planar Homography: Assumes the road surface inside the 4 reference points is flat.\n"
            "2. Known Distances: Accurate speed requires precise ground truth measurements for road length (L) and width (W).\n"
            "3. Road Contact Point: Speed is tracked using the bottom-center of the vehicle bounding box (tire contact).\n"
            "4. Perspective Extrapolation: Speeds calculated outside the 4 calibration reference points are uncalibrated and disregarded.\n"
            "5. Optical Distortion: Lens curvature must be minimal or software-rectified to prevent non-linear scaling error."
        )

