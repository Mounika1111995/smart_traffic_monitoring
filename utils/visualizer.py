"""
Traffic Visualizer and Annotation Engine
Renders bounding boxes, category tags, calibrated speed indicators,
speeding violation alerts, trajectory trails, and virtual counting lines.
Matches the dark-theme aesthetic from reference UI.
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from core.tracker import TrackedVehicle

CATEGORY_COLORS = {
    "Car": (245, 130, 49),          # Bright Orange / Blue in BGR: (49, 130, 245) -> let's use BGR
    "Motorcycle": (80, 208, 255),    # Golden Yellow
    "Bus": (214, 39, 180),           # Magenta / Purple
    "Truck": (50, 205, 50),          # Lime Green
    "Auto-rickshaw": (0, 215, 255),  # Gold
    "Van": (180, 119, 31),           # Teal
    "Bicycle": (255, 191, 0)         # Deep Sky
}

class TrafficVisualizer:
    def __init__(self):
        self.default_color = (200, 200, 200)

    def draw_hud_panel(
        self,
        frame: np.ndarray,
        total_count: int,
        avg_speed: float,
        speed_limit: float,
        violations: int
    ) -> np.ndarray:
        """Render upper overlay HUD banner with real-time counters."""
        h, w = frame.shape[:2]
        hud_h = 42
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_h), (20, 24, 33), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Status text
        hud_text = f"ACTIVE COUNT: {total_count}  |  AVG SPEED: {avg_speed:.1f} km/h  |  SPEED LIMIT: {speed_limit:.0f} km/h  |  VIOLATIONS: {violations}"
        cv2.putText(frame, hud_text, (18, 27), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Live indicator dot
        cv2.circle(frame, (w - 70, 21), 6, (0, 0, 255), -1)
        cv2.putText(frame, "LIVE", (w - 55, 27), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def draw_timeline_bar(
        self,
        frame: np.ndarray,
        curr_time_str: str,
        total_time_str: str,
        rem_time_str: str,
        progress_pct: float,
        speed_text: str = "1.0x"
    ) -> np.ndarray:
        """Render bottom overlay video timeline bar with duration, playback time, remaining time, and progress."""
        h, w = frame.shape[:2]
        bar_h = 36
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Progress bar background track
        line_y = h - 7
        cv2.line(frame, (12, line_y), (w - 12, line_y), (50, 60, 75), 4, cv2.LINE_AA)
        
        # Progress bar filled track
        fill_w = int(12 + (w - 24) * max(0.0, min(1.0, progress_pct)))
        if fill_w > 12:
            cv2.line(frame, (12, line_y), (fill_w, line_y), (0, 215, 255), 4, cv2.LINE_AA)
            cv2.circle(frame, (fill_w, line_y), 5, (255, 255, 255), -1)

        # Duration & Status text
        txt = f"Playback: {curr_time_str} / {total_time_str}   |   Remaining: {rem_time_str}   |   Speed: {speed_text}   |   {progress_pct * 100:.1f}%"
        cv2.putText(frame, txt, (16, h - 16), cv2.FONT_HERSHEY_DUPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)
        return frame

    def draw_calibration_zone(self, frame: np.ndarray, source_points: np.ndarray) -> np.ndarray:
        """Render perspective calibration quadrilateral and lane indicators."""
        pts = np.int32(source_points).reshape((-1, 1, 2))
        overlay = frame.copy()
        cv2.polylines(overlay, [pts], isClosed=True, color=(0, 215, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.fillPoly(overlay, [pts], color=(0, 180, 220))
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 215, 255), thickness=1, lineType=cv2.LINE_AA)

        # Label zone
        top_left = source_points[0]
        cv2.putText(
            frame,
            "Calibrated Speed Zone (Perspective)",
            (int(top_left[0]) - 20, int(top_left[1]) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 215, 255),
            1,
            cv2.LINE_AA
        )
        return frame

    def draw_counting_line(self, frame: np.ndarray, line_coords: Tuple[Tuple[int, int], Tuple[int, int]]) -> np.ndarray:
        """Render virtual counting tripwire with crossing arrows."""
        pt1, pt2 = line_coords
        cv2.line(frame, pt1, pt2, (255, 75, 75), 3, cv2.LINE_AA)
        mid_x = (pt1[0] + pt2[0]) // 2
        mid_y = (pt1[1] + pt2[1]) // 2
        cv2.circle(frame, (mid_x, mid_y), 5, (255, 255, 255), -1)
        cv2.putText(
            frame,
            "COUNTING LINE",
            (mid_x - 65, mid_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        return frame

    def draw_vehicle(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
        show_speed: bool = True,
        show_classification: bool = True,
        show_plate: bool = True
    ) -> np.ndarray:
        """Draw bounding box, trajectory, category, speed tag, and violation alerts."""
        x1, y1, x2, y2 = [int(v) for v in vehicle.box]
        color = (0, 0, 255) if vehicle.violation else CATEGORY_COLORS.get(vehicle.category, self.default_color)

        # Draw trajectory history trail
        if len(vehicle.history) >= 2:
            pts = np.array(vehicle.history, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Bounding box
        thickness = 3 if vehicle.violation else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Construct primary label (e.g., "Car - 42 km/h" or "ID: 4 | Bus - 30 km/h")
        label_parts = []
        if show_classification:
            label_parts.append(vehicle.category)
        if show_speed and vehicle.speed_kmh > 0:
            label_parts.append(f"{vehicle.speed_kmh:.0f} km/h")
        elif show_speed:
            label_parts.append("Calibrating...")

        if vehicle.violation:
            label_parts.append("! SPEEDING !")

        label_str = " - ".join(label_parts) if label_parts else f"ID {vehicle.track_id}"

        # Draw label background box
        font_scale = 0.55
        font_thick = 1
        (label_w, label_h), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_DUPLEX, font_scale, font_thick)
        bg_y1 = max(0, y1 - label_h - 10)
        bg_y2 = y1
        cv2.rectangle(frame, (x1, bg_y1), (x1 + label_w + 14, bg_y2), color, -1)
        cv2.putText(
            frame,
            label_str,
            (x1 + 7, bg_y2 - 6),
            cv2.FONT_HERSHEY_DUPLEX,
            font_scale,
            (255, 255, 255) if vehicle.violation else (15, 15, 15),
            font_thick,
            cv2.LINE_AA
        )

        # Secondary label for plate if recognized
        if show_plate and vehicle.plate_number and vehicle.plate_number != "UNCLEAR":
            plate_str = f"[{vehicle.plate_number}]"
            (pw, ph), _ = cv2.getTextSize(plate_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (x1, y2), (x1 + pw + 8, y2 + ph + 8), (30, 30, 30), -1)
            cv2.putText(frame, plate_str, (x1 + 4, y2 + ph + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        return frame

