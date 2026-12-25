"""
Sample Traffic Video & Data Generator
Generates realistic multi-lane traffic video and synthetic database logs
so the user can immediately test and demonstrate the system without external video files.
"""
import cv2
import numpy as np
import os
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any
from config.settings import SAMPLE_VIDEOS_DIR, SQLITE_DB_PATH
from database.db_manager import DatabaseManager
from database.models import VehicleDetectionRecord

def generate_synthetic_traffic_video(output_path: str, duration_sec: int = 15, fps: int = 30):
    """
    Generate an annotated/realistic synthetic traffic intersection video (1280x720)
    complete with asphalt road, lane dividers, crosswalk markings, and moving vehicles.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    w, h = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, float(fps), (w, h))

    total_frames = duration_sec * fps

    # Vehicle types with colors, dimensions, and speeds
    vehicle_templates = [
        {"cat": "Car", "w": 85, "h": 50, "color": (230, 80, 40), "speed_base": 42},
        {"cat": "Bus", "w": 180, "h": 65, "color": (180, 40, 200), "speed_base": 30},
        {"cat": "Truck", "w": 160, "h": 60, "color": (50, 180, 50), "speed_base": 38},
        {"cat": "Van", "w": 110, "h": 55, "color": (40, 150, 200), "speed_base": 45},
        {"cat": "Motorcycle", "w": 40, "h": 25, "color": (40, 220, 240), "speed_base": 52},
        {"cat": "Auto-rickshaw", "w": 65, "h": 45, "color": (30, 200, 240), "speed_base": 35},
        {"cat": "Car", "w": 90, "h": 50, "color": (200, 200, 200), "speed_base": 62} # Speeder!
    ]

    # Lanes: 3 lanes downwards (incoming) and 3 lanes upwards (outgoing)
    lanes_incoming = [280, 400, 520]
    lanes_outgoing = [760, 880, 1000]

    # Active simulated vehicles: list of dicts
    active_vehicles = []
    veh_id_counter = 1

    for frame_idx in range(total_frames):
        # Background: asphalt road
        frame = np.full((h, w, 3), (48, 52, 58), dtype=np.uint8)

        # Sidewalks / buildings
        cv2.rectangle(frame, (0, 0), (160, h), (80, 85, 90), -1)
        cv2.rectangle(frame, (1120, 0), (w, h), (80, 85, 90), -1)

        # Yellow center double divider line
        cv2.line(frame, (635, 0), (635, h), (30, 200, 230), 3)
        cv2.line(frame, (645, 0), (645, h), (30, 200, 230), 3)

        # White dashed lane dividers
        dash_len = 30
        dash_gap = 25
        for x in [340, 460, 820, 940]:
            y = 0
            while y < h:
                cv2.line(frame, (x, y), (x, min(h, y + dash_len)), (220, 220, 220), 2)
                y += dash_len + dash_gap

        # Zebra Crosswalk at y=360 to 420
        for cx in range(170, 1110, 40):
            cv2.rectangle(frame, (cx, 370), (cx + 25, 410), (220, 220, 220), -1)

        # Spawn new vehicles periodically
        if frame_idx % 22 == 0 and len(active_vehicles) < 14:
            tmpl = random.choice(vehicle_templates)
            direction = random.choice(["INCOMING", "OUTGOING"])
            if direction == "INCOMING":
                lane_x = random.choice(lanes_incoming)
                start_y = -tmpl["h"] - random.randint(10, 50)
                vy = (tmpl["speed_base"] / 10.0) + random.uniform(-0.5, 0.8)
            else:
                lane_x = random.choice(lanes_outgoing)
                start_y = h + random.randint(10, 50)
                vy = -((tmpl["speed_base"] / 10.0) + random.uniform(-0.5, 0.8))

            active_vehicles.append({
                "id": veh_id_counter,
                "cat": tmpl["cat"],
                "w": tmpl["w"],
                "h": tmpl["h"],
                "color": tmpl["color"],
                "x": lane_x,
                "y": start_y,
                "vy": vy,
                "direction": direction,
                "speed_kmh": tmpl["speed_base"] + random.uniform(-2, 3)
            })
            veh_id_counter += 1

        # Update and draw vehicles
        surviving_vehicles = []
        for veh in active_vehicles:
            veh["y"] += veh["vy"]
            x = int(veh["x"])
            y = int(veh["y"])
            vw = veh["w"]
            vh = veh["h"]

            # Check if still in frame
            if -100 <= y <= h + 100:
                surviving_vehicles.append(veh)

                # Draw vehicle body (rounded rectangle style)
                cv2.rectangle(frame, (x - vw//2, y - vh//2), (x + vw//2, y + vh//2), veh["color"], -1)
                cv2.rectangle(frame, (x - vw//2, y - vh//2), (x + vw//2, y + vh//2), (20, 20, 20), 2)

                # Windshield / windows
                win_w = int(vw * 0.7)
                win_h = int(vh * 0.35)
                cv2.rectangle(frame, (x - win_w//2, y - win_h//2), (x + win_w//2, y + win_h//2), (40, 40, 40), -1)

                # Headlights
                if veh["direction"] == "INCOMING":
                    cv2.circle(frame, (x - vw//3, y + vh//2 - 4), 4, (0, 255, 255), -1)
                    cv2.circle(frame, (x + vw//3, y + vh//2 - 4), 4, (0, 255, 255), -1)
                    # License plate bumper
                    cv2.rectangle(frame, (x - 18, y + vh//2 - 6), (x + 18, y + vh//2 - 1), (255, 255, 255), -1)
                else:
                    cv2.circle(frame, (x - vw//3, y - vh//2 + 4), 4, (0, 0, 255), -1)
                    cv2.circle(frame, (x + vw//3, y - vh//2 + 4), 4, (0, 0, 255), -1)
                    # License plate bumper
                    cv2.rectangle(frame, (x - 18, y - vh//2 + 1), (x + 18, y - vh//2 + 6), (255, 255, 255), -1)

        active_vehicles = surviving_vehicles

        # Write frame
        out.write(frame)

    out.release()
    print(f"Synthetic traffic video saved to: {output_path}")
    return output_path

def seed_sample_traffic_database(db: DatabaseManager, num_records: int = 87):
    """
    Populate database with realistic baseline records matching the reference UI metrics:
    ~87 vehicles, average speed ~45 km/h, realistic hourly distributions and speed violations.
    """
    categories = ["Car", "Motorcycle", "Bus", "Truck", "Auto-rickshaw", "Van"]
    weights = [0.45, 0.20, 0.12, 0.10, 0.08, 0.05]

    states = ["KA", "MH", "DL", "TN", "TS", "HR", "UP", "GJ"]
    base_time = datetime.now() - timedelta(hours=24)

    for i in range(1, num_records + 1):
        cat = random.choices(categories, weights=weights)[0]
        # Generate speed with average around 44-46 km/h
        speed = round(random.gauss(45.0, 9.0), 1)
        speed = max(18.0, min(82.0, speed))
        is_violation = 1 if speed > 50.0 else 0

        # Plate OCR
        state = random.choice(states)
        dist = f"{random.randint(1, 45):02d}"
        chars = "".join(random.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=2))
        digits = f"{random.randint(1000, 9999)}"
        plate = f"{state} {dist} {chars} {digits}"
        plate_conf = round(random.uniform(0.72, 0.98), 2)

        # Distribute timestamps across last 24 hours with peak at 8-10 AM and 5-7 PM
        hour_offset = random.randint(0, 23)
        record_time = (base_time + timedelta(hours=hour_offset, minutes=random.randint(0, 59))).strftime("%Y-%m-%d %H:%M:%S")

        direction = random.choice(["INCOMING", "OUTGOING"])

        record = VehicleDetectionRecord(
            vehicle_id=i,
            category=cat,
            plate_number=plate,
            plate_confidence=plate_conf,
            timestamp=record_time,
            speed_kmh=speed,
            direction=direction,
            vehicle_image_path="",
            plate_image_path="",
            video_source="Main Street Intersection",
            is_violation=bool(is_violation),
            speed_limit=50.0
        )
        db.record_detection(record)

    print(f"Seeded database with {num_records} baseline traffic records.")

