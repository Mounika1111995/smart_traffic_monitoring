"""
Traffic Monitoring System Configuration
"""
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CAPTURES_DIR = DATA_DIR / "captures"
RECORDS_DIR = DATA_DIR / "records"
SAMPLE_VIDEOS_DIR = DATA_DIR / "sample_videos"
EXPORTS_DIR = DATA_DIR / "exports"

for d in [DATA_DIR, CAPTURES_DIR, RECORDS_DIR, SAMPLE_VIDEOS_DIR, EXPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Database
SQLITE_DB_PATH = DATA_DIR / "traffic_monitoring.db"

# Model & Detection Defaults
DEFAULT_MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

# Target Vehicle Classes
# COCO class IDs: 2: car, 3: motorcycle, 5: bus, 7: truck, 1: bicycle
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Fine-grained classification labels for traffic
ALL_CLASSES = ["Car", "Motorcycle", "Bus", "Truck", "Auto-rickshaw", "Van", "Bicycle"]

# Speed Limit & Calibration Defaults
DEFAULT_SPEED_LIMIT_KMH = 50.0  # km/h
# Perspective calibration defaults (pixel points to real-world meters rectangle)
# Example source quad on 1280x720 video:
DEFAULT_SOURCE_POINTS = [
    [450, 350],   # Top-Left
    [830, 350],   # Top-Right
    [1150, 680],  # Bottom-Right
    [130, 680]    # Bottom-Left
]
# Corresponding real world dimensions in meters (width=12m, length=30m)
DEFAULT_REAL_WORLD_WIDTH_M = 12.0
DEFAULT_REAL_WORLD_LENGTH_M = 30.0

# Virtual Counting Line (relative coordinates 0.0 - 1.0 or absolute pixels)
# Default horizontal counting line at y=520
DEFAULT_COUNT_LINE_Y_RATIO = 0.65

