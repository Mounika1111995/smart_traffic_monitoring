"""
Database Models for Traffic Monitoring System
"""
from dataclasses import dataclass
from typing import Optional

@dataclass
class VehicleDetectionRecord:
    vehicle_id: int
    category: str
    plate_number: str
    plate_confidence: float
    timestamp: str
    speed_kmh: float
    direction: str  # "INCOMING" or "OUTGOING"
    vehicle_image_path: str
    plate_image_path: str
    video_source: str
    is_violation: bool
    speed_limit: float = 50.0
    id: Optional[int] = None

