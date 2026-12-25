"""
Unit tests for Database Operations & MySQL Migration (Module G)
"""
import pytest
import os
from database.db_manager import DatabaseManager
from database.models import VehicleDetectionRecord

def test_database_crud_and_metrics(tmp_path):
    db_file = os.path.join(tmp_path, "test_traffic.db")
    db = DatabaseManager(db_path=db_file)

    record1 = VehicleDetectionRecord(
        vehicle_id=1,
        category="Car",
        plate_number="KA 01 AB 1234",
        plate_confidence=0.92,
        timestamp="2026-11-07 10:15:00",
        speed_kmh=48.5,
        direction="INCOMING",
        vehicle_image_path="",
        plate_image_path="",
        video_source="Cam_01",
        is_violation=False,
        speed_limit=50.0
    )

    record2 = VehicleDetectionRecord(
        vehicle_id=2,
        category="Truck",
        plate_number="MH 12 CD 5678",
        plate_confidence=0.88,
        timestamp="2026-11-07 10:20:00",
        speed_kmh=58.0,
        direction="OUTGOING",
        vehicle_image_path="",
        plate_image_path="",
        video_source="Cam_01",
        is_violation=True,
        speed_limit=50.0
    )

    db.record_detection(record1)
    db.record_detection(record2)

    metrics = db.get_summary_metrics()
    assert metrics["total_vehicles"] == 2
    assert metrics["category_counts"]["Car"] == 1
    assert metrics["category_counts"]["Truck"] == 1
    assert metrics["violations"] == 1
    assert metrics["max_speed"] == 58.0

    # Test MySQL script export
    sql_path = os.path.join(tmp_path, "export.sql")
    db.export_to_mysql_script(sql_path)
    assert os.path.exists(sql_path)
    with open(sql_path, "r") as f:
        content = f.read()
    assert "CREATE TABLE IF NOT EXISTS vehicle_detections" in content
    assert "INSERT INTO vehicle_detections" in content

