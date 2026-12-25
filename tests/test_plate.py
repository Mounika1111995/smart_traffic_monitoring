"""
Unit tests for License Plate Recognition (Module D)
"""
import pytest
import numpy as np
import cv2
from core.plate_recognizer import PlateRecognizer

def test_plate_recognizer_flow(tmp_path):
    recognizer = PlateRecognizer(output_dir=str(tmp_path))

    # Create synthetic vehicle bumper crop with simulated plate
    synthetic_veh = np.full((120, 200, 3), (70, 70, 70), dtype=np.uint8)
    # White plate box
    cv2.rectangle(synthetic_veh, (60, 80), (140, 105), (240, 240, 240), -1)
    # Characters inside plate
    cv2.putText(synthetic_veh, "KA01", (65, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 1)

    result = recognizer.recognize_plate(synthetic_veh, vehicle_id=99)
    assert "plate_number" in result
    assert "confidence" in result
    assert "status" in result
    assert result["confidence"] >= 0.0

def test_unclear_plate_handling(tmp_path):
    recognizer = PlateRecognizer(output_dir=str(tmp_path))
    # Blurry uniform gray crop
    blurry_crop = np.full((50, 50, 3), 128, dtype=np.uint8)
    result = recognizer.recognize_plate(blurry_crop, vehicle_id=100)
    # Uniform low contrast should be handled as UNCLEAR
    assert result["status"] == "UNCLEAR" or result["plate_number"] == "UNCLEAR"

