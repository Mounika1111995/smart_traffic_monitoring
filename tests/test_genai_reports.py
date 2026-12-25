"""
Unit tests for Generative AI Traffic Assistant and PDF Generation (Module I)
"""
import pytest
import os
from database.db_manager import DatabaseManager
from database.models import VehicleDetectionRecord
from core.genai_assistant import GenAITrafficAssistant

def test_genai_grounded_summary_and_pdf(tmp_path):
    db_file = os.path.join(tmp_path, "test_traffic_ai.db")
    db = DatabaseManager(db_path=db_file)

    # Seed 5 records
    for i in range(1, 6):
        rec = VehicleDetectionRecord(
            vehicle_id=i,
            category="Bus" if i % 2 == 0 else "Car",
            plate_number=f"DL 0{i} EF 1234",
            plate_confidence=0.9,
            timestamp=f"2026-11-07 09:{i*10:02d}:00",
            speed_kmh=40.0 + i * 3,
            direction="INCOMING",
            vehicle_image_path="",
            plate_image_path="",
            video_source="Test_Cam",
            is_violation=bool(i > 3),
            speed_limit=50.0
        )
        db.record_detection(rec)

    assistant = GenAITrafficAssistant(db_manager=db)
    assistant.pdf_generator.output_dir = str(tmp_path)

    # Test Grounded Summary
    summary = assistant.summarize_traffic_conditions()
    assert "Traffic Status Overview" in summary
    assert "A total of **5**" in summary  # Strictly grounded count!

    # Test Query Answering
    ans_viols = assistant.answer_query("How many speeding violations?")
    assert "Violations Recorded" in ans_viols

    ans_peaks = assistant.answer_query("Which hour is the peak hour?")
    assert "Peak Traffic Analysis" in ans_peaks

    ans_count = assistant.answer_query("How many total vehicles?")
    assert "Total Monitored Vehicles" in ans_count
    assert "5" in ans_count

    ans_speed = assistant.answer_query("What is the average speed of traffic?")
    assert "Average Corridor Speed" in ans_speed

    ans_cars = assistant.answer_query("How many cars are there?")
    assert "Car Statistics" in ans_cars

    ans_flow = assistant.answer_query("What is the direction of traffic flow?")
    assert "Directional Traffic Flow" in ans_flow

    ans_limit = assistant.answer_query("What is the speed limit?")
    assert "Speed Limit Configuration" in ans_limit

    ans_plates = assistant.answer_query("Show me recognized license plates")
    assert "License Plate Recognition" in ans_plates

    # Test PDF Generation
    pdf_path = assistant.generate_pdf_report(location_name="Downtown Test", speed_limit=50.0)
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 1000  # Non-empty valid PDF

