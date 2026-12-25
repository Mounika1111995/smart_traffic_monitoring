"""
Unit tests for Traffic Model Evaluator (Module J)
"""
import pytest
from utils.model_evaluator import TrafficModelEvaluator

def test_detection_evaluation():
    evaluator = TrafficModelEvaluator()

    gt = [
        {"box": [100, 100, 200, 200], "category": "Car"},
        {"box": [300, 300, 450, 450], "category": "Bus"}
    ]
    preds = [
        {"box": [102, 101, 198, 202], "category": "Car", "confidence": 0.92},
        {"box": [305, 298, 448, 452], "category": "Bus", "confidence": 0.88}
    ]

    metrics = evaluator.evaluate_detections(gt, preds)
    assert metrics["overall_precision"] == 1.0
    assert metrics["overall_recall"] == 1.0
    assert metrics["overall_f1"] == 1.0

def test_speed_error_evaluation():
    evaluator = TrafficModelEvaluator()
    gt_speeds = [45.0, 52.0, 30.0, 60.0]
    est_speeds = [46.2, 51.5, 31.0, 58.8]

    speed_metrics = evaluator.evaluate_speed_estimation(gt_speeds, est_speeds)
    assert speed_metrics["mae_kmh"] < 1.5
    assert speed_metrics["accuracy_within_3kmh_pct"] == 100.0

def test_plate_ocr_evaluation():
    evaluator = TrafficModelEvaluator()
    gt_plates = ["KA01AB1234", "MH12CD5678"]
    pred_plates = ["KA 01 AB 1234", "MH 12 CD 5678"]

    ocr_metrics = evaluator.evaluate_plate_ocr(gt_plates, pred_plates)
    assert ocr_metrics["exact_match_accuracy"] == 100.0

