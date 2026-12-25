"""
Automated Test Runner for Intelligent Traffic Monitoring System
Executes test suites and reports pass/fail diagnostics.
"""
import sys
import traceback
import tempfile

def run_all_tests():
    print("=" * 65)
    print("🚦 RUNNING INTELLIGENT TRAFFIC MONITORING TEST SUITES")
    print("=" * 65)

    test_modules = [
        ("Tracking (Module C)", "tests.test_tracking", ["test_iou_calculation", "test_tracker_assignment_and_direction"]),
        ("Counting (Module E)", "tests.test_counter", ["test_counter_line_crossing"]),
        ("Speed Estimation (Module F)", "tests.test_speed", ["test_homography_and_speed_estimation", "test_speeding_violation_flag"]),
        ("Plate OCR (Module D)", "tests.test_plate", ["test_plate_recognizer_flow", "test_unclear_plate_handling"]),
        ("Database & MySQL Migration (Module G)", "tests.test_db", ["test_database_crud_and_metrics"]),
        ("GenAI Assistant & PDF Reports (Module I)", "tests.test_genai_reports", ["test_genai_grounded_summary_and_pdf"]),
        ("Video Timeline & Playback (UI Controls)", "tests.test_timeline", ["test_playback_timeline_and_controls"]),
        ("Model Evaluation Benchmarks (Module J)", "tests.test_evaluation", ["test_detection_evaluation", "test_speed_error_evaluation", "test_plate_ocr_evaluation"])
    ]

    total_passed = 0
    total_failed = 0

    for suite_name, mod_name, test_funcs in test_modules:
        print(f"\n▶ Suite: {suite_name}")
        try:
            mod = __import__(mod_name, fromlist=test_funcs)
            for func_name in test_funcs:
                fn = getattr(mod, func_name)
                try:
                    # Check if function expects tmp_path argument
                    if "tmp_path" in fn.__code__.co_varnames:
                        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
                            fn(tmp_dir)
                    else:
                        fn()
                    print(f"  [PASS] {func_name}")
                    total_passed += 1
                except Exception as e:
                    print(f"  [FAIL] {func_name}: {e}")
                    traceback.print_exc()
                    total_failed += 1
        except Exception as e:
            print(f"  [ERROR] Failed to load module {mod_name}: {e}")
            traceback.print_exc()
            total_failed += len(test_funcs)

    print("\n" + "=" * 65)
    print(f"SUMMARY: {total_passed} PASSED, {total_failed} FAILED out of {total_passed + total_failed} tests.")
    print("=" * 65)

    if total_failed > 0:
        sys.exit(1)
    else:
        print("ALL TESTS PASSED SUCCESSFULLY! (100% Green)")

if __name__ == "__main__":
    run_all_tests()
