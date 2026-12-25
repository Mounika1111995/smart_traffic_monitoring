"""
Test Suite: Video Duration, Playback Timeline & Progress Bar
"""
import unittest
import numpy as np
from utils.visualizer import TrafficVisualizer

def format_time_mmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"

class TestVideoTimeline(unittest.TestCase):
    def test_format_time_mmss(self):
        self.assertEqual(format_time_mmss(0.0), "00:00")
        self.assertEqual(format_time_mmss(45.2), "00:45")
        self.assertEqual(format_time_mmss(65.0), "01:05")
        self.assertEqual(format_time_mmss(720.0), "12:00")
        self.assertEqual(format_time_mmss(3665.0), "01:01:05")

    def test_duration_and_remaining_calculation(self):
        total_frames = 900
        fps = 30.0
        total_duration_sec = total_frames / fps
        self.assertEqual(total_duration_sec, 30.0)

        # At frame 300 (10 seconds)
        curr_frame = 300
        curr_sec = curr_frame / fps
        rem_sec = max(0.0, total_duration_sec - curr_sec)
        pct = curr_frame / total_frames

        self.assertEqual(curr_sec, 10.0)
        self.assertEqual(rem_sec, 20.0)
        self.assertAlmostEqual(pct, 0.3333333, places=5)
        self.assertEqual(format_time_mmss(curr_sec), "00:10")
        self.assertEqual(format_time_mmss(rem_sec), "00:20")
        self.assertEqual(format_time_mmss(total_duration_sec), "00:30")

    def test_draw_timeline_bar_overlay(self):
        viz = TrafficVisualizer()
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        annotated = viz.draw_timeline_bar(
            dummy_frame,
            curr_time_str="01:15",
            total_time_str="03:45",
            rem_time_str="02:30",
            progress_pct=0.333,
            speed_text="1.0x"
        )
        self.assertEqual(annotated.shape, (720, 1280, 3))
        # Verify bottom bar is not pure black anymore
        self.assertTrue(np.any(annotated[700:, :] > 0))

def test_playback_timeline_and_controls():
    # 1. Test MM:SS formatting
    assert format_time_mmss(0.0) == "00:00"
    assert format_time_mmss(45.2) == "00:45"
    assert format_time_mmss(65.0) == "01:05"
    assert format_time_mmss(720.0) == "12:00"
    assert format_time_mmss(3665.0) == "01:01:05"

    # 2. Test timeline duration and progress
    total_frames = 900
    fps = 30.0
    total_sec = total_frames / fps
    assert total_sec == 30.0

    curr_frame = 300
    curr_sec = curr_frame / fps
    rem_sec = max(0.0, total_sec - curr_sec)
    pct = curr_frame / total_frames

    assert curr_sec == 10.0
    assert rem_sec == 20.0
    assert abs(pct - 0.333333) < 1e-4
    assert format_time_mmss(curr_sec) == "00:10"
    assert format_time_mmss(rem_sec) == "00:20"
    assert format_time_mmss(total_sec) == "00:30"

    # 3. Test visualizer on-video timeline overlay
    viz = TrafficVisualizer()
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    annotated = viz.draw_timeline_bar(
        dummy_frame,
        curr_time_str="01:15",
        total_time_str="03:45",
        rem_time_str="02:30",
        progress_pct=0.333,
        speed_text="1.0x"
    )
    assert annotated.shape == (720, 1280, 3)
    assert np.any(annotated[700:, :] > 0)

if __name__ == "__main__":
    unittest.main()
