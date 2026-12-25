"""
Traffic Video Recording and Source Management Module
Handles live camera feeds (webcam, CCTV RTSP/HTTP), video upload playback,
and original & annotated video recording with Start/Pause/Stop/Save states.
"""
import cv2
import os
import time
from datetime import datetime
from typing import Optional, Tuple, Dict, Any
from config.settings import RECORDS_DIR

class VideoRecorder:
    def __init__(self, output_dir: str = str(RECORDS_DIR)):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.state = "STOPPED"  # STOPPED, RECORDING, PAUSED
        self.raw_writer: Optional[cv2.VideoWriter] = None
        self.annotated_writer: Optional[cv2.VideoWriter] = None
        self.raw_filepath: Optional[str] = None
        self.annotated_filepath: Optional[str] = None
        self.frame_count = 0
        self.start_time: Optional[float] = None
        self.paused_duration = 0.0
        self.pause_start: Optional[float] = None

    def start_recording(self, width: int, height: int, fps: float = 30.0, prefix: str = "traffic") -> Tuple[str, str]:
        """Initialize video writers for original and annotated streams."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.raw_filepath = os.path.join(self.output_dir, f"{prefix}_raw_{timestamp}.mp4")
        self.annotated_filepath = os.path.join(self.output_dir, f"{prefix}_annotated_{timestamp}.mp4")

        # Use mp4v fourcc codec for universal MP4 compatibility
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_writer = cv2.VideoWriter(self.raw_filepath, fourcc, fps, (width, height))
        self.annotated_writer = cv2.VideoWriter(self.annotated_filepath, fourcc, fps, (width, height))

        self.state = "RECORDING"
        self.frame_count = 0
        self.start_time = time.time()
        self.paused_duration = 0.0
        return self.raw_filepath, self.annotated_filepath

    def pause_recording(self):
        """Pause active recording."""
        if self.state == "RECORDING":
            self.state = "PAUSED"
            self.pause_start = time.time()

    def resume_recording(self):
        """Resume paused recording."""
        if self.state == "PAUSED":
            self.state = "RECORDING"
            if self.pause_start:
                self.paused_duration += (time.time() - self.pause_start)
                self.pause_start = None

    def write_frames(self, raw_frame, annotated_frame):
        """Write current raw and annotated frames if recording."""
        if self.state == "RECORDING":
            if self.raw_writer and raw_frame is not None:
                self.raw_writer.write(raw_frame)
            if self.annotated_writer and annotated_frame is not None:
                self.annotated_writer.write(annotated_frame)
            self.frame_count += 1

    def stop_recording(self) -> Dict[str, Any]:
        """Finalize video files and return summary."""
        if self.state == "STOPPED":
            return {}

        self.state = "STOPPED"
        if self.raw_writer:
            self.raw_writer.release()
            self.raw_writer = None
        if self.annotated_writer:
            self.annotated_writer.release()
            self.annotated_writer = None

        total_time = 0.0
        if self.start_time:
            total_time = round(time.time() - self.start_time - self.paused_duration, 2)

        result = {
            "raw_video_path": self.raw_filepath,
            "annotated_video_path": self.annotated_filepath,
            "frames_recorded": self.frame_count,
            "duration_seconds": total_time
        }
        return result


class VideoSourceManager:
    def __init__(self, source_path_or_cam: Any = 0):
        self.source = source_path_or_cam
        self.cap: Optional[cv2.VideoCapture] = None
        self._open_source()

    def _open_source(self):
        """Open video capture from file, webcam index or stream URL."""
        if isinstance(self.source, str) and self.source.isdigit():
            self.cap = cv2.VideoCapture(int(self.source))
        else:
            self.cap = cv2.VideoCapture(self.source)

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def get_properties(self) -> Tuple[int, int, float]:
        """Return (width, height, fps)."""
        if not self.is_opened():
            return 1280, 720, 30.0
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or fps > 120:
            fps = 30.0
        return w, h, fps

    def read_frame(self, loop: bool = True) -> Tuple[bool, Optional[Any]]:
        """Read next frame, with optional looping for sample/recorded video."""
        if not self.is_opened():
            return False, None
        ret, frame = self.cap.read()
        if not ret and loop:
            # Rewind to start if loop enabled
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None
