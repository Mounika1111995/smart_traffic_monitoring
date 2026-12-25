"""
Vehicle Tracker Implementation (ByteTrack / SORT Architecture)
Assigns unique IDs, tracks across frames, determines direction vectors,
and prevents duplicate counting using two-stage (IoU + Centroid) association.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

@dataclass
class TrackedVehicle:
    track_id: int
    category: str
    box: List[float]  # [x1, y1, x2, y2]
    confidence: float
    history: List[Tuple[float, float]] = field(default_factory=list)  # [(cx, cy), ...]
    time_since_update: int = 0
    hits: int = 1
    direction: str = "UNKNOWN"
    speed_kmh: float = 0.0
    counted: bool = False
    plate_number: str = ""
    plate_confidence: float = 0.0
    plate_crop_path: str = ""
    vehicle_crop_path: str = ""
    violation: bool = False

def calculate_iou(boxA, boxB) -> float:
    """Calculate Intersection over Union (IoU) of two boxes [x1, y1, x2, y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

    unionArea = float(boxAArea + boxBArea - interArea)
    if unionArea <= 0:
        return 0.0
    return interArea / unionArea

def euclidean_dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two 2D points."""
    return float(np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2))

class VehicleTracker:
    def __init__(self, max_age: int = 30, min_hits: int = 1, iou_threshold: float = 0.20, max_centroid_dist: float = 90.0):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_centroid_dist = max_centroid_dist
        self.trackers: List[TrackedVehicle] = []
        self.next_id: int = 1

    def update(self, detections: List[Dict]) -> List[TrackedVehicle]:
        """
        Update vehicle tracks with new detections using two-stage association:
        Stage 1: High-confidence IoU association.
        Stage 2: Centroid proximity association for remaining unmatched detections.
        """
        # Age existing trackers
        for trk in self.trackers:
            trk.time_since_update += 1

        if not detections:
            # Remove stale tracks
            self.trackers = [t for t in self.trackers if t.time_since_update < self.max_age]
            return [t for t in self.trackers if t.time_since_update == 0]

        num_tracks = len(self.trackers)
        num_dets = len(detections)

        matched_track_indices = set()
        matched_det_indices = set()

        # STAGE 1: IoU Cost Matrix Association
        if num_tracks > 0:
            iou_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)
            for t_idx, trk in enumerate(self.trackers):
                for d_idx, det in enumerate(detections):
                    iou_matrix[t_idx, d_idx] = calculate_iou(trk.box, det["box"])

            flat_indices = np.argsort(-iou_matrix.ravel())
            for idx in flat_indices:
                t_idx = idx // num_dets
                d_idx = idx % num_dets
                iou_val = iou_matrix[t_idx, d_idx]

                if iou_val < self.iou_threshold:
                    break
                if t_idx in matched_track_indices or d_idx in matched_det_indices:
                    continue

                # Match confirmed via IoU
                self._update_track(self.trackers[t_idx], detections[d_idx])
                matched_track_indices.add(t_idx)
                matched_det_indices.add(d_idx)

            # STAGE 2: Centroid Proximity Association for Unmatched Tracks & Detections
            # (Prevents losing track when vehicles move quickly or bounding box shifts)
            unmatched_tracks = [t for t in range(num_tracks) if t not in matched_track_indices and self.trackers[t].time_since_update <= 8]
            unmatched_dets = [d for d in range(num_dets) if d not in matched_det_indices]

            for d_idx in unmatched_dets:
                det = detections[d_idx]
                det_cx = (det["box"][0] + det["box"][2]) / 2.0
                det_cy = (det["box"][1] + det["box"][3]) / 2.0
                best_t_idx = None
                best_dist = float("inf")

                for t_idx in unmatched_tracks:
                    if t_idx in matched_track_indices:
                        continue
                    trk = self.trackers[t_idx]
                    if len(trk.history) > 0:
                        dist = euclidean_dist((det_cx, det_cy), trk.history[-1])
                        if dist < self.max_centroid_dist and dist < best_dist:
                            best_dist = dist
                            best_t_idx = t_idx

                if best_t_idx is not None:
                    self._update_track(self.trackers[best_t_idx], det)
                    matched_track_indices.add(best_t_idx)
                    matched_det_indices.add(d_idx)

            # STAGE 3: New Tracks with Duplicate Spatial Suppression
            for d_idx in range(num_dets):
                if d_idx not in matched_det_indices:
                    det = detections[d_idx]
                    cx = (det["box"][0] + det["box"][2]) / 2.0
                    cy = (det["box"][1] + det["box"][3]) / 2.0

                    # Check if this detection is redundant with an existing active track
                    is_duplicate = False
                    for trk in self.trackers:
                        if trk.time_since_update <= 2 and len(trk.history) > 0:
                            if euclidean_dist((cx, cy), trk.history[-1]) < 40.0:
                                is_duplicate = True
                                break

                    if not is_duplicate:
                        new_trk = TrackedVehicle(
                            track_id=self.next_id,
                            category=det["category"],
                            box=det["box"],
                            confidence=det["confidence"],
                            history=[(cx, cy)],
                            time_since_update=0,
                            hits=1
                        )
                        self.next_id += 1
                        self.trackers.append(new_trk)
        else:
            # First detections
            for det in detections:
                cx = (det["box"][0] + det["box"][2]) / 2.0
                cy = (det["box"][1] + det["box"][3]) / 2.0
                new_trk = TrackedVehicle(
                    track_id=self.next_id,
                    category=det["category"],
                    box=det["box"],
                    confidence=det["confidence"],
                    history=[(cx, cy)],
                    time_since_update=0,
                    hits=1
                )
                self.next_id += 1
                self.trackers.append(new_trk)

        # Cleanup lost tracks
        self.trackers = [t for t in self.trackers if t.time_since_update < self.max_age]

        # Return active tracks updated in current frame
        return [t for t in self.trackers if t.time_since_update == 0]

    def _update_track(self, trk: TrackedVehicle, det: Dict):
        """Update tracker attributes with smoothed bounding box."""
        # Smooth bounding box
        alpha = 0.75
        smoothed_box = [
            alpha * det["box"][0] + (1 - alpha) * trk.box[0],
            alpha * det["box"][1] + (1 - alpha) * trk.box[1],
            alpha * det["box"][2] + (1 - alpha) * trk.box[2],
            alpha * det["box"][3] + (1 - alpha) * trk.box[3]
        ]
        trk.box = smoothed_box
        trk.category = det.get("category", trk.category)
        trk.confidence = det.get("confidence", trk.confidence)
        trk.time_since_update = 0
        trk.hits += 1

        cx = (smoothed_box[0] + smoothed_box[2]) / 2.0
        cy = (smoothed_box[1] + smoothed_box[3]) / 2.0
        trk.history.append((cx, cy))
        if len(trk.history) > 30:
            trk.history.pop(0)

        # Determine motion direction from trajectory displacement
        if len(trk.history) >= 4:
            dy = trk.history[-1][1] - trk.history[-4][1]
            if dy > 3.0:
                trk.direction = "INCOMING"
            elif dy < -3.0:
                trk.direction = "OUTGOING"

    def reset(self):
        """Reset tracking state."""
        self.trackers.clear()
        self.next_id = 1
