"""Minimal IoU-based object tracker (simplified SORT) with object counting.

How it works each frame:
1. Measure overlap (IoU) between existing tracks and new detections.
2. Match each new detection to the best overlapping track of the same class
   (keeps the same persistent `track_id`).
3. Create a new track ID for unmatched detections and increment the count.
4. Drop tracks that haven't been seen for `max_missed` consecutive frames.
"""

from typing import Any

Box = tuple[int, int, int, int]


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) boxes."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


class ObjectTracker:
    """Assigns persistent IDs to detected objects and counts unique objects."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.next_id = 1
        # Active tracks: {track_id: {"box": ..., "label": ..., "confidence": ..., "missed": ...}}
        self.tracks: dict[int, dict[str, Any]] = {}
        # Total unique objects seen per class label since startup.
        self.total_counts: dict[str, int] = {}

    @property
    def total_unique_objects(self) -> int:
        return sum(self.total_counts.values())

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Match new detections against existing tracks and return tracked objects."""
        # Build all valid (iou, track_id, det_index) pairs of the same class.
        candidates: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for track_id, track in self.tracks.items():
                if track["label"] != det["label"]:
                    continue
                iou = compute_iou(track["box"], det["box"])
                if iou >= self.iou_threshold:
                    candidates.append((iou, track_id, det_idx))

        # Greedy matching: assign highest-IoU pairs first (one-to-one).
        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        tracked_output: list[dict[str, Any]] = []

        for _, track_id, det_idx in candidates:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(track_id)
            matched_dets.add(det_idx)

            det = detections[det_idx]
            self.tracks[track_id].update(
                {"box": det["box"], "confidence": det["confidence"], "missed": 0}
            )
            tracked_output.append({**det, "track_id": track_id})

        # Track IDs that already existed before this frame.
        existing_ids = set(self.tracks.keys())

        # Unmatched detections start brand-new tracks.
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            track_id = self.next_id
            self.next_id += 1
            self.tracks[track_id] = {
                "box": det["box"],
                "label": det["label"],
                "confidence": det["confidence"],
                "missed": 0,
            }
            label = det["label"]
            self.total_counts[label] = self.total_counts.get(label, 0) + 1
            tracked_output.append({**det, "track_id": track_id})

        # Age unmatched existing tracks and remove expired ones.
        for track_id in existing_ids - matched_tracks:
            self.tracks[track_id]["missed"] += 1
            if self.tracks[track_id]["missed"] > self.max_missed:
                del self.tracks[track_id]

        return tracked_output
