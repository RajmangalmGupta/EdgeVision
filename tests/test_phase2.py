"""Minimal unit tests for Phase 2 object tracking."""

import pytest

from src.tracking.tracker import ObjectTracker, compute_iou


def test_compute_iou_cases() -> None:
    box = (0, 0, 100, 100)
    assert compute_iou(box, box) == pytest.approx(1.0)
    assert compute_iou(box, (200, 200, 300, 300)) == pytest.approx(0.0)
    # Overlap is 50x100 = 5000; union is 10000 + 10000 - 5000 = 15000.
    assert compute_iou(box, (50, 0, 150, 100)) == pytest.approx(1 / 3)


def test_tracker_keeps_persistent_id_and_counts_once() -> None:
    tracker = ObjectTracker(iou_threshold=0.3, max_missed=2)

    frame1 = tracker.update([{"box": (10, 10, 110, 110), "confidence": 0.9, "label": "person"}])
    frame2 = tracker.update([{"box": (20, 10, 120, 110), "confidence": 0.88, "label": "person"}])

    assert frame1[0]["track_id"] == frame2[0]["track_id"]
    assert tracker.total_counts == {"person": 1}
    assert tracker.total_unique_objects == 1


def test_tracker_separates_different_classes() -> None:
    tracker = ObjectTracker(iou_threshold=0.3, max_missed=2)

    out1 = tracker.update([{"box": (10, 10, 100, 100), "confidence": 0.9, "label": "person"}])
    out2 = tracker.update([{"box": (10, 10, 100, 100), "confidence": 0.9, "label": "chair"}])

    assert out1[0]["track_id"] != out2[0]["track_id"]
    assert tracker.total_counts == {"person": 1, "chair": 1}


def test_tracker_removes_stale_tracks_after_max_missed() -> None:
    tracker = ObjectTracker(iou_threshold=0.3, max_missed=2)
    tracker.update([{"box": (0, 0, 50, 50), "confidence": 0.9, "label": "bottle"}])
    assert len(tracker.tracks) == 1

    tracker.update([])  # missed = 1
    tracker.update([])  # missed = 2
    assert len(tracker.tracks) == 1

    tracker.update([])  # missed = 3 > max_missed (2) -> removed
    assert len(tracker.tracks) == 0


def test_tracker_assigns_new_id_after_track_expires() -> None:
    tracker = ObjectTracker(iou_threshold=0.3, max_missed=1)
    first = tracker.update([{"box": (0, 0, 50, 50), "confidence": 0.9, "label": "cup"}])
    tracker.update([])  # missed = 1
    tracker.update([])  # missed = 2 -> expired
    second = tracker.update([{"box": (0, 0, 50, 50), "confidence": 0.9, "label": "cup"}])

    assert second[0]["track_id"] != first[0]["track_id"]
    assert tracker.total_counts["cup"] == 2
