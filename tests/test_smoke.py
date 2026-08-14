"""
Quick smoke tests -- not exhaustive unit tests, but enough to prove each
layer (detector, tracker, analytics) works in isolation and together.
Run with:  pytest tests/ -v
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.detector import Detector
from app.tracker import ObjectTracker
from app.analytics import AnalyticsEngine
from app.config import LineZone

SAMPLE_IMAGE = os.path.join(os.path.dirname(__file__), "..", "sample_input.mp4")


@pytest.fixture(scope="module")
def first_frame():
    cap = cv2.VideoCapture(SAMPLE_IMAGE)
    ok, frame = cap.read()
    cap.release()
    assert ok, "sample_input.mp4 must exist for smoke tests"
    return frame


def test_detector_returns_detections(first_frame):
    detector = Detector("yolov8n.pt", conf=0.3)
    detections = detector.detect(first_frame)
    assert isinstance(detections, list)
    # the sample video contains a bus + people, so we expect at least one detection
    assert len(detections) > 0
    assert all(hasattr(d, "class_name") for d in detections)


def test_tracker_assigns_ids(first_frame):
    detector = Detector("yolov8n.pt", conf=0.3)
    tracker = ObjectTracker()
    detections = detector.detect(first_frame)
    tracked = tracker.update(detections, first_frame)
    # DeepSORT needs a few frames (n_init) before confirming tracks, so we just
    # check the call doesn't error and returns a list
    assert isinstance(tracked, list)


def test_line_crossing_direction():
    """Unit test for the pure geometry logic, no model needed."""
    from app.tracker import _side_of_line
    # horizontal line from (0,10) to (10,10); point above vs below should have opposite signs
    above = _side_of_line(5, 5, 0, 10, 10, 10)
    below = _side_of_line(5, 15, 0, 10, 10, 10)
    assert (above > 0) != (below > 0)


def test_open_vocab_requires_prompts():
    """YOLO-World models must be given text prompts, or the config is ambiguous."""
    with pytest.raises(ValueError):
        Detector("yolov8s-world.pt", conf=0.3, open_vocab_prompts=None)


def test_analytics_engine_updates(tmp_path):
    csv_path = str(tmp_path / "log.csv")
    analytics = AnalyticsEngine(csv_path=csv_path)
    tracker = ObjectTracker(line_zones=[LineZone("test", 0, 0.5, 1, 0.5)])
    stats = analytics.update([], tracker)
    assert stats.live_object_count == 0
    assert os.path.exists(csv_path)
