"""
Everything that touches pixels for display lives here, kept separate from
detection/tracking/analytics logic so each piece is independently testable.
"""
from __future__ import annotations

import hashlib
from typing import List

import cv2
import numpy as np

from app.analytics import FrameStats
from app.config import LineZone
from app.detector import Detection
from app.tracker import TrackedObject


def _color_for_id(track_id: str):
    """Deterministic, high-contrast color per ID/class so overlays stay readable
    and the same object keeps the same color across frames."""
    h = int(hashlib.md5(track_id.encode()).hexdigest(), 16)
    # keep saturation/value high by picking from a hue wheel instead of raw RGB noise
    hue = h % 180
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_masks(frame: np.ndarray, detections: List[Detection], alpha: float = 0.55) -> np.ndarray:
    overlay = frame.copy()
    any_mask = False
    for det in detections:
        if det.mask is None:
            continue
        any_mask = True
        mask_resized = cv2.resize(det.mask, (frame.shape[1], frame.shape[0]))
        color = _color_for_id(det.class_name)
        mask_bool = mask_resized > 0.5
        overlay[mask_bool] = color
    if any_mask:
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    return frame


def draw_tracks(frame: np.ndarray, tracked_objects: List[TrackedObject]) -> np.ndarray:
    for obj in tracked_objects:
        x1, y1, x2, y2 = obj.xyxy
        color = _color_for_id(obj.track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{obj.class_name} #{obj.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_line_zones(frame: np.ndarray, zones: List[LineZone]) -> np.ndarray:
    h, w = frame.shape[:2]
    for zone in zones:
        p1 = (int(zone.x1 * w), int(zone.y1 * h))
        p2 = (int(zone.x2 * w), int(zone.y2 * h))
        cv2.line(frame, p1, p2, (0, 200, 255), 2)
        cv2.putText(frame, zone.name, (p1[0] + 5, p1[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame: np.ndarray, stats: FrameStats) -> np.ndarray:
    lines = [
        f"FPS: {stats.fps}",
        f"Live objects: {stats.live_object_count}",
        f"Total unique objects: {stats.total_unique_objects}",
    ]
    for zone_name, count in stats.in_counts.items():
        lines.append(f"{zone_name} IN: {count}  OUT: {stats.out_counts.get(zone_name, 0)}")

    y0 = 25
    for i, line in enumerate(lines):
        y = y0 + i * 22
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
