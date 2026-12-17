"""
Analytics: turns raw tracked objects into numbers a stakeholder cares about
(live count, unique objects seen, per-class breakdown, IN/OUT totals) and
persists events to CSV for later reporting / dashboards.
"""
from __future__ import annotations

import csv
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.tracker import ObjectTracker, TrackedObject


@dataclass
class FrameStats:
    timestamp: float
    fps: float
    live_object_count: int
    live_class_counts: Dict[str, int]
    total_unique_objects: int
    in_counts: Dict[str, int]
    out_counts: Dict[str, int]


class AnalyticsEngine:
    def __init__(self, csv_path: Optional[str] = None):
        self.unique_ids_seen = set()
        self.csv_path = csv_path
        self._frame_count = 0
        self._t_start = time.time()
        self._csv_initialized = False

        if self.csv_path:
            Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "event_type", "track_id", "class_name",
                                  "zone", "direction"])

    def update(self, tracked_objects: List[TrackedObject], tracker: ObjectTracker) -> FrameStats:
        self._frame_count += 1
        live_class_counts: Dict[str, int] = defaultdict(int)

        for obj in tracked_objects:
            self.unique_ids_seen.add(obj.track_id)
            live_class_counts[obj.class_name] += 1

        # persist new crossing events to CSV (drain the tracker's event queue)
        if self.csv_path and tracker.crossing_events:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                for ev in tracker.crossing_events:
                    writer.writerow([time.time(), "crossing", ev["track_id"],
                                      ev["class_name"], ev["zone"], ev["direction"]])
        # Counters live on the tracker. Events belong only to this frame.
        tracker.crossing_events.clear()

        elapsed = time.time() - self._t_start
        fps = self._frame_count / elapsed if elapsed > 0 else 0.0

        return FrameStats(
            timestamp=time.time(),
            fps=round(fps, 2),
            live_object_count=len(tracked_objects),
            live_class_counts=dict(live_class_counts),
            total_unique_objects=len(self.unique_ids_seen),
            in_counts=dict(tracker.in_counts),
            out_counts=dict(tracker.out_counts),
        )
