"""
Tracking layer: DeepSORT for persistent IDs + line-crossing (IN/OUT) logic.

Line-crossing counting is the classic real-world use case for tracking
(footfall counting, traffic counting, retail analytics) -- it's what turns
"we can detect objects" into "we can measure something a business cares about".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from deep_sort_realtime.deepsort_tracker import DeepSort

from app.config import LineZone
from app.detector import Detection


@dataclass
class TrackedObject:
    track_id: str
    class_name: str
    xyxy: Tuple[int, int, int, int]
    centroid: Tuple[float, float]


def _side_of_line(px, py, x1, y1, x2, y2) -> float:
    """Signed area trick: tells us which side of the line a point is on."""
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


class ObjectTracker:
    def __init__(self, line_zones: Optional[List[LineZone]] = None,
                 max_age: int = 30, n_init: int = 3):
        self.deepsort = DeepSort(max_age=max_age, n_init=n_init, nms_max_overlap=1.0)
        self.line_zones = line_zones or []

        # per-track last known side of each line, so we can detect a sign flip = crossing
        self._last_side: Dict[Tuple[str, str], float] = {}
        self.in_counts: Dict[str, int] = {zone.name: 0 for zone in self.line_zones}
        self.out_counts: Dict[str, int] = {zone.name: 0 for zone in self.line_zones}
        self.crossing_events: List[dict] = []  # log of {track_id, class, zone, direction}

    def update(self, detections: List[Detection], frame) -> List[TrackedObject]:
        h, w = frame.shape[:2]

        ds_input = [
            ([d.xyxy[0], d.xyxy[1], d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]],
             d.confidence, d.class_name)
            for d in detections
        ]
        tracks = self.deepsort.update_tracks(ds_input, frame=frame)

        results: List[TrackedObject] = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            cls_name = t.get_det_class() or "object"

            obj = TrackedObject(
                track_id=t.track_id,
                class_name=cls_name,
                xyxy=(x1, y1, x2, y2),
                centroid=(cx, cy),
            )
            results.append(obj)
            self._check_line_crossings(obj, w, h)

        return results

    def _check_line_crossings(self, obj: TrackedObject, frame_w: int, frame_h: int):
        for zone in self.line_zones:
            lx1, ly1 = zone.x1 * frame_w, zone.y1 * frame_h
            lx2, ly2 = zone.x2 * frame_w, zone.y2 * frame_h

            side = _side_of_line(obj.centroid[0], obj.centroid[1], lx1, ly1, lx2, ly2)
            key = (obj.track_id, zone.name)
            last = self._last_side.get(key)
            self._last_side[key] = side

            if last is None or last == 0 or side == 0:
                continue
            # sign flipped => the object crossed the line since the last frame
            if (last > 0) != (side > 0):
                direction = "IN" if side > 0 else "OUT"
                if direction == "IN":
                    self.in_counts[zone.name] += 1
                else:
                    self.out_counts[zone.name] += 1
                self.crossing_events.append({
                    "track_id": obj.track_id,
                    "class_name": obj.class_name,
                    "zone": zone.name,
                    "direction": direction,
                })
