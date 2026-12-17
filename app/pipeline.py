"""
Orchestrates the full loop: capture -> detect -> track -> analyze -> draw -> save.

Also exposes `latest_stats` (thread-safe-ish, single writer/single reader) so
the optional FastAPI layer can serve live numbers without coupling to OpenCV.
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2

from app.analytics import AnalyticsEngine, FrameStats
from app.config import AppConfig
from app.detector import Detector
from app.tracker import ObjectTracker
from app.visualizer import draw_hud, draw_line_zones, draw_masks, draw_tracks

logger = logging.getLogger("rtmot")

# shared state read by the API layer (single-process app, good enough for this scope)
latest_stats: Optional[FrameStats] = None


def _resolve_source(source: str):
    return int(source) if str(source).isdigit() else source


def run_pipeline(config: AppConfig):
    global latest_stats
    latest_stats = None

    logger.info("Loading model: %s (segmentation=%s, open_vocab=%s)",
                config.model_path, config.use_segmentation, bool(config.open_vocab_prompts))
    detector = Detector(config.model_path, conf=config.conf_threshold,
                         wanted_classes=config.classes,
                         open_vocab_prompts=config.open_vocab_prompts)
    tracker = ObjectTracker(line_zones=config.line_zones)
    analytics = AnalyticsEngine(csv_path=config.log_csv_path)

    source = _resolve_source(config.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {config.source}")

    writer = None
    try:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if config.save_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(config.save_path, fourcc, fps_in, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open output video: {config.save_path}")
            logger.info("Saving annotated output to %s", config.save_path)

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                logger.info("End of stream.")
                break
            frame_idx += 1

            detections = detector.detect(frame)
            tracked_objects = tracker.update(detections, frame)
            stats = analytics.update(tracked_objects, tracker)
            latest_stats = stats

            if detector.is_segmentation:
                frame = draw_masks(frame, detections)
            frame = draw_tracks(frame, tracked_objects)
            frame = draw_line_zones(frame, config.line_zones)
            frame = draw_hud(frame, stats)

            if writer is not None:
                writer.write(frame)

            if config.display:
                cv2.imshow("Real-Time Multi-Object Detection & Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("'q' pressed, stopping.")
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if config.display:
            cv2.destroyAllWindows()

    logger.info("Frames processed: %d | Unique objects seen: %d",
                frame_idx, len(analytics.unique_ids_seen))
    return analytics
