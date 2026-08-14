"""
Real-Time Multi-Object Detection & Tracking System (Advanced)
----------------------------------------------------------------
YOLOv8 (detection + optional instance segmentation) + DeepSORT (tracking)
+ line-crossing IN/OUT analytics + CSV logging + optional live FastAPI stats endpoint.

USAGE
    python main.py --config config.yaml
    python main.py --config config.yaml --source 0 --save out.mp4
    python main.py --config config.yaml --api          # also serves /stats on :8000
"""
from __future__ import annotations

import argparse
import logging
import threading

from app.config import AppConfig
from app.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rtmot")


def parse_args():
    p = argparse.ArgumentParser(description="Real-Time Multi-Object Detection & Tracking (Advanced)")
    p.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config")
    # CLI overrides (optional convenience, config.yaml stays the source of truth)
    p.add_argument("--source", type=str, default=None)
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--api", action="store_true", help="Also start the FastAPI stats server")
    p.add_argument("--prompts", nargs="*", default=None,
                   help="Open-vocabulary text prompts, only used with a '*-world.pt' model, "
                        "e.g. --prompts 'traffic cone' 'delivery box' 'yellow helmet'")
    return p.parse_args()


def maybe_start_api(config: AppConfig):
    def _run():
        import uvicorn
        uvicorn.run("app.api:api", host=config.api_host, port=config.api_port, log_level="warning")

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    logger.info("API server running at http://%s:%s/stats", config.api_host, config.api_port)


def main():
    args = parse_args()
    config = AppConfig.from_yaml(args.config)

    if args.source is not None:
        config.source = args.source
    if args.save is not None:
        config.save_path = args.save
    if args.no_display:
        config.display = False
    if args.api:
        config.api_enabled = True
    if args.prompts:
        config.open_vocab_prompts = args.prompts
        if "world" not in config.model_path.lower():
            # --prompts implies open-vocabulary mode; auto-switch to a
            # YOLO-World model unless the config already points to one
            config.model_path = "yolov8s-world.pt"
            logger.info("--prompts given: switching model to yolov8s-world.pt")

    if config.api_enabled:
        maybe_start_api(config)

    run_pipeline(config)


if __name__ == "__main__":
    main()
