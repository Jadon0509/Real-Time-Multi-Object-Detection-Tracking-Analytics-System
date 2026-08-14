<<<<<<< HEAD
# Real-Time Multi-Object Detection, Tracking & Analytics System

An end-to-end computer vision system that detects objects in real time, tracks
each one across frames with a persistent ID, counts how many cross a
configurable virtual line (footfall / traffic counting), and exposes live
statistics over a REST API — all driven by a single YAML config file.

Built with **YOLOv8 (Ultralytics)** for detection + instance segmentation,
**DeepSORT** for multi-object tracking, and **FastAPI** for serving live
analytics.

## Why this exists
Most "object detection" demos stop at drawing boxes on a video. This project
goes one step further and answers the questions a real product/business
actually asks: *how many objects are here right now, how many unique objects
have passed through, and how many crossed in vs. out of a zone* — then makes
those numbers available both as a logged CSV and as a live JSON API.

## Architecture

```
                 ┌────────────┐
   video/webcam  │  main.py   │  loads config.yaml, wires everything together
  ──────────────▶│            │◀── optional: --api starts FastAPI in a thread
                 └─────┬──────┘
                       │
                 ┌─────▼──────┐      ┌─────────────┐      ┌───────────────┐
                 │ detector.py│ ───▶ │ tracker.py  │ ───▶ │ analytics.py  │
                 │  YOLOv8    │      │  DeepSORT + │      │ live/unique   │
                 │  (+ seg)   │      │  line-cross │      │ counts + CSV  │
                 └────────────┘      └─────────────┘      └───────┬───────┘
                                                                    │
                 ┌─────────────┐                            ┌──────▼──────┐
                 │visualizer.py│◀── draws boxes/masks/HUD ── │  api.py     │
                 │  (OpenCV)   │                             │  /stats     │
                 └─────────────┘                             │  /health    │
                                                               └─────────────┘
```

Each stage is a separate module with a narrow responsibility, so any one piece
(e.g. swap YOLOv8 for a custom-trained model, or DeepSORT for ByteTrack) can be
replaced without touching the rest — the kind of separation an interviewer
will expect from someone who's shipped more than a single script.

## Features
- **Detection**: YOLOv8 pretrained on COCO (80 classes), configurable confidence threshold and class filter
- **Instance segmentation**: optional pixel-level masks (`yolov8n-seg.pt`), not just boxes
- **Open-vocabulary (zero-shot) detection**: optional YOLO-World mode (`yolov8s-world.pt`) detects *any* object described in plain text — not limited to COCO's 80 fixed classes, no retraining needed
- **Multi-object tracking**: DeepSORT gives every object a stable ID across frames, robust to brief occlusion
- **Line-crossing analytics**: define any number of virtual lines; get live IN/OUT counts per line (classic footfall/traffic-counting use case)
- **CSV event logging**: every crossing event is persisted with a timestamp for later reporting/dashboards
- **Live REST API**: `/stats` returns current counts as JSON, `/health` for liveness checks — lets any dashboard or service consume the analytics without touching OpenCV
- **Config-driven**: model, thresholds, classes, source, lines, API — all in `config.yaml`, no code edits needed
- **Tested**: smoke tests cover detector, tracker, geometry, and analytics logic

## Quickstart

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Run on your webcam:**
```bash
python main.py --config config.yaml --source 0
```

**Run on a video file, save annotated output, and serve live stats:**
```bash
python main.py --config config.yaml --source video.mp4 --save output.mp4 --api
# then in another terminal:
curl http://localhost:8000/stats
```

**Open-vocabulary (zero-shot) detection — detect anything you can describe:**
```bash
python main.py --config config.yaml --source 0 \
  --prompts "traffic cone" "delivery box" "yellow helmet"
```
This switches to YOLO-World, which understands free-text labels instead of
being limited to COCO's 80 classes. First run downloads CLIP text-encoder
weights (~350MB), so it needs an internet connection the first time.

## Configuration (`config.yaml`)
```yaml
model_path: yolov8n.pt        # or yolov8n-seg.pt for segmentation masks
use_segmentation: false
conf_threshold: 0.4
classes: [person, car, bus]   # omit to track all 80 COCO classes
source: "0"                   # webcam index or video path
line_zones:
  - name: entrance_line
    x1: 0.0
    y1: 0.55
    x2: 1.0
    y2: 0.55            # normalized coords -> works at any resolution
api_enabled: false
```

## Open-Vocabulary Mode (detect anything, not just COCO's 80 classes)
Standard YOLOv8 can only detect the 80 categories it was trained on (COCO).
To detect something outside that list — say a company product, a construction
hazard, or any object you can describe in words — switch to YOLO-World:

```yaml
model_path: yolov8s-world.pt
open_vocab_prompts: ["traffic cone", "delivery box", "yellow helmet"]
```
or via CLI (auto-switches the model for you):
```bash
python main.py --config config.yaml --prompts "traffic cone" "yellow helmet"
```
This is zero-shot: no dataset collection, no training loop. Trade-off is it's
generally less accurate/slower than a model fine-tuned on your own labeled
data for the same objects — the right call depends on how much data/time you have.

## API

| Endpoint  | Method | Response                                                        |
|-----------|--------|-------------------------------------------------------------------|
| `/stats`  | GET    | `{fps, live_object_count, live_class_counts, total_unique_objects, in_counts, out_counts}` |
| `/health` | GET    | `{"status": "ok"}`                                                |

## Tests
```bash
pytest tests/ -v
```

## Tech Stack
`Python` · `PyTorch` · `Ultralytics YOLOv8` (detection + segmentation) · `YOLO-World`
(open-vocabulary detection) · `OpenCV` · `DeepSORT` · `FastAPI` / `Uvicorn` · `PyYAML` · `Pytest`

## Resume Bullet
> Designed and built a modular real-time computer vision system (YOLOv8 +
> DeepSORT) performing object detection, instance segmentation, and
> multi-object tracking, with an open-vocabulary (YOLO-World) mode for
> zero-shot detection of arbitrary objects, configurable line-crossing
> analytics, CSV event logging, and a FastAPI endpoint serving live
> statistics — covered by automated smoke tests.

## Interview talking points (why this design)
- **Why DeepSORT over simple centroid tracking**: DeepSORT combines motion
  (Kalman filter) with an appearance embedding, so IDs survive brief
  occlusion (e.g. one person walking behind another) — plain centroid
  trackers lose the ID the moment two boxes get close.
- **Why line-crossing via signed-side-of-line, not just position checks**:
  storing each track's last "side" of the line and checking for a sign flip
  is O(1) per object per frame and works for a line at any angle, not just
  horizontal/vertical.
- **Why config.yaml instead of hardcoded values**: lets non-engineers retune
  thresholds/zones without a code change or redeploy — closer to how this
  would actually be operated in production (e.g. a store manager adjusting
  the counting line).
- **Why a separate API layer**: decouples "running the CV pipeline" from
  "consuming its output" — a dashboard, a Slack bot, or another microservice
  can all poll `/stats` independently.
- **Why an optional open-vocabulary mode**: fixed 80-class detectors can't
  detect anything outside COCO (e.g. a company-specific product or a rare
  object) without collecting data and fine-tuning. YOLO-World solves this by
  matching image regions against a CLIP text embedding of whatever labels you
  give it at runtime — genuinely useful when you don't have time/data to
  retrain, at some cost to accuracy vs. a fine-tuned model.

## Possible Extensions
- Swap DeepSORT for ByteTrack/BoT-SORT for higher FPS on constrained hardware
- Add speed estimation (pixels/frame → real-world units with camera calibration)
- Push analytics to a time-series DB (InfluxDB/Prometheus) for a Grafana dashboard
- Fine-tune YOLOv8 on a custom dataset for domain-specific classes
- Containerize with Docker for deployment, once the core system is stable
=======
# Real-Time-Multi-Object-Detection-Tracking-Analytics-System
>>>>>>> 87e765c1762b35de031a6ab1154e80b59489741d
