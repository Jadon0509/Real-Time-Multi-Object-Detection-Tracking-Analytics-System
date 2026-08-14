"""
Optional FastAPI layer: exposes the pipeline's live stats as a JSON API,
so a dashboard / another service can poll "how many people right now"
without touching OpenCV at all. This is what turns a CV script into a
usable backend service (relevant to the JD's "AI/ML APIs" skill).

Run standalone (after the pipeline sets app.pipeline.latest_stats):
    uvicorn app.api:api --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import dataclasses

from fastapi import FastAPI

from app import pipeline

api = FastAPI(title="Real-Time Object Tracking API", version="1.0")


@api.get("/health")
def health():
    return {"status": "ok"}


@api.get("/stats")
def get_stats():
    if pipeline.latest_stats is None:
        return {"message": "No frames processed yet."}
    return dataclasses.asdict(pipeline.latest_stats)
