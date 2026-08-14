"""
Configuration loader.

Keeping settings in a YAML file (instead of hardcoding / long argparse chains)
is what separates a "script" from a small production-style system: anyone can
retune the app without touching code.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional, Tuple

import yaml


@dataclasses.dataclass
class LineZone:
    """A virtual line used for IN/OUT crossing counts (e.g. footfall, traffic)."""
    name: str
    # normalized coordinates (0-1) so the line scales to any resolution
    x1: float
    y1: float
    x2: float
    y2: float


@dataclasses.dataclass
class AppConfig:
    model_path: str = "yolov8n.pt"
    use_segmentation: bool = False
    conf_threshold: float = 0.4
    classes: Optional[List[str]] = None
    open_vocab_prompts: Optional[List[str]] = None  # used only for "*-world.pt" models
    source: str = "0"
    save_path: Optional[str] = None
    display: bool = True
    log_csv_path: Optional[str] = "analytics_log.csv"
    line_zones: List[LineZone] = dataclasses.field(default_factory=list)
    api_enabled: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @staticmethod
    def from_yaml(path: str) -> "AppConfig":
        data = yaml.safe_load(Path(path).read_text())
        zones = [LineZone(**z) for z in data.pop("line_zones", []) or []]
        cfg = AppConfig(**data)
        cfg.line_zones = zones
        return cfg
