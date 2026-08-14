"""
YOLOv8 wrapper.

Isolating "how we get detections" behind one class means we can swap
yolov8n.pt -> yolov8n-seg.pt -> a custom-trained model later without
touching tracking, analytics, or visualization code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    xyxy: np.ndarray          # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    mask: Optional[np.ndarray] = None  # binary segmentation mask (same size as frame), if available


class Detector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.4,
                 wanted_classes: Optional[List[str]] = None,
                 open_vocab_prompts: Optional[List[str]] = None):
        """
        model_path:
            - "yolov8n.pt" / "yolov8s.pt" / etc. -> standard 80 COCO-class detector
            - "yolov8n-seg.pt" -> + instance segmentation masks
            - "yolov8s-world.pt" -> open-vocabulary (zero-shot) detector: pass
              `open_vocab_prompts` (any free-text labels, not limited to COCO's
              80 classes) and it will detect exactly those, e.g.
              ["traffic cone", "sunglasses", "delivery box"].
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.is_segmentation = "seg" in model_path.lower()
        self.is_open_vocab = "world" in model_path.lower()

        if self.is_open_vocab:
            if not open_vocab_prompts:
                raise ValueError(
                    "open_vocab_prompts is required when using a YOLO-World "
                    "('*-world.pt') model, e.g. ['traffic cone', 'sunglasses']."
                )
            # this is what makes YOLO-World "open-vocabulary": we redefine the
            # class list at runtime via free text instead of being stuck with COCO's 80
            self.model.set_classes(open_vocab_prompts)

        self.class_names = self.model.names

        self.wanted_class_ids = None
        if wanted_classes and not self.is_open_vocab:
            # class filtering by name only makes sense for the fixed-vocabulary
            # COCO models; for YOLO-World, open_vocab_prompts already IS the filter
            ids = {cid for cid, name in self.class_names.items() if name in wanted_classes}
            self.wanted_class_ids = ids or None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        result = self.model(frame, conf=self.conf, verbose=False)[0]
        detections: List[Detection] = []

        masks = None
        if self.is_segmentation and result.masks is not None:
            # resize each mask to the original frame size
            masks = result.masks.data.cpu().numpy()

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            if self.wanted_class_ids is not None and cls_id not in self.wanted_class_ids:
                continue
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            mask = None
            if masks is not None and i < len(masks):
                mask = masks[i]
            detections.append(Detection(
                xyxy=xyxy,
                confidence=conf,
                class_id=cls_id,
                class_name=self.class_names[cls_id],
                mask=mask,
            ))
        return detections
