"""YOLO11n inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PIL.Image import Image

from .config import CONFIDENCE_THRESHOLD
from .contracts import Detection

if TYPE_CHECKING:
    from ultralytics import YOLO


def load_model(weights: Path) -> YOLO:
    from ultralytics import YOLO

    return YOLO(str(weights), task="detect")


def predict(model: YOLO, image: Image) -> list[Detection]:
    image_size = model.overrides.get("imgsz", 416)
    result = model.predict(image, conf=CONFIDENCE_THRESHOLD, imgsz=image_size, verbose=False)[0]
    return [
        Detection(xyxy=(x1, y1, x2, y2), confidence=round(float(score), 4))
        for (x1, y1, x2, y2), score in zip(
            result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
        )
    ]
