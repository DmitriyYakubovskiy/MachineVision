"""Загрузка YOLO11n и поиск танков на одном скриншоте."""

from pathlib import Path

from PIL.Image import Image

from .config import YOLO_CONFIDENCE, YOLO_IMAGE_SIZE
from .contracts import Detection


def load_model(weights: Path):
    # Подключаем Ultralytics только при первом запуске YOLO.
    from ultralytics import YOLO

    return YOLO(str(weights), task="detect")


def predict(model, image: Image, threshold: float = YOLO_CONFIDENCE) -> list[Detection]:
    # YOLO сама отбрасывает рамки с низкой уверенностью.
    image_size = model.overrides.get("imgsz", YOLO_IMAGE_SIZE)
    results = model.predict(
        image,
        imgsz=image_size,
        conf=threshold,
        verbose=False,
    )

    # Передали один кадр, поэтому берём первый результат.
    boxes = results[0].boxes
    coordinates = boxes.xyxy.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()

    detections = []
    for box, confidence in zip(coordinates, confidences):
        detection = Detection(xyxy=box, confidence=round(confidence, 4))
        detections.append(detection)

    return detections
