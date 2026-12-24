"""Создание, загрузка и запуск Faster R-CNN с MobileNetV3."""

from pathlib import Path

import torch
from PIL.Image import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN
from torchvision.transforms.functional import to_tensor

from .config import FASTER_RCNN_CONFIDENCE
from .contracts import Detection


def build_model(pretrained: Path | None = None) -> FasterRCNN:
    # Для расчёта AP сохраняем даже рамки с низкой уверенностью.
    settings = {
        "weights": None,
        "weights_backbone": None,
        "box_score_thresh": 0.001,
    }

    if pretrained is None:
        # Архитектура для наших весов. Класс 0 — фон, класс 1 — танк.
        return fasterrcnn_mobilenet_v3_large_320_fpn(num_classes=2, **settings)

    # Для обучения начинаем с весов COCO и заменяем классификатор.
    model = fasterrcnn_mobilenet_v3_large_320_fpn(**settings)
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    return model


def load_model(weights: Path) -> FasterRCNN:
    model = build_model()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict(model: FasterRCNN, image: Image, threshold: float = FASTER_RCNN_CONFIDENCE) -> list[Detection]:
    # TorchVision принимает список изображений в виде тензоров.
    tensor = to_tensor(image)
    results = model([tensor])
    coordinates = results[0]["boxes"].tolist()
    confidences = results[0]["scores"].tolist()

    detections = []
    for box, confidence in zip(coordinates, confidences):
        if confidence < threshold:
            continue

        detection = Detection(xyxy=box, confidence=round(confidence, 4))
        detections.append(detection)

    return detections
