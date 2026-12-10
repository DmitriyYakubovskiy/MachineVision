"""Faster R-CNN with a MobileNetV3 backbone."""

from pathlib import Path

import torch
from PIL.Image import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN
from torchvision.transforms.functional import to_tensor

from .config import CONFIDENCE_THRESHOLD
from .contracts import Detection


def build_model(pretrained: Path | None = None) -> FasterRCNN:
    settings = {"weights": None, "weights_backbone": None, "box_score_thresh": 0.001}
    if pretrained is None:
        return fasterrcnn_mobilenet_v3_large_320_fpn(num_classes=2, **settings)

    model = fasterrcnn_mobilenet_v3_large_320_fpn(**settings)
    model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    return model


def load_model(weights: Path) -> FasterRCNN:
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(model: FasterRCNN, image: Image) -> list[Detection]:
    result = model([to_tensor(image)])[0]
    return [
        Detection(xyxy=(x1, y1, x2, y2), confidence=round(float(score), 4))
        for (x1, y1, x2, y2), score in zip(result["boxes"].tolist(), result["scores"].tolist())
        if score >= CONFIDENCE_THRESHOLD
    ]
