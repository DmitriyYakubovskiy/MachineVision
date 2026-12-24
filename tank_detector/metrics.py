"""Оценка Faster R-CNN по тем же правилам AP, что и у YOLO."""

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

from .config import ROOT


@torch.inference_mode()
def evaluate(model, loader):
    """Сравнивает предсказания со всеми размеченными рамками в выборке."""
    model.eval()
    matcher = DetectionValidator(save_dir=ROOT / "runs" / "detect" / "faster_rcnn")
    matches = []
    confidences = []
    predicted_classes = []
    true_classes = []

    for images, targets in loader:
        # Для AP нужны и слабые предсказания, поэтому обходим порог веб-сервиса.
        predictions = model(images)
        for prediction, target in zip(predictions, targets):
            # IoU — площадь пересечения двух рамок, делённая на площадь их объединения.
            iou = box_iou(target["boxes"], prediction["boxes"])
            matched = matcher.match_predictions(prediction["labels"], target["labels"], iou)

            matches.append(matched.numpy())
            confidences.append(prediction["scores"].numpy())
            predicted_classes.append(prediction["labels"].numpy())
            true_classes.append(target["labels"].numpy())

    # Считаем AP по всей выборке сразу. Шестой результат функции — таблица AP.
    metrics = ap_per_class(
        tp=np.concatenate(matches),
        conf=np.concatenate(confidences),
        pred_cls=np.concatenate(predicted_classes),
        target_cls=np.concatenate(true_classes),
    )
    ap = metrics[5]

    # Строки — классы, столбцы — пороги IoU от 0.50 до 0.95 с шагом 0.05.
    return {
        "AP50": float(ap[:, 0].mean()),
        "AP75": float(ap[:, 5].mean()),
        "AP50-95": float(ap.mean()),
    }
