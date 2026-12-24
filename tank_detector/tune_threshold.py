"""Подбор порогов на val. Флаг --site сравнивает YOLO11n и Faster R-CNN для сайта."""

import argparse
import csv

import torch
from torchvision.transforms.functional import to_tensor

from . import config, faster_rcnn, yolo
from .contracts import Detection
from .evaluate_scenarios import compare
from .images import decode_screenshot
from .rcnn_dataset import read_boxes

WEIGHTS = {
    5: config.WEIGHTS_DIR / "faster_rcnn.pt",
    19: config.WEIGHTS_DIR / "faster_rcnn_flip_best.pt",
}
BASE = 0.25
OUTPUT = config.ROOT / "experiments" / "thresholds"


@torch.inference_mode()
def predict_split(model, split, *, is_yolo=False):
    """Модель работает один раз на каждый кадр. Порог применяем до округления оценок."""
    dataset = config.DATASET
    frames = []
    for path in sorted((dataset / "images" / split).glob("*.png")):
        image = decode_screenshot(path.read_bytes())
        label = dataset / "labels" / split / (path.stem + ".txt")
        targets = read_boxes(label, image.size, flip=False)
        if is_yolo:
            size = model.overrides.get("imgsz", config.YOLO_IMAGE_SIZE)
            result = model.predict(image, imgsz=size, conf=0.01, verbose=False)[0]
            coords, scores = result.boxes.xyxy, result.boxes.conf
        else:
            result = model([to_tensor(image)])[0]
            coords, scores = result["boxes"], result["scores"]
        boxes = [
            Detection(xyxy=box, confidence=score)
            for box, score in zip(coords.tolist(), scores.tolist())
            if score >= 0.01
        ]
        frames.append((path.stem, boxes, targets))
    if not frames:
        raise ValueError(f"Пустая выборка {split}")
    return frames


def measure(frames, epoch, threshold, details=None):
    tp = fp = fn = exact = 0
    for name, boxes, targets in frames:
        visible = [box for box in boxes if box.confidence >= threshold]
        hits, extra, missed = compare(visible, targets)
        tp += hits
        fp += extra
        fn += missed
        exact += int(extra == 0 and missed == 0)
        if details is not None:
            details.append(dict(frame=name, epoch=epoch, threshold=threshold, tp=hits, fp=extra, fn=missed))
    return dict(
        epoch=epoch, threshold=threshold, frames=len(frames), tp=tp, fp=fp, fn=fn, exact=exact,
        precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def save_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def best_f1(rows):
    # При равенстве результатов берём меньше ложных рамок, затем меньший порог.
    return max(rows, key=lambda x: (x["f1"], -x["fp"], -x["threshold"]))


def select_thresholds(validation):
    best = {epoch: best_f1(rows) for epoch, rows in validation.items()}
    limit = validation[5][0]["fp"]
    candidates = [r for r in validation[19] if r["fp"] <= limit]
    selected = [
        {"rule": "max_f1", **best[5]},
        {"rule": "max_f1", **best[19]},
    ]
    if candidates:
        constrained = max(candidates, key=lambda x: (x["tp"], -x["fp"], -x["threshold"]))
        selected.append({"rule": "max_tp_at_fp_limit", **constrained})
    return selected


def select_site_thresholds():
    # У этих весов заранее выбраны эпохи. Для подбора порога используем только val.
    rows = []
    selected = []
    for name, epoch, model in [
        ("yolo", 25, yolo.load_model(config.YOLO_WEIGHTS)),
        ("faster-rcnn", 19, faster_rcnn.load_model(WEIGHTS[19])),
    ]:
        frames = predict_split(model, "val", is_yolo=name == "yolo")
        scores = [
            {"model": name, **measure(frames, epoch, i / 100)}
            for i in range(1, 100)
        ]
        rows.extend(scores)
        selected.append(best_f1(scores))
    save_csv("site_validation.csv", rows)
    save_csv("site_selected.csv", selected)
    print("По максимуму F1 на валидации:", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", action="store_true", help="Подобрать пороги для двух моделей сайта")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if args.site:
        select_site_thresholds()
        return
    models = {epoch: faster_rcnn.load_model(path) for epoch, path in WEIGHTS.items()}
    validation = {}
    for epoch, model in models.items():
        frames = predict_split(model, "val")
        validation[epoch] = [measure(frames, epoch, i / 100) for i in range(25, 100)]
    selected = select_thresholds(validation)
    save_csv("validation.csv", validation[5] + validation[19])
    save_csv("selected.csv", selected)
    print("Выбор по val:", selected, flush=True)

    # Сравниваем обе модели при одних и тех же порогах, включая исходный порог сайта.
    # Дополнительная проверка чувствительности, отдельно от выбора на val.
    peak = next(r["threshold"] for r in selected if r["epoch"] == 19 and r["rule"] == "max_f1")
    nearby = {round(peak + offset, 2) for offset in (-0.01, 0.01, 0.02)}
    thresholds = sorted({BASE, *(row["threshold"] for row in selected)} | {
        t for t in nearby if BASE <= t <= 0.99
    })
    summary, details = [], []
    for epoch, model in models.items():
        frames = predict_split(model, "test")
        for threshold in thresholds:
            row = measure(frames, epoch, threshold, details)
            summary.append(row)
            print("Тест:", row, flush=True)
    save_csv("test.csv", summary)
    save_csv("frames.csv", details)


if __name__ == "__main__":
    main()
