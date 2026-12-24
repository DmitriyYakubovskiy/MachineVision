"""KolobanovEye. Проверка готовых моделей при пороге веб-приложения."""

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from . import faster_rcnn, yolo
from .config import DATASET, FASTER_RCNN_WEIGHTS, ROOT, YOLO_WEIGHTS
from .images import decode_screenshot
from .rcnn_dataset import read_boxes

OUTPUT = ROOT / "experiments" / "site"
IOU_THRESHOLD = 0.5


def read_frame(path: Path):
    image = decode_screenshot(path.read_bytes())
    label = DATASET / "labels" / "test" / path.with_suffix(".txt").name
    boxes = read_boxes(label, image.size, flip=False)
    if len(boxes) != 1:
        raise ValueError(f"Для проверки нужен один размеченный танк на кадре {path.name}.")
    return image, boxes[0]


def background(image, box):
    """Берём самую большую область за пределами рамки с запасом 32 пикселя."""
    w, h = image.size
    x1, y1, x2, y2 = map(round, box)
    regions = [
        (0, 0, x1 - 32, h), (x2 + 32, 0, w, h),
        (0, 0, w, y1 - 32), (0, y2 + 32, w, h),
    ]
    largest = max(regions, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    return image.crop(largest)


def scenarios(paths):
    for path in paths:
        image, box = read_frame(path)
        w, h = image.size
        x1, y1, x2, y2 = box
        yield "original", path.stem, image, [box]
        yield "mirror", path.stem, ImageOps.mirror(image), [[w - x2, y1, w - x1, y2]]
        yield "dark", path.stem, ImageEnhance.Brightness(image).enhance(0.45), [box]
        yield "blur", path.stem, image.filter(ImageFilter.GaussianBlur(radius=3)), [box]
        small = image.resize((w // 4, h // 4), Image.Resampling.BILINEAR)
        yield "lowres", path.stem, small.resize((w, h), Image.Resampling.BILINEAR), [box]
        yield "background", path.stem, background(image, box), []

    # В каждой вертикальной паре два исходных кадра без растяжения.
    for top, bottom in zip(paths[::2], paths[1::2]):
        first, box = read_frame(top)
        second, other_box = read_frame(bottom)
        w, h = first.size
        pair = Image.new("RGB", (w, 2 * h))
        pair.paste(first)
        pair.paste(second, (0, h))
        x1, y1, x2, y2 = other_box
        yield "pair", top.stem + "_" + bottom.stem, pair, [box, [x1, y1 + h, x2, y2 + h]]


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def compare(boxes, targets):
    # Каждая эталонная рамка может засчитываться только один раз.
    remaining = targets.copy()
    matches = 0
    for detection in sorted(boxes, key=lambda d: d.confidence, reverse=True):
        if not remaining:
            break
        best = max(remaining, key=lambda target: iou(detection.xyxy, target))
        if iou(detection.xyxy, best) >= IOU_THRESHOLD:
            matches += 1
            remaining.remove(best)
    return matches, len(boxes) - matches, len(remaining)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcnn", type=Path, default=FASTER_RCNN_WEIGHTS, help="Веса Faster R-CNN")
    parser.add_argument("--confidence", type=float, help="Единый порог для повторения старых экспериментов")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Каталог с результатами")
    args = parser.parse_args()
    if args.confidence is not None and not 0 < args.confidence <= 1:
        parser.error("Порог должен быть больше 0 и не больше 1.")
    torch.set_num_threads(4)
    paths = sorted((DATASET / "images" / "test").glob("*.png"))
    if not paths:
        raise FileNotFoundError("Нет изображений в dataset/images/test.")
    models = {
        "yolo": (yolo.load_model(YOLO_WEIGHTS), yolo.predict),
        "faster-rcnn": (faster_rcnn.load_model(args.rcnn), faster_rcnn.predict),
    }
    totals = {}
    frames = []
    for case, name, image, targets in scenarios(paths):
        for model_name, (model, predict) in models.items():
            if args.confidence is None:
                boxes = predict(model, image)
            else:
                boxes = predict(model, image, threshold=args.confidence)
            tp, fp, fn = compare(boxes, targets)
            frames.append({
                "case": case, "frame": name, "model": model_name, "size": image.size,
                "targets": targets, "boxes": [b.model_dump() for b in boxes],
                "tp": tp, "fp": fp, "fn": fn,
            })
            stats = totals.setdefault((case, model_name), {
                "case": case, "model": model_name, "images": 0, "objects": 0,
                "tp": 0, "fp": 0, "fn": 0, "all_found": 0, "exact": 0,
            })
            stats["images"] += 1
            stats["objects"] += len(targets)
            stats["tp"] += tp
            stats["fp"] += fp
            stats["fn"] += fn
            stats["all_found"] += int(bool(targets) and fn == 0)
            stats["exact"] += int(fp == 0 and fn == 0)

    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "predictions.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=next(iter(totals.values())).keys())
        writer.writeheader()
        writer.writerows(totals.values())
    print((args.output / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
