"""KolobanovEye. Запуск обеих моделей на одном скриншоте без веб-сервера."""

import argparse
from pathlib import Path

from tank_detector import faster_rcnn, yolo
from tank_detector.config import DATASET, FASTER_RCNN_WEIGHTS, YOLO_WEIGHTS
from tank_detector.images import decode_screenshot

EXAMPLE = DATASET / "images" / "test" / "00000255.png"


def print_boxes(model_name, boxes):
    print(f"\n{model_name} — рамок: {len(boxes)}")
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy
        print(f"  ({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f}), уверенность {box.confidence:.2%}")


def main(path: Path):
    # Ставь точки остановки здесь и внутри обеих функций predict.
    data = path.read_bytes()
    image = decode_screenshot(data)
    print(f"KolobanovEye — {path.name} — {image.width} x {image.height} пикселей")

    yolo_model = yolo.load_model(YOLO_WEIGHTS)
    yolo_boxes = yolo.predict(yolo_model, image)
    print_boxes("YOLO11n", yolo_boxes)

    rcnn_model = faster_rcnn.load_model(FASTER_RCNN_WEIGHTS)
    rcnn_boxes = faster_rcnn.predict(rcnn_model, image)
    print_boxes("Faster R-CNN", rcnn_boxes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=EXAMPLE, help="Путь к скриншоту")
    args = parser.parse_args()
    try:
        main(args.image)
    except (OSError, ValueError) as error:
        parser.error(str(error))
