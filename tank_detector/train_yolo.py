"""Дообучение YOLO11n на скриншотах War Thunder."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from . import config

RUNS = config.ROOT / "runs" / "detect"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, default=config.DATASET / "data.yaml", help="Описание выборок")
    parser.add_argument("--model", default="yolo11n.pt", help="Исходные веса YOLO")
    parser.add_argument("--epochs", type=int, default=config.YOLO_EPOCHS, help="Число эпох")
    parser.add_argument("--batch", type=int, default=config.YOLO_BATCH_SIZE, help="Кадров в батче")
    parser.add_argument("--imgsz", type=int, default=config.YOLO_IMAGE_SIZE, help="Размер входа")
    parser.add_argument("--mosaic", type=float, default=config.YOLO_MOSAIC, help="Вероятность мозаики")
    parser.add_argument("--device", default="cpu", help="Устройство, например cpu или 0")
    parser.add_argument("--output", type=Path, default=config.YOLO_OUTPUT, help="Куда сохранить веса")
    parser.add_argument("--test", action="store_true", help="Оценить лучшую модель на test.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Датасет не найден. Запустите python -m tank_detector.dataset.")

    return args


def save_weights(best, output):
    # Заменяем файл лишь после того, как копия полностью записана.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        checkpoint = Path(temp) / output.name
        copyfile(best, checkpoint)
        checkpoint.replace(output)


def main():
    args = parse_args()
    from ultralytics import YOLO

    # Ultralytics сама читает разметку и выполняет цикл обучения по эпохам.
    data = str(args.data.resolve())
    model = YOLO(args.model, task="detect")
    model.train(
        data=data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        mosaic=args.mosaic,
        **config.YOLO_AUGMENTATION,
        device=args.device,
        workers=0,
        project=str(RUNS),
        name="tiger",
    )

    # Лучшая эпоха на val может отличаться от последней.
    best = Path(model.trainer.best)
    if args.test:
        best_model = YOLO(str(best))
        best_model.val(
            data=data,
            split="test",
            imgsz=args.imgsz,
            device=args.device,
            workers=0,
            project=str(RUNS),
            name="test",
        )

    save_weights(best, args.output.resolve())
    print(f"Лучшие веса эксперимента: {args.output}")
    print(f"Веса последней эпохи: {model.trainer.last}")


if __name__ == "__main__":
    main()
