"""Fine-tune YOLO11n on the prepared War Thunder dataset."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .config import DATASET, IMAGE_SIZE, ROOT, WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET / "data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--mosaic", type=float, default=1.0, help="Вероятность мозаики (от 0 до 1).")
    parser.add_argument("--device", help="Например, cpu или 0.")
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    parser.add_argument("--test", action="store_true", help="Оценить лучшую модель на test.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Датасет не найден. Запустите python -m tank_detector.dataset.")

    from ultralytics import YOLO

    model = YOLO(args.model, task="detect")
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        mosaic=args.mosaic,
        device=args.device,
        workers=0,
        project=str(ROOT / "runs" / "detect"),
        name="tiger",
    )
    best = Path(model.trainer.best)
    if args.test:
        YOLO(str(best)).val(
            data=str(args.data.resolve()), split="test", imgsz=args.imgsz,
            device=args.device, workers=0, project=str(ROOT / "runs" / "detect"), name="test",
        )

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        checkpoint = Path(temp) / output.name
        copyfile(best, checkpoint)
        checkpoint.replace(output)
    print(f"Веса для сервиса: {output}")


if __name__ == "__main__":
    main()
