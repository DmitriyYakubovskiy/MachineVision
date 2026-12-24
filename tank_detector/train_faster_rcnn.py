"""Обучение Faster R-CNN и выбор лучших весов по AP50–95 на валидации."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import config
from .faster_rcnn import build_model, load_model
from .metrics import evaluate
from .rcnn_dataset import make_loader

SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET, help="Каталог с выборками")
    parser.add_argument("--pretrained", type=Path, default=config.RCNN_PRETRAINED, help="Веса COCO")
    parser.add_argument("--epochs", type=int, default=config.RCNN_EPOCHS, help="Число эпох")
    parser.add_argument("--batch", type=int, default=config.RCNN_BATCH_SIZE, help="Кадров в батче")
    parser.add_argument("--yolo-augment", action="store_true", help="Аугментации как у YOLO11n")
    parser.add_argument("--last", action="store_true", help="Сохранить и проверить именно последнюю эпоху")
    parser.add_argument(
        "--lr", type=float, nargs="+", default=[config.RCNN_LEARNING_RATE],
        help="Одна или несколько скоростей обучения",
    )
    parser.add_argument("--output", type=Path, default=config.RCNN_OUTPUT, help="Куда сохранить веса")
    parser.add_argument("--report", type=Path, default=config.RCNN_REPORT, help="Куда записать замеры")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or min(args.lr) <= 0:
        parser.error("Укажите положительные epochs, batch и lr.")
    if args.last and len(args.lr) != 1:
        parser.error("Для --last укажите одну скорость обучения.")
    if not args.pretrained.is_file():
        parser.error(f"Предобученные веса не найдены: {args.pretrained}")
    return args


def train_one_epoch(model, train_loader, optimizer):
    """Один проход по всем обучающим кадрам."""
    model.train()
    # Сохраняем статистики слоёв нормализации в замороженной части сети.
    model.backbone.eval()

    seen = 0
    for images, targets in train_loader:
        seen += len(images)
        optimizer.zero_grad()

        # Модель сравнивает предсказания с разметкой и возвращает несколько ошибок.
        losses = model(images, targets)
        total_loss = sum(losses.values())

        # Вычисляем градиенты и обновляем обучаемые параметры.
        total_loss.backward()
        optimizer.step()
    return seen


def save_weights(model, path):
    # Для компактного файла сохраняем вещественные параметры с точностью float16.
    state = model.state_dict()
    for name, value in state.items():
        if value.is_floating_point():
            state[name] = value.half()
    torch.save(state, path)


def train(args, train_loader, val_loader, checkpoint):
    trials = []
    best = None
    for lr in args.lr:
        # Каждый эксперимент начинаем с одинаковых весов и порядка кадров.
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)
        model = build_model(args.pretrained)
        model.backbone.requires_grad_(False)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=lr)

        seen = 0
        for epoch in range(1, args.epochs + 1):
            seen += train_one_epoch(model, train_loader, optimizer)
            metrics = evaluate(model, val_loader)
            trial = {"lr": lr, "epoch": epoch, "train_views": seen, **metrics}
            trials.append(trial)
            print("Валидация:", trial, flush=True)

            if best is None or trial["AP50-95"] > best["AP50-95"]:
                best = trial
                if not args.last:
                    save_weights(model, checkpoint)
        if args.last:
            save_weights(model, checkpoint)

    return trials, best


def main():
    args = parse_args()
    torch.set_num_threads(4)
    train_loader = make_loader(args.dataset, "train", args.batch, args.yolo_augment)
    val_loader = make_loader(args.dataset, "val", args.batch)
    test_loader = make_loader(args.dataset, "test", args.batch)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / "selected.pt"
        trials, best = train(args, train_loader, val_loader, checkpoint)

        # Тестируем только выбранный вариант, без подбора по тесту.
        selected = trials[-1] if args.last else best
        test_metrics = evaluate(load_model(checkpoint), test_loader)
        checkpoint.replace(args.output)

    report = {
        "backbone": "MobileNetV3 Large 320 FPN",
        "best_by": "validation AP50-95",
        "selection": "last" if args.last else "best",
        "selected": selected,
        "augmentation": (
            {**config.YOLO_AUGMENTATION, "mosaic": config.YOLO_MOSAIC, "imgsz": config.YOLO_IMAGE_SIZE}
            if args.yolo_augment else {"fliplr": 0.5}
        ),
        "train_frames": len(train_loader.dataset),
        "val_frames": len(val_loader.dataset),
        "test_frames": len(test_loader.dataset),
        "batch_size": args.batch,
        "seed": SEED,
        "trials": trials,
        "best": best,
        "test": test_metrics,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Тест:", test_metrics)
    print(f"Сохранённые веса: {args.output}")
    print(f"Замеры: {args.report}")


if __name__ == "__main__":
    main()
