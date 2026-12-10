"""Compare learning rates using validation AP and evaluate the winner on test."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou
from torchvision.transforms.functional import hflip, to_tensor
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

from .config import DATASET, ROOT
from .faster_rcnn import build_model, load_model

OUTPUT = ROOT / "weights" / "faster_rcnn.pt"


class Screenshots(Dataset):
    def __init__(self, dataset, split):
        self.images = sorted((dataset / "images" / split).glob("*.png"))
        self.labels = dataset / "labels" / split
        self.augment = split == "train"
        if not self.images:
            raise ValueError(f"В выборке {split} нет кадров.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        boxes = []
        width, height = image.size
        flip = self.augment and random.random() < 0.5
        for line in (self.labels / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines():
            category, x, y, w, h = map(float, line.split())
            if category != 0:
                raise ValueError("Этот эксперимент рассчитан на один класс tank.")
            if flip:
                x = 1 - x
            boxes.append([(x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return to_tensor(hflip(image) if flip else image), target


def make_loader(dataset, split, batch):
    return DataLoader(Screenshots(dataset, split), batch_size=batch,
                      shuffle=split == "train", collate_fn=lambda items: tuple(zip(*items)))


@torch.inference_mode()
def evaluate(model, loader, matcher):
    model.eval()
    stats = []
    for images, targets in loader:
        for output, target in zip(model(list(images)), targets):
            matches = matcher.match_predictions(
                output["labels"], target["labels"], box_iou(target["boxes"], output["boxes"]),
            )
            stats.append((matches.numpy(), output["scores"].numpy(),
                          output["labels"].numpy(), target["labels"].numpy()))
    ap = ap_per_class(*(np.concatenate(column) for column in zip(*stats)))[5]
    return {"AP50": float(ap[:, 0].mean()), "AP75": float(ap[:, 5].mean()),
            "AP50-95": float(ap.mean())}


def save_weights(model, path):
    # Store only parameters, at half precision to keep the deployable file compact.
    state = {name: value.half() if value.is_floating_point() else value
             for name, value in model.state_dict().items()}
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--pretrained", type=Path, default=ROOT / "weights" / "fasterrcnn_coco.pth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, nargs="+", default=[0.0003, 0.001])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=ROOT / "experiments" / "faster_rcnn.json")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or min(args.lr) <= 0:
        parser.error("Укажите положительные epochs, batch и lr.")
    if not args.pretrained.is_file():
        parser.error(f"Предобученные веса не найдены: {args.pretrained}")

    torch.set_num_threads(4)
    train = make_loader(args.dataset, "train", args.batch)
    validation = make_loader(args.dataset, "val", args.batch)
    test = make_loader(args.dataset, "test", args.batch)
    matcher = DetectionValidator(save_dir=ROOT / "runs" / "detect" / "faster_rcnn")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    trials = []
    best = None
    with TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / "best.pt"
        for lr in args.lr:
            torch.manual_seed(42)
            random.seed(42)
            model = build_model(args.pretrained)
            model.backbone.requires_grad_(False)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
            for epoch in range(1, args.epochs + 1):
                model.train()
                model.backbone.eval()
                for images, targets in train:
                    optimizer.zero_grad()
                    losses = model(list(images), list(targets))
                    sum(losses.values()).backward()
                    optimizer.step()

                metrics = evaluate(model, validation, matcher)
                trial = {"lr": lr, "epoch": epoch, **metrics}
                trials.append(trial)
                print("Validation:", trial, flush=True)
                if best is None or trial["AP50-95"] > best["AP50-95"]:
                    best = trial
                    save_weights(model, checkpoint)

        test_metrics = evaluate(load_model(checkpoint), test, matcher)
        checkpoint.replace(args.output)
    report = {"backbone": "MobileNetV3 Large 320 FPN", "best_by": "validation AP50-95",
              "train_frames": len(train.dataset), "val_frames": len(validation.dataset),
              "test_frames": len(test.dataset), "batch_size": args.batch, "seed": 42,
              "trials": trials, "best": best, "test": test_metrics}
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Test:", test_metrics)


if __name__ == "__main__":
    main()
