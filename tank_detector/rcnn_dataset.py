"""Подготовка кадров и рамок из разметки YOLO для Faster R-CNN."""

import random

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert
from torchvision.transforms.functional import hflip, to_tensor

from . import config


class YoloScreenshots(Dataset):
    """Ultralytics меняет кадр и рамку вместе. Переводим ответ в формат Faster R-CNN."""

    def __init__(self, dataset, batch):
        from ultralytics.cfg import get_cfg
        from ultralytics.data.dataset import YOLODataset

        settings = get_cfg(overrides={**config.YOLO_AUGMENTATION, "mosaic": config.YOLO_MOSAIC})
        self.samples = YOLODataset(
            img_path=str(dataset / "images" / "train"),
            data={"names": {0: "tank"}, "channels": 3},
            imgsz=config.YOLO_IMAGE_SIZE, batch_size=batch, augment=True, hyp=settings,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = sample["img"].float() / 255
        height, width = image.shape[-2:]
        # Из долей кадра в пиксели. После обрезки может не остаться ни одной рамки.
        boxes = box_convert(sample["bboxes"].reshape(-1, 4), "cxcywh", "xyxy")
        boxes *= boxes.new_tensor([width, height, width, height])
        labels = sample["cls"].flatten().long() + 1
        return image, {"boxes": boxes, "labels": labels}


def read_boxes(label_path, image_size, flip):
    """Переводит центр и размеры рамки в координаты двух углов в пикселях."""
    width, height = image_size
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        category, center_x, center_y, box_width, box_height = map(float, line.split())
        if category != 0:
            raise ValueError("Этот эксперимент рассчитан на один класс tank.")

        # У YOLO координаты от 0 до 1. При отражении слева направо 0.2 станет 0.8.
        if flip:
            center_x = 1 - center_x

        x1 = (center_x - box_width / 2) * width
        y1 = (center_y - box_height / 2) * height
        x2 = (center_x + box_width / 2) * width
        y2 = (center_y + box_height / 2) * height
        boxes.append([x1, y1, x2, y2])

    return boxes


class Screenshots(Dataset):
    """Каждый элемент выборки содержит изображение и правильный ответ для него."""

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

        # Только на обучении отражаем и кадр, и его разметку с вероятностью 50%.
        flip = self.augment and random.random() < 0.5
        if flip:
            image = hflip(image)

        label_path = self.labels / f"{path.stem}.txt"
        boxes = read_boxes(label_path, image.size, flip)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            # В Faster R-CNN класс 0 занят фоном, поэтому танку соответствует 1.
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return to_tensor(image), target


def collect_batch(items):
    # У кадров может быть разное число рамок. Оставляем разметку каждого отдельно.
    images = []
    targets = []
    for image, target in items:
        images.append(image)
        targets.append(target)
    return images, targets


def make_loader(dataset, split, batch, yolo_augment=False):
    if split == "train" and yolo_augment:
        samples = YoloScreenshots(dataset, batch)
    else:
        samples = Screenshots(dataset, split)
    return DataLoader(
        samples,
        batch_size=batch,
        shuffle=split == "train",
        collate_fn=collect_batch,
    )
