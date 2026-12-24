"""Подготовка выборок и перевод рамок из исходного ZIP в формат YOLO."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .config import ARCHIVE, DATASET


def split_images(images, seed):
    # Кадры одной сцены похожи. Оставляем их в одной выборке.
    groups = defaultdict(list)
    for image in images:
        groups[image["scene_group_id"]].append(image)

    shuffled = sorted(groups)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 3:
        raise ValueError("Для разбиения нужны хотя бы три разные группы сцен.")

    splits = {"train": [], "val": [], "test": []}
    assigned = 0
    # Набираем около 70% кадров в train, затем доводим train + val до 85%.
    # Из-за разного размера групп точные доли могут немного отличаться.
    for name, fraction in (("train", 0.70), ("val", 0.85)):
        target = len(images) * fraction
        groups_to_keep = 2 if name == "train" else 1
        while len(shuffled) > groups_to_keep:
            next_size = len(groups[shuffled[-1]])
            distance_now = abs(assigned - target)
            distance_with_group = abs(assigned + next_size - target)
            if splits[name] and distance_now <= distance_with_group:
                break
            splits[name].extend(groups[shuffled.pop()])
            assigned += next_size
    for group in shuffled:
        splits["test"].extend(groups[group])
    return splits


def yolo_label(annotation, image, class_index):
    # В архиве x и y обозначают левый верхний угол рамки в пикселях.
    x, y, width, height = annotation["bbox"]
    image_width, image_height = image["width"], image["height"]
    if not (0 <= x < x + width <= image_width and 0 <= y < y + height <= image_height):
        raise ValueError(f"Рамка выходит за границы кадра {image['id']}.")

    # YOLO ждёт центр и размеры рамки в долях от ширины и высоты кадра.
    center_x = (x + width / 2) / image_width
    center_y = (y + height / 2) / image_height
    box_width = width / image_width
    box_height = height / image_height
    return f"{class_index} {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"


def save_split(source, staging, split, images, annotations, classes):
    """Записывает пары файлов с одинаковым номером, например 00000255.png и 00000255.txt."""
    images_dir = staging / "images" / split
    labels_dir = staging / "labels" / split
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    for image in images:
        number = f"{image['id']:08d}"
        extension = Path(image["file_name"]).suffix.lower()
        image_path = images_dir / f"{number}{extension}"
        with source.open(image["file_name"]) as incoming, image_path.open("wb") as saved:
            copyfileobj(incoming, saved)

        label_path = labels_dir / f"{number}.txt"
        with label_path.open("w", encoding="utf-8") as labels:
            for box in annotations[image["id"]]:
                class_index = classes[box["category_id"]]
                labels.write(yolo_label(box, image, class_index) + "\n")


def prepare_dataset(archive, output, seed):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Каталог уже существует: {output}. Укажите другой --output.")
    output.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive) as source, TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        data = json.loads(source.read("annotations/instances.json"))
        # Номера классов в YOLO начинаются с нуля.
        classes = {}
        for index, entry in enumerate(data["categories"]):
            classes[entry["id"]] = index

        annotations = defaultdict(list)
        for box in data["annotations"]:
            annotations[box["image_id"]].append(box)

        splits = split_images(data["images"], seed)
        for split, images in splits.items():
            save_split(source, staging, split, images, annotations, classes)

        names = [entry["name"] for entry in data["categories"]]
        # Ultralytics ищет выборки относительно каталога data.yaml.
        (staging / "data.yaml").write_text(
            "train: images/train\nval: images/val\ntest: images/test\n"
            f"names: {json.dumps(names, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        staging.rename(output)
    return {name: len(images) for name, images in splits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = prepare_dataset(args.archive, args.output, args.seed)
    print(f"{args.output.resolve() / 'data.yaml'} — {counts}")


if __name__ == "__main__":
    main()
