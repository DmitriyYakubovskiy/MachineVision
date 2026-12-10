"""Convert the archive's COCO-style boxes to YOLO detection labels."""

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
    groups = defaultdict(list)
    for image in images:
        groups[image["scene_group_id"]].append(image)

    shuffled = sorted(groups)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 3:
        raise ValueError("Для разбиения нужны хотя бы три разные группы сцен.")

    splits = {"train": [], "val": [], "test": []}
    assigned = 0
    for name, fraction in (("train", 0.70), ("val", 0.85)):
        target = len(images) * fraction
        groups_to_keep = 2 if name == "train" else 1
        while len(shuffled) > groups_to_keep:
            next_size = len(groups[shuffled[-1]])
            if splits[name] and abs(assigned - target) <= abs(assigned + next_size - target):
                break
            splits[name].extend(groups[shuffled.pop()])
            assigned += next_size
    for group in shuffled:
        splits["test"].extend(groups[group])
    return splits


def yolo_label(annotation, image, class_index):
    x, y, width, height = annotation["bbox"]
    image_width, image_height = image["width"], image["height"]
    if not (0 <= x < x + width <= image_width and 0 <= y < y + height <= image_height):
        raise ValueError(f"Рамка выходит за границы кадра {image['id']}.")
    values = (
        (x + width / 2) / image_width,
        (y + height / 2) / image_height,
        width / image_width,
        height / image_height,
    )
    return f"{class_index} " + " ".join(f"{value:.8f}" for value in values)


def prepare_dataset(archive, output, seed):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Каталог уже существует: {output}. Укажите другой --output.")
    output.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive) as source, TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        data = json.loads(source.read("annotations/instances.json"))
        classes = {
            entry["id"]: index for index, entry in enumerate(data["categories"])
        }
        annotations = defaultdict(list)
        for box in data["annotations"]:
            annotations[box["image_id"]].append(box)

        splits = split_images(data["images"], seed)
        for split, images in splits.items():
            images_dir = staging / "images" / split
            labels_dir = staging / "labels" / split
            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            for image in images:
                # The archive member path is only used for reading.
                filename = f"{image['id']:08d}{Path(image['file_name']).suffix.lower()}"
                with source.open(image["file_name"]) as incoming:
                    with (images_dir / filename).open("wb") as saved:
                        copyfileobj(incoming, saved)
                labels = [
                    yolo_label(box, image, classes[box["category_id"]])
                    for box in annotations[image["id"]]
                ]
                (labels_dir / Path(filename).with_suffix(".txt")).write_text(
                    "".join(label + "\n" for label in labels), encoding="utf-8"
                )

        names = [entry["name"] for entry in data["categories"]]
        # JSON strings and arrays are valid YAML and handle spaces in Windows paths.
        (staging / "data.yaml").write_text(
            f"path: {json.dumps(output.as_posix(), ensure_ascii=False)}\n"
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
