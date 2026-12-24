from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "1tank1map400photos.zip"
DATASET = ROOT / "dataset"
WEIGHTS_DIR = ROOT / "weights"

# Готовые модели для веб-приложения и demo.py.
YOLO_WEIGHTS = WEIGHTS_DIR / "yolo25.pt"
FASTER_RCNN_WEIGHTS = WEIGHTS_DIR / "faster_rcnn_flip_best.pt"  # 19-я эпоха
# Максимум F1 на 60 кадрах валидации. См. эксперименты в thresholds/site_selected.csv.
YOLO_CONFIDENCE = 0.33
FASTER_RCNN_CONFIDENCE = 0.51

# Обучение YOLO. Результат нового запуска сохраняем отдельно от готовой модели.
YOLO_EPOCHS = 25
YOLO_IMAGE_SIZE = 416
YOLO_BATCH_SIZE = 8
YOLO_MOSAIC = 0.0
# Параметры из runs/detect/tiger_25_epochs/args.yaml для обеих моделей.
YOLO_AUGMENTATION = {
    "fliplr": 0.5, "flipud": 0.0,
    "translate": 0.1, "scale": 0.5,
    "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
    "degrees": 0.0, "shear": 0.0, "perspective": 0.0,
    "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0,
}
YOLO_OUTPUT = WEIGHTS_DIR / "yolo_experiment.pt"

# Обучение Faster R-CNN.
RCNN_EPOCHS = 5
RCNN_BATCH_SIZE = 4
RCNN_LEARNING_RATE = 0.0003
RCNN_PRETRAINED = WEIGHTS_DIR / "fasterrcnn_coco.pth"
RCNN_OUTPUT = WEIGHTS_DIR / "faster_rcnn_experiment.pt"
RCNN_REPORT = ROOT / "experiments" / "faster_rcnn_experiment.json"

# Ограничения на размер файла и количество пикселей после декодирования.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
