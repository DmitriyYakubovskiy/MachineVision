from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "1tank1map400photos.zip"
DATASET = ROOT / "dataset"
WEIGHTS = ROOT / "weights" / "best.pt"
YOLO_WEIGHTS = ROOT / "weights" / "yolo25.pt"
FASTER_RCNN_WEIGHTS = ROOT / "weights" / "faster_rcnn.pt"
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
