from pathlib import Path
from threading import Lock

from PIL.Image import Image

from .contracts import Detection


class ModelUnavailable(RuntimeError):
    pass


class Detector:
    """Хранит одну модель и функции для её загрузки и запуска."""

    def __init__(self, weights: Path, load_model, predict_boxes):
        self.weights = weights
        self.load_model = load_model
        self.predict_boxes = predict_boxes
        self.model = None
        self.lock = Lock()

    def predict(self, image: Image) -> list[Detection]:
        # Одну модель может использовать только один запрос за раз.
        with self.lock:
            # Читаем веса с диска только при первом запросе к этой модели.
            if self.model is None:
                if not self.weights.is_file():
                    raise ModelUnavailable("Веса выбранной модели отсутствуют.")
                self.model = self.load_model(self.weights)

            return self.predict_boxes(self.model, image)
