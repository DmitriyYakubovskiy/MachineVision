from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Generic, TypeVar

from PIL.Image import Image

from .contracts import Detection

Model = TypeVar("Model")


class ModelUnavailable(RuntimeError):
    pass


class Detector(Generic[Model]):
    def __init__(
        self,
        weights: Path,
        load_model: Callable[[Path], Model],
        predict_boxes: Callable[[Model, Image], list[Detection]],
    ):
        self.weights = weights
        self.load_model = load_model
        self.predict_boxes = predict_boxes
        self.model: Model | None = None
        self.lock = Lock()

    def predict(self, image: Image) -> list[Detection]:
        with self.lock:
            if self.model is None:
                if not self.weights.is_file():
                    raise ModelUnavailable("Веса выбранной модели отсутствуют.")
                self.model = self.load_model(self.weights)
            return self.predict_boxes(self.model, image)
