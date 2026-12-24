"""Общий формат результата для обеих моделей и веб-приложения."""

from typing import Literal

from pydantic import BaseModel, Field

ModelName = Literal["yolo", "faster-rcnn"]


# Одна рамка и уверенность модели в том, что внутри есть танк.
class Detection(BaseModel):
    xyxy: tuple[float, float, float, float] = Field(
        description="Координаты x1, y1, x2, y2 в пикселях исходного кадра."
    )
    confidence: float = Field(ge=0.0, le=1.0)


# Результат обработки одного скриншота.
class DetectionResponse(BaseModel):
    width: int
    height: int
    boxes: list[Detection]
    model: ModelName
