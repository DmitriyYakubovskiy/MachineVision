"""Shared result for all detectors and for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field

ModelName = Literal["yolo", "faster-rcnn"]


class Detection(BaseModel):
    xyxy: tuple[float, float, float, float] = Field(
        description="Координаты x1, y1, x2, y2 в пикселях исходного кадра."
    )
    confidence: float = Field(ge=0.0, le=1.0)


class DetectionResponse(BaseModel):
    width: int
    height: int
    boxes: list[Detection]
    model: ModelName
