import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import faster_rcnn, yolo
from .config import FASTER_RCNN_WEIGHTS, MAX_UPLOAD_BYTES, YOLO_WEIGHTS
from .contracts import DetectionResponse, ModelName
from .detector import Detector, ModelUnavailable
from .images import decode_screenshot

STATIC = Path(__file__).with_name("static")
app = FastAPI(title="Детектор танков")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
detectors = {
    "yolo": Detector(YOLO_WEIGHTS, yolo.load_model, yolo.predict),
    "faster-rcnn": Detector(FASTER_RCNN_WEIGHTS, faster_rcnn.load_model, faster_rcnn.predict),
}
logger = logging.getLogger(__name__)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    models = {name: detector.weights.is_file() for name, detector in detectors.items()}
    return {"weights_available": models["yolo"], "models": models}


@app.post("/api/detect")
async def detect(request: Request, model: ModelName = "yolo") -> DetectionResponse:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Размер файла превышает 10 МБ.")
        data.extend(chunk)
    if not data:
        raise HTTPException(400, "Загрузите скриншот.")

    try:
        image = await run_in_threadpool(decode_screenshot, data)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    try:
        boxes = await run_in_threadpool(detectors[model].predict, image)
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except Exception as error:
        logger.exception("Ошибка модели %s", model)
        raise HTTPException(500, "Ошибка при запуске модели. Подробности в консоли.") from error
    return DetectionResponse(width=image.width, height=image.height, boxes=boxes, model=model)
