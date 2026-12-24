import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL.Image import Image
from starlette.concurrency import run_in_threadpool

from . import faster_rcnn, yolo
from .config import (
    FASTER_RCNN_CONFIDENCE, FASTER_RCNN_WEIGHTS, MAX_UPLOAD_BYTES,
    YOLO_CONFIDENCE, YOLO_WEIGHTS,
)
from .contracts import Detection, DetectionResponse, ModelName
from .detector import Detector, ModelUnavailable
from .images import decode_screenshot

STATIC = Path(__file__).with_name("static")
app = FastAPI(
    title="KolobanovEye",
    description="Программа для детекции танков на изображениях из War Thunder.",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
logger = logging.getLogger(__name__)

# Для каждого режима указываем файл весов и две функции из модуля модели.
detectors = {
    "yolo": Detector(YOLO_WEIGHTS, yolo.load_model, yolo.predict),
    "faster-rcnn": Detector(FASTER_RCNN_WEIGHTS, faster_rcnn.load_model, faster_rcnn.predict),
}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    models = {}
    for name, detector in detectors.items():
        models[name] = detector.weights.is_file()
    return {
        "weights_available": models["yolo"],
        "models": models,
        "thresholds": {"yolo": YOLO_CONFIDENCE, "faster-rcnn": FASTER_RCNN_CONFIDENCE},
    }


@app.post("/api/detect")
async def detect(request: Request, model: ModelName = "yolo") -> DetectionResponse:
    data = await read_screenshot(request)
    image = await prepare_image(data)

    # FastAPI берёт имя модели из адреса запроса, например /api/detect?model=yolo.
    detector = detectors[model]
    boxes = await run_detection(detector, image)

    return DetectionResponse(
        width=image.width,
        height=image.height,
        boxes=boxes,
        model=model,
    )


async def read_screenshot(request: Request) -> bytearray:
    """Собираем файл по частям, чтобы сразу остановить слишком большую загрузку."""
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Размер файла превышает 10 МБ.")
        data.extend(chunk)

    if not data:
        raise HTTPException(400, "Загрузите скриншот.")
    return data


async def prepare_image(data: bytearray) -> Image:
    # Декодирование и распознавание выполняем в рабочих потоках.
    # В это время FastAPI может принимать другие запросы.
    try:
        return await run_in_threadpool(decode_screenshot, data)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


async def run_detection(detector: Detector, image: Image) -> list[Detection]:
    try:
        return await run_in_threadpool(detector.predict, image)
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except Exception as error:
        logger.exception("Ошибка модели %s", detector.weights.name)
        raise HTTPException(500, "Ошибка при запуске модели. Подробности в консоли.") from error
