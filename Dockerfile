FROM python:3.11-slim-bookworm AS dependencies

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
    && pip install --no-cache-dir -r requirements.txt

FROM dependencies

LABEL org.opencontainers.image.title="KolobanovEye"

RUN useradd --create-home --uid 10001 app
COPY tank_detector/ ./tank_detector/
COPY weights/yolo25.pt weights/faster_rcnn_flip_best.pt ./weights/
USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import json, os, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/api/status', timeout=3); assert all(json.load(r)['models'].values())"

CMD ["sh", "-c", "exec uvicorn tank_detector.web:app --host 0.0.0.0 --port \"$PORT\""]
