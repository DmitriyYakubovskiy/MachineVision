# Детектор Tiger H1

Учебный веб-сервис для War Thunder. Загрузите скриншот, выберите **YOLO11n** или **Faster R-CNN** и получите рамки поверх изображения. Обе модели обучены искать Tiger H1.

## Модули

| Модуль | Что делает |
|---|---|
| `config.py` | Хранит общие пути и ограничения. |
| `dataset.py` | Читает ZIP, переводит рамки из JSON в формат YOLO и создаёт train, val и test. |
| `train.py` | Дообучает YOLO11n и сохраняет лучшие веса эксперимента. |
| `faster_rcnn.py` | Создаёт Faster R-CNN с MobileNetV3 и выполняет предсказание. |
| `train_faster_rcnn.py` | Сравнивает скорости обучения Faster R-CNN и сохраняет победителя по валидации. |
| `images.py` | Проверяет формат и размер скриншота, приводит его к RGB. |
| `detector.py` | Загружает и хранит модель по одному правилу для обоих режимов. |
| `yolo.py` | Загружает YOLO11n и приводит её предсказания к общему формату. |
| `contracts.py` | Описывает общий формат рамки и ответа веб-API. |
| `web.py` | Отдаёт страницу и принимает скриншот через HTTP. |
| `static/` | Показывает загруженный файл и рисует предсказанные рамки. |

## Локальный запуск в PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn tank_detector.web:app --host 127.0.0.1 --port 8765
```

Откройте [локальную страницу](http://127.0.0.1:8765), выберите модель и загрузите PNG, JPEG или WebP до 10 МБ. Сервис обрабатывает снимок в памяти. Готовые веса находятся в `weights/yolo25.pt` и `weights/faster_rcnn.pt`.

## Развёртывание в Docker

```sh
docker build -t machinevision .
docker run --rm -p 127.0.0.1:8001:8000 machinevision
```

Сервис доступен на [localhost:8001](http://127.0.0.1:8001). В пробросе `127.0.0.1:8001:8000` порт `8001` открывается на компьютере, а `8000` слушает приложение внутри контейнера. Если `8001` занят, поменяйте только порт компьютера. Для хостинга с переменной окружения `PORT` контейнер слушает указанный порт. Dockerfile устанавливает PyTorch для CPU и упаковывает оба файла весов и интерфейс. Проверка состояния контейнера использует `GET /api/status`.

Для загрузки проекта на GitHub добавьте код, Dockerfile, оба файла весов и каталог [experiments](experiments/). Правила `.gitignore` исключают исходный архив, распакованный датасет и промежуточные веса в `runs/`. Для сборки контейнера достаточно файлов репозитория.

## Данные и проверка

Конвертер читает рамки из `annotations/instances.json` в архиве `1tank1map400photos.zip`. Кадры одного `scene_group_id` остаются вместе. Получается 278 тренировочных, 60 валидационных и 62 тестовых кадра. Все кадры с одной карты и содержат Tiger H1.

Обе модели проверили на тех же 62 тестовых кадрах. Для оценки использовали реализацию AP из Ultralytics.

| Модель | Чекпойнт | AP50 | AP75 | AP50–95 |
|---|---|---:|---:|---:|
| YOLO11n | 25-я эпоха | 89,2% | 70,0% | 56,9% |
| Faster R-CNN MobileNetV3 | 5-я эпоха, `lr=0,0003` | 74,3% | 40,8% | 39,1% |

Все измерения YOLO сохранены в [experiments/yolo.csv](experiments/yolo.csv). Таблица включает отдельные прогоны на 6 и 15 эпох, чекпойнты одного прогона на 25 эпох и последующее дообучение с 25-й до 50-й эпохи.

Замеры Faster R-CNN сохранены в [experiments/faster_rcnn.json](experiments/faster_rcnn.json). Для AdamW проверили две скорости обучения по пять эпох с замороженными слоями MobileNetV3/FPN. По AP50–95 на валидации победил `lr=0,0003` (27,6% против 26,2% у `lr=0,001`). В тест вошёл чекпойнт победителя.

## Повторное обучение

Поместите ZIP в корень проекта. Первый запуск `tank_detector.dataset` создаст каталог `dataset/`. Для другого разбиения укажите `--output`.

```powershell
.\.venv\Scripts\python.exe -m tank_detector.dataset
.\.venv\Scripts\python.exe -m tank_detector.train --epochs 25 --imgsz 416 --mosaic 0 --device cpu --test
```

Скрипт YOLO по умолчанию сохраняет лучший по валидации чекпойнт в `weights/best.pt` и оставляет веса последней эпохи в `runs/detect/`. Поставляемая модель — последняя эпоха прогона с `mosaic=0`. Для второго режима загрузите [исходные веса TorchVision](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth) и сохраните их в `weights/fasterrcnn_coco.pth`.

```powershell
.\.venv\Scripts\python.exe -m tank_detector.train_faster_rcnn --lr 0.0003 0.001 --epochs 5 --output weights/faster_rcnn_experiment.pt --report experiments/faster_rcnn_experiment.json
```

## HTTP API

- `GET /api/status` возвращает доступность обоих файлов весов.
- `POST /api/detect?model=yolo` или `POST /api/detect?model=faster-rcnn` принимает бинарное содержимое изображения. По умолчанию используется YOLO. Ответ содержит модель, размер кадра и список `boxes`. Каждая рамка содержит `xyxy` в пикселях исходного кадра и `confidence` от 0 до 1. При отсутствии весов сервис возвращает HTTP 503.

Оба модуля инференса предоставляют `load_model(weights)` и `predict(model, image)`. Предсказание возвращает `list[Detection]`, а FastAPI публикует схему общего ответа `DetectionResponse` в `/docs`.
