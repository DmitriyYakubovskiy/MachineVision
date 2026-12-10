from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import open as open_image

from .config import MAX_IMAGE_PIXELS


def decode_screenshot(data):
    try:
        # Ultralytics replaces Image.open on import with a decoder that also tries HEIF.
        with open_image(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Изображение слишком большое. Максимум — 20 мегапикселей.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Загрузите один скриншот без анимации.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Не удалось прочитать изображение. Загрузите PNG, JPEG или WebP.") from error
