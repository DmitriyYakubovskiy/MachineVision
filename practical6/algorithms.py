"""Оптический поток в пикселях за кадр. Массивы изображений в порядке BGR."""
import cv2
import numpy as np


# Четыре прямых соседа весят по 2, четыре диагональных по 1.
kernel = np.array([[1, 2, 1],
                   [2, 0, 2],
                   [1, 2, 1]], dtype=np.float32) / 12


def gray(image):
    brightness = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return brightness.astype(np.float32) / 255


def derivatives(a, b):
    # Производные яркости около середины временного интервала.
    mid = (a + b) * 0.5
    ix = cv2.Sobel(mid, cv2.CV_32F, 1, 0, scale=1/8)
    iy = cv2.Sobel(mid, cv2.CV_32F, 0, 1, scale=1/8)
    it = b - a
    return ix, iy, it


def horn_schunck(ix, iy, it, u, v, weight, iterations):
    """Уточняем смещение по горизонтали (u) и вертикали (v)."""
    # Кадры уже совмещены с учётом начальных u и v. При старте с нуля offset = it.
    offset = it - ix * u - iy * v
    denom = weight + ix**2 + iy**2

    for _ in range(iterations):
        # 1. Как в среднем движутся восемь соседей?
        um = cv2.filter2D(u, -1, kernel)
        vm = cv2.filter2D(v, -1, kernel)

        # 2. Насколько это движение объясняет изменение яркости?
        residual = ix * um + iy * vm + offset
        error = residual / denom

        # 3. Исправляем обе компоненты. Чем больше λ, тем слабее поправка.
        u = um - ix * error
        v = vm - iy * error
    return u, v


def lucas_kanade(ix, iy, it, k):
    """Локальное решение методом наименьших квадратов сразу для всех окон."""
    def mean(product):
        return cv2.boxFilter(product, -1, (k, k))

    # В каждом окне решаем два уравнения для поправок du и dv.
    # a·du + b·dv = d
    # b·du + c·dv = e
    a = mean(ix * ix)
    b = mean(ix * iy)
    c = mean(iy * iy)
    d = -mean(ix * it)
    e = -mean(iy * it)
    det = a*c - b*b
    # Минимальное собственное число отсекает плоские области и одиночные края.
    eigen = (a + c - np.sqrt((a-c)**2 + 4*b*b)) * 0.5
    valid = (eigen > 1e-5) & (det > 0)
    du = np.divide(c*d - b*e, det, out=np.zeros_like(ix), where=valid)
    dv = np.divide(a*e - b*d, det, out=np.zeros_like(ix), where=valid)
    return du, dv


def pyramid(first, second, levels):
    """Готовим пары кадров от самого маленького размера до исходного."""
    pairs = [(gray(first), gray(second))]
    while len(pairs) < levels and min(pairs[-1][0].shape) >= 48:
        a, b = pairs[-1]
        pairs.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    pairs.reverse()
    return pairs


def flow(first, second, method, weight=0.003, k=15, iterations=20, levels=4):
    """Начинаем с нулевого движения и уточняем его на каждом масштабе."""
    if first.shape != second.shape or method not in ('HS', 'LK'):
        raise ValueError('Проверьте размер кадров и метод.')
    if weight <= 0 or k < 3 or k % 2 == 0:
        raise ValueError('Нужны λ > 0 и нечётное k от 3.')

    pairs = pyramid(first, second, levels)
    smallest = pairs[0][0]
    u = np.zeros_like(smallest)
    v = np.zeros_like(smallest)

    for a, b in pairs:
        h, w = a.shape
        if u.shape != a.shape:
            # Один пиксель на прошлом уровне соответствует двум на этом.
            u = 2 * cv2.resize(u, (w, h))
            v = 2 * cv2.resize(v, (w, h))
        y, x = np.indices(a.shape, dtype=np.float32)
        for _ in range(3):
            aligned = cv2.remap(b, x+u, y+v, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
            ix, iy, it = derivatives(a, aligned)
            if method == 'HS':
                u, v = horn_schunck(ix, iy, it, u, v, weight, iterations)
            else:
                du, dv = lucas_kanade(ix, iy, it, k)
                # Ограничиваем единичную поправку при большой невязке.
                scale = np.maximum(1, cv2.magnitude(du, dv) / 2)
                u = cv2.medianBlur(u + du/scale, 5)
                v = cv2.medianBlur(v + dv/scale, 5)
    return u, v


def sparse(frame, u, v, threshold, step, gain):
    """На регулярной сетке рисуем только заметные перемещения."""
    result = frame.copy()
    count = 0
    height, width = u.shape
    start = step // 2
    for y in range(start, height, step):
        for x in range(start, width, step):
            dx, dy = u[y, x], v[y, x]
            if np.hypot(dx, dy) <= threshold:
                continue
            end = (round(x + gain*dx), round(y + gain*dy))
            if end == (x, y):
                continue
            # Тёмная обводка и светлая стрелка видны и на кузове, и на дороге.
            cv2.arrowedLine(result, (x, y), end, (30, 25, 10), 3, cv2.LINE_AA, tipLength=0.28)
            cv2.arrowedLine(result, (x, y), end, (60, 255, 215), 1, cv2.LINE_AA, tipLength=0.28)
            count += 1
    return result, count


def dense(u, v, maximum):
    """Тон HSV задаёт направление, яркость пропорциональна модулю."""
    speed, angle = cv2.cartToPolar(u, v, angleInDegrees=True)
    height, width = u.shape
    hsv = np.empty((height, width, 3), dtype=np.uint8)
    hsv[..., 0] = (angle / 2) % 180  # Цвет передаёт направление.
    hsv[..., 1] = 235                # Насыщенность одинакова везде.
    hsv[..., 2] = np.clip(speed * (255 / maximum), 0, 255)  # Яркость передаёт скорость.
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
