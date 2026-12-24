"""Оптический поток в пикселях за кадр. Массивы изображений в порядке BGR."""
import cv2
import numpy as np


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def derivatives(a, b):
    # Производные яркости около середины временного интервала.
    mid = (a + b) * 0.5
    ix = cv2.Sobel(mid, cv2.CV_32F, 1, 0, scale=1/8)
    iy = cv2.Sobel(mid, cv2.CV_32F, 0, 1, scale=1/8)
    return ix, iy, b - a


def horn_schunck(ix, iy, it, u, v, weight, iterations):
    """Минимизация квадрата невязки и штрафа λ за неоднородность поля."""
    # Линеаризация относительно текущего смещения после совмещения кадров.
    offset = it - ix*u - iy*v
    denom = weight + ix*ix + iy*iy
    kernel = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]], np.float32) / 12
    for _ in range(iterations):
        um = cv2.filter2D(u, -1, kernel)
        vm = cv2.filter2D(v, -1, kernel)
        error = (ix*um + iy*vm + offset) / denom
        u = um - ix*error
        v = vm - iy*error
    return u, v


def lucas_kanade(ix, iy, it, k):
    """Локальное решение методом наименьших квадратов сразу для всех окон."""
    def mean(product):
        return cv2.boxFilter(product, -1, (k, k))

    a, b, c = mean(ix*ix), mean(ix*iy), mean(iy*iy)
    d, e = -mean(ix*it), -mean(iy*it)
    det = a*c - b*b
    # Минимальное собственное число отсекает плоские области и одиночные края.
    eigen = (a + c - np.sqrt((a-c)**2 + 4*b*b)) * 0.5
    valid = (eigen > 1e-5) & (det > 0)
    du = np.divide(c*d - b*e, det, out=np.zeros_like(ix), where=valid)
    dv = np.divide(a*e - b*d, det, out=np.zeros_like(ix), where=valid)
    return du, dv


def flow(first, second, method, weight=0.003, k=15, iterations=20, levels=4):
    """От грубой оценки к точной. На каждом уровне три уточнения."""
    if first.shape != second.shape or method not in ('HS', 'LK'):
        raise ValueError('Проверьте размер кадров и метод.')
    if weight <= 0 or k < 3 or k % 2 == 0:
        raise ValueError('Нужны λ > 0 и нечётное k от 3.')
    pairs = [(gray(first), gray(second))]
    while len(pairs) < levels and min(pairs[-1][0].shape) >= 48:
        a, b = pairs[-1]
        pairs.append((cv2.pyrDown(a), cv2.pyrDown(b)))

    u = v = None
    for a, b in reversed(pairs):
        h, w = a.shape
        if u is None:
            u, v = np.zeros_like(a), np.zeros_like(a)
        else:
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
    for y in range(step//2, u.shape[0], step):
        for x in range(step//2, u.shape[1], step):
            dx, dy = u[y, x], v[y, x]
            if np.hypot(dx, dy) <= threshold:
                continue
            end = (round(x + gain*dx), round(y + gain*dy))
            if end == (x, y):
                continue
            for color, thickness in [((30, 25, 10), 3), ((60, 255, 215), 1)]:
                cv2.arrowedLine(result, (x, y), end, color, thickness,
                                cv2.LINE_AA, tipLength=0.28)
            count += 1
    return result, count


def dense(u, v, maximum):
    """Тон HSV задаёт направление, яркость пропорциональна модулю."""
    speed, angle = cv2.cartToPolar(u, v, angleInDegrees=True)
    hsv = np.empty((*u.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (angle / 2) % 180
    hsv[..., 1] = 235
    hsv[..., 2] = np.clip(speed * (255/maximum), 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
