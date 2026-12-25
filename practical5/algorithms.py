"""Сегментация одноканального изображения с яркостью 0…255."""
import cv2
import numpy as np


def edges(gray, low, high):
    """После сглаживания Канни подавляет немаксимумы и связывает границы."""
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.2)
    return cv2.Canny(smooth, low, high, L2gradient=True)


def histogram(gray, passes=0):
    """Один проход усредняет соседние столбцы с весами 1, 2, 1."""
    h = np.bincount(gray.ravel(), minlength=256).astype(float)
    for _ in range(passes):
        padded = np.pad(h, 1, mode='edge')
        h = np.convolve(padded, [0.25, 0.5, 0.25], 'valid')
    return h


def peaks(h):
    """Пик выше обоих соседей. У плоской вершины берём середину."""
    points = []
    start = 0
    for end in range(len(h)):
        if end + 1 < len(h) and h[end] == h[end + 1]:
            continue  # Площадка одной высоты продолжается.

        left = h[start - 1] if start > 0 else 0
        right = h[end + 1] if end + 1 < len(h) else 0
        if h[start] > left and h[start] > right:
            points.append((start + end) // 2)
        start = end + 1

    # Самые высокие пики нужны первыми для начального порога.
    points = np.array(points, dtype=int)
    return points[np.argsort(-h[points])]


def p_tile(h, percent):
    """Ищем порог, при котором доля белых пикселей ближе всего к P."""
    white = h.sum()
    target = white * percent / 100
    best_threshold = -1  # При T = -1 все пиксели белые.
    best_error = abs(white - target)

    for threshold, count in enumerate(h):
        white -= count  # Белыми остаются пиксели ярче порога.
        error = abs(white - target)
        if error < best_error:
            best_error = error
            best_threshold = threshold
    return best_threshold


def iterative(h):
    """Итеративное разделение на два класса с обновлением порога."""
    levels = np.arange(256)
    modes = peaks(h)
    if len(modes) >= 2:
        t = (modes[0] + modes[1]) / 2
    else:
        t = np.average(levels, weights=h)

    for _ in range(256):
        dark = levels <= t
        bright = levels > t
        if h[dark].sum() == 0 or h[bright].sum() == 0:
            break
        dark_mean = np.average(levels[dark], weights=h[dark])
        bright_mean = np.average(levels[bright], weights=h[bright])
        new_t = (dark_mean + bright_mean) / 2
        # Целые яркости уже не переходят из одной группы в другую.
        if int(new_t) == int(t):
            return float(new_t)
        t = new_t
    return float(t)


def initial_centers(h, k):
    """Начинаем с главного пика, затем выбираем далёкие частые яркости."""
    modes = peaks(h)
    centers = [modes[0]]
    k = min(k, np.count_nonzero(h))
    levels = np.arange(256)
    distance = abs(levels - centers[0])
    while len(centers) < k:
        score = h * distance**2
        score[modes] *= 2
        centers.append(np.argmax(score))
        distance = np.minimum(distance, abs(levels - centers[-1]))
    return np.array(sorted(centers), dtype=float)


def k_means(h, k):
    """Разделяем яркости по ближайшим центрам, затем уточняем центры."""
    centers = initial_centers(h, k)
    levels = np.flatnonzero(h)
    for _ in range(256):
        cuts = (centers[:-1] + centers[1:]) / 2
        groups = np.searchsorted(cuts, levels)
        updated = centers.copy()
        for i in range(len(centers)):
            group = levels[groups == i]
            if len(group) > 0:
                updated[i] = np.average(group, weights=h[group])
        if np.allclose(updated, centers):
            break
        centers = updated
    return centers, (centers[:-1] + centers[1:]) / 2


def adaptive(gray, k, statistic, t):
    """Белый пиксель при I(x,y) > C(x,y) + T. Граница окна повторяет край."""
    if k < 3 or k % 2 == 0:
        raise ValueError('Размер окна должен быть нечётным и не меньше 3.')
    if statistic == 'Среднее':
        c = cv2.boxFilter(gray, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REPLICATE)
    elif statistic == 'Медиана':
        c = cv2.medianBlur(gray, k).astype(np.float32)
    elif statistic == '(min + max) / 2':
        kernel = np.ones((k, k), np.uint8)
        minimum = cv2.erode(gray, kernel)
        maximum = cv2.dilate(gray, kernel)
        c = (minimum.astype(np.float32) + maximum) / 2
    else:
        raise ValueError('Неизвестный способ расчёта C.')
    return (gray > c + t).astype(np.uint8) * 255


def segment(gray, method, *, low=40, high=100, percent=25, passes=0,
            k=3, window=15, statistic='Среднее', t=5):
    """Возвращает изображение, подпись, гистограмму и границы классов."""
    if method == 'edges':
        return edges(gray, low, high), f'Канни   ·   {low} и {high}', None, []
    if method == 'adaptive':
        mask = adaptive(gray, window, statistic, t)
        return mask, f'k = {window}    C = {statistic}    T = {t}', None, []

    h = histogram(gray, passes if method in ('iter', 'km') else 0)
    if method == 'km':
        centers, cuts = k_means(h, k)
        # При равенстве порогу выбирается более тёмный класс.
        labels = np.searchsorted(cuts, gray)
        result = np.rint(centers[labels]).astype(np.uint8)
        info = f'k = {k}   ·   Классов {len(centers)}   ·   Сглаживаний {passes}'
        return result, info, h, cuts
    if method == 'ptile':
        threshold = p_tile(h, percent)
        info = f'P = {percent:g}%'
    elif method == 'iter':
        threshold = iterative(h)
        info = f'Сглаживаний {passes}'
    else:
        raise ValueError('Неизвестный метод сегментации.')
    mask = gray.astype(float) > threshold
    info += f'   ·   T = {threshold:.1f}   ·   Белых {mask.mean()*100:.1f}%'
    return mask.astype(np.uint8)*255, info, h, [threshold]
