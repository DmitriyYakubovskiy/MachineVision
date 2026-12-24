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
        h = np.convolve(np.pad(h, 1, mode='edge'), [0.25, 0.5, 0.25], 'valid')
    return h


def peaks(h):
    # Плато представляем его серединой, включая максимумы на краях диапазона.
    change = np.flatnonzero(np.diff(h)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(h)]
    values = h[starts]
    mask = ((values > np.r_[0, values[:-1]]) &
            (values > np.r_[values[1:], 0]))
    points = (starts[mask] + ends[mask] - 1) // 2
    return points[np.argsort(-h[points])]


def p_tile(h, percent):
    """Из порогов -1…255 выбираем ближайшую достижимую долю ярких пикселей."""
    bright = h.sum() - np.r_[0, np.cumsum(h)]
    return int(np.argmin(np.abs(bright - percent * h.sum()/100))) - 1


def iterative(h):
    """Итеративное разделение на два класса с обновлением порога."""
    x = np.arange(256)
    modes = peaks(h)
    t = np.mean(modes[:2]) if len(modes) >= 2 else np.average(x, weights=h)
    for _ in range(256):
        dark = x <= t
        if not h[dark].sum() or not h[~dark].sum():
            break
        left = np.average(x[dark], weights=h[dark])
        right = np.average(x[~dark], weights=h[~dark])
        new_t = (left + right) / 2
        if int(new_t) == int(t):
            return float(new_t)
        t = new_t
    return float(t)


def k_means(h, k):
    """Взвешенный алгоритм Ллойда на 256 уровнях вместо перебора пикселей."""
    x = np.flatnonzero(h)
    weights = h[x]
    k = min(k, len(x))
    # Первый центр — главный пик. Остальные выбираем вдали от имеющихся.
    modes = peaks(h)
    centers = [modes[0]]
    while len(centers) < k:
        dist = np.min((x[:, None] - centers)**2, axis=1)
        score = weights * dist
        score[np.isin(x, modes)] *= 2
        centers.append(x[np.argmax(score)])
    centers = np.sort(np.asarray(centers, float))
    for _ in range(256):
        labels = np.argmin(abs(x[:, None] - centers), axis=1)
        sums = np.bincount(labels, weights=x*weights, minlength=k)
        sizes = np.bincount(labels, weights=weights, minlength=k)
        updated = np.divide(sums, sizes, out=centers.copy(), where=sizes > 0)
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
