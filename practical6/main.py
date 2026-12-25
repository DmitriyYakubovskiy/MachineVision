"""Практическая работа №6. Запуск из каталога проекта командой python main.py."""
import sys
from PyQt6.QtWidgets import QApplication

import algorithms as alg
from widgets import Viewer, row, combo, number, button


BY_WEIGHT = 'Сравнить λ'
BY_THRESHOLD = 'Сравнить T'
BY_WINDOW = 'Сравнить k'


def compare_values(current, examples):
    """Текущее значение и два отличающихся от него примера."""
    others = [value for value in examples if value != current]
    return sorted([current] + others[:2])


def settings(mode, weight, k, t):
    """Меняем только один параметр, остальные оставляем как в окне."""
    if mode == BY_WEIGHT:
        return [(w, k, t) for w in compare_values(weight, [0.003, 0.08, 0.015])]
    if mode == BY_THRESHOLD:
        return [(weight, k, threshold) for threshold in compare_values(t, [2, 14, 7])]
    if mode == BY_WINDOW:
        return [(weight, size, t) for size in compare_values(k, [11, 25, 5])]
    return [(weight, k, t)]


class MainWindow(Viewer):
    def __init__(self):
        super().__init__('Практическая №6   /   Оптический поток', pair=True)
        self.cache = {}
        self.arrows = self.colors = None
        bar = row(self.options)
        self.method = combo(bar, ['Хорн — Шанк', 'Лукас — Канаде'])
        self.weight = number(bar, 'Вес λ', 0.0001, 10, 0.015, 0.001, 4)
        self.iterations = number(bar, 'Итераций', 1, 150, 20)
        self.k = number(bar, 'Окно k', 3, 71, 5, 2)
        self.threshold = number(bar, 'Порог T', 0, 500, 7, 0.5, 1)
        self.step = number(bar, 'Шаг', 4, 100, 24)
        bar.addStretch()

        bar = row(self.options)
        self.mode = combo(bar, ['Штрихи и цвет', BY_WEIGHT, BY_THRESHOLD, BY_WINDOW])
        self.gain = number(bar, 'Длина ×', 0.1, 100, 1, 0.5, 1)
        self.maximum = number(bar, 'Предел цвета', 1, 500, 20)
        bar.addStretch()
        button(bar, 'Сохранить штрихи', lambda: self.save(self.arrows, 'vectors'))
        button(bar, 'Сохранить цвет', lambda: self.save(self.colors, 'flow'))
        self.method.currentIndexChanged.connect(self.change_method)
        self.mode.currentIndexChanged.connect(self.change_mode)
        for field in [self.weight, self.iterations, self.k, self.threshold,
                      self.step, self.gain, self.maximum]:
            field.valueChanged.connect(self.schedule)
        self.change_method()
        self.demo()

    def change_method(self):
        hs = self.method.currentIndex() == 0
        self.weight.setEnabled(hs)
        self.iterations.setEnabled(hs)
        self.k.setEnabled(not hs)
        incompatible = BY_WINDOW if hs else BY_WEIGHT
        if self.mode.currentText() == incompatible:
            self.mode.setCurrentIndex(0)
        self.schedule()

    def change_mode(self):
        if self.mode.currentText() == BY_WEIGHT:
            self.method.setCurrentIndex(0)
        elif self.mode.currentText() == BY_WINDOW:
            self.method.setCurrentIndex(1)
        self.schedule()

    def changed_frame(self):
        self.cache.clear()
        self.refresh()

    def get_flow(self, weight, k):
        hs = self.method.currentIndex() == 0
        key = ('HS', weight, self.iterations.value()) if hs else ('LK', k)
        if key not in self.cache:
            if len(self.cache) >= 5:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = alg.flow(self.frame, self.next_frame, key[0],
                                       weight, k, self.iterations.value())
        return self.cache[key]

    def calculate(self):
        weight, k, t = self.weight.value(), self.k.value(), self.threshold.value()
        if k % 2 == 0:
            k += 1
            self.k.setValue(k)
        variants = settings(self.mode.currentText(), weight, k, t)
        pair = f'Кадры {self.index} → {self.index+1}'
        items = [(f'Исходный кадр   ·   {pair}', self.frame)]
        for w, size, threshold in variants:
            u, v = self.get_flow(w, size)
            arrows, count = alg.sparse(self.frame, u, v, threshold,
                                       self.step.value(), self.gain.value())
            param = f'λ = {w:g}' if self.method.currentIndex() == 0 else f'k = {size}'
            caption = f'{param}    T = {threshold:g}   ·   Стрелок {count}'
            items.append((caption, arrows))
            if (w, size, threshold) == (weight, k, t):
                self.arrows = arrows
                self.colors = alg.dense(u, v, self.maximum.value())
        if len(variants) == 1:
            items = [items[1], (f'Плотный поток   ·   {pair}', self.colors)]
            self.hint.setText('Направление движения    → красный      ↓ жёлто-зелёный      '
                              '← голубой      ↑ фиолетовый.     Яркость растёт с модулем '
                              'смещения до предела цвета в пикселях за кадр.')
        else:
            self.hint.setText('Показаны три значения параметра. T задаёт минимальный модуль '
                              'смещения в пикселях за кадр. Шаг сетки указан в пикселях.')
        self.display(items)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
