"""Практическая работа №6. Запуск из каталога проекта командой python main.py."""
import sys
import cv2
from PyQt6.QtWidgets import QApplication, QLabel

import algorithms as alg
from widgets import Viewer, row, combo, number, button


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
        self.mode = combo(bar, ['Штрихи и цвет', 'Сравнить λ', 'Сравнить T', 'Сравнить k'])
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
        if self.mode.currentIndex() == (3 if hs else 1):
            self.mode.setCurrentIndex(0)
        self.schedule()

    def change_mode(self):
        if self.mode.currentIndex() in [1, 3]:
            self.method.setCurrentIndex(int(self.mode.currentIndex() == 3))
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
        mode = self.mode.currentIndex()
        weight, k, t = self.weight.value(), self.k.value(), self.threshold.value()
        if k % 2 == 0:
            k += 1
            self.k.setValue(k)
        settings = [(weight, k, t)]
        # Текущий параметр и два других значения на той же паре кадров.
        if mode:
            choices = {1: [0.003, 0.08, 0.015], 2: [2, 14, 7], 3: [11, 25, 5]}
            index = {1: 0, 2: 2, 3: 1}[mode]
            for value in choices[mode]:
                test = list(settings[0])
                test[index] = value
                if tuple(test) not in settings:
                    settings.append(tuple(test))
                if len(settings) == 3:
                    break
            settings.sort(key=lambda s: s[index])

        pair = f'Кадры {self.index} → {self.index+1}'
        items = [(f'Исходный кадр   ·   {pair}', self.frame)]
        for w, size, threshold in settings:
            u, v = self.get_flow(w, size)
            arrows, count = alg.sparse(self.frame, u, v, threshold,
                                       self.step.value(), self.gain.value())
            param = f'λ = {w:g}' if self.method.currentIndex() == 0 else f'k = {size}'
            caption = f'{param}    T = {threshold:g}   ·   Стрелок {count}'
            items.append((caption, arrows))
            if (w, size, threshold) == (weight, k, t):
                self.arrows = arrows
                self.colors = alg.dense(u, v, self.maximum.value())
        if mode == 0:
            items = [items[1], (f'Плотный поток   ·   {pair}', self.colors)]
        self.display(items)
        if mode:
            self.hint.setText('Показаны три значения параметра. T задаёт минимальный модуль '
                              'смещения в пикселях за кадр. Шаг сетки указан в пикселях.')
        else:
            self.hint.setText('Направление движения    → красный      ↓ жёлто-зелёный      '
                              '← голубой      ↑ фиолетовый.     Яркость растёт с модулем '
                              'смещения до предела цвета в пикселях за кадр.')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
