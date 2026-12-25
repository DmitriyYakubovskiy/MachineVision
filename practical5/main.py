"""Практическая работа №5. Сегментация изображений и видеокадров."""
from pathlib import Path
import sys
import cv2
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QHBoxLayout, QStackedWidget

import algorithms as alg
from widgets import Viewer, Histogram, row, button, combo, number


METHODS = {
    'Границы Канни': 'edges',
    'P-tile': 'ptile',
    'Последовательные приближения': 'iter',
    'k-средних': 'km',
    'Адаптивный порог': 'adaptive',
}
STATS = ['Среднее', 'Медиана', '(min + max) / 2']
COMPARE = {
    'edges': {'Пороги Канни': ('limits', [(15, 45), (80, 160), (120, 240)])},
    'ptile': {'Площадь P': ('percent', [10, 50, 80])},
    'iter': {'Число сглаживаний': ('passes', [0, 5, 25])},
    'km': {'Число классов k': ('k', [2, 5, 8]),
           'Число сглаживаний': ('passes', [0, 5, 25])},
    'adaptive': {'Окно k': ('window', [5, 35, 65]),
                 'Статистика C': ('statistic', STATS),
                 'Порог T': ('t', [-8, 0, 12])},
}


def comparison_settings(method, name, params):
    """К текущим настройкам добавляем два варианта для сравнения."""
    if name not in COMPARE[method]:
        return [params]
    key, examples = COMPARE[method][name]
    variants = [params]
    for value in examples:
        test = params.copy()
        if key == 'limits':
            test['low'], test['high'] = value
        else:
            test[key] = value
        if test != params:
            variants.append(test)
        if len(variants) == 3:
            break
    sort_key = 'low' if key == 'limits' else key
    return sorted(variants, key=lambda variant: variant[sort_key])


class MainWindow(Viewer):
    def __init__(self):
        super().__init__('Практическая №5   /   Сегментация')
        self.result = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.play = button(self.media, 'Пуск', self.toggle_play)
        bar = row(self.options)
        self.method = combo(bar, list(METHODS))
        bar.addWidget(QLabel('Сравнение'))
        self.compare = combo(bar, [])
        bar.addStretch()
        button(bar, 'Сохранить результат', lambda: self.save(self.result, 'segmentation'))
        self.pages = QStackedWidget()
        self.options.addWidget(self.pages)

        def page():
            widget = QWidget()
            line = QHBoxLayout(widget)
            line.setContentsMargins(0, 0, 0, 0)
            self.pages.addWidget(widget)
            return line

        line = page()
        self.low = number(line, 'Нижний порог', 0, 1000, 40)
        self.high = number(line, 'Верхний порог', 1, 1500, 100)
        line.addStretch()
        line = page()
        self.percent = number(line, 'Площадь светлой области P, %', 0, 100, 25, 1, 1)
        line.addStretch()
        line = page()
        self.smooth_iter = number(line, 'Проходов сглаживания', 0, 200, 0)
        line.addStretch()
        line = page()
        self.k = number(line, 'Классов k', 2, 12, 3)
        self.smooth_km = number(line, 'Проходов сглаживания', 0, 200, 0)
        line.addStretch()
        line = page()
        self.window = number(line, 'Окно k', 3, 151, 15, 2)
        line.addWidget(QLabel('Значение C'))
        self.stat = combo(line, STATS)
        self.t = number(line, 'Сдвиг T', -255, 255, 5)
        line.addWidget(QLabel('Белый при I > C + T'))
        line.addStretch()
        self.hist = Histogram()
        self.layout_main.insertWidget(self.layout_main.count()-1, self.hist)
        self.hist.hide()
        self.method.currentIndexChanged.connect(self.change_method)
        self.compare.currentIndexChanged.connect(self.schedule)
        self.stat.currentIndexChanged.connect(self.schedule)
        for widget in [self.low, self.high, self.percent, self.smooth_iter,
                       self.smooth_km, self.k, self.window, self.t]:
            widget.valueChanged.connect(self.schedule)
        self.method.setCurrentIndex(3)
        self.demo()

    def load(self, path: Path, start=1):
        self.pause()
        super().load(path, start)
        self.play.setEnabled(self.cap is not None)

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
        elif self.cap is not None:
            if self.index == self.slider.maximum():
                self.slider.setValue(1)
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            self.timer.start(max(1, round(1000/fps)))
            self.play.setText('Пауза')

    def pause(self):
        self.timer.stop()
        self.play.setText('Пуск')

    def advance(self):
        if self.index < self.slider.maximum():
            old = self.index
            self.slider.setValue(old+1)
            if old == self.index:
                self.pause()
        else:
            self.pause()

    def change_method(self):
        self.pages.setCurrentIndex(self.method.currentIndex())
        self.compare.clear()
        self.compare.addItems(['Выключено', *COMPARE[METHODS[self.method.currentText()]]])
        self.schedule()

    def parameters(self, method):
        """Читаем параметры из полей выбранного метода."""
        if self.window.value() % 2 == 0:
            self.window.setValue(self.window.value()+1)
        if self.low.value() >= self.high.value():
            self.high.setValue(self.low.value()+1)
        if method == 'edges':
            return dict(low=self.low.value(), high=self.high.value())
        if method == 'ptile':
            return dict(percent=self.percent.value())
        if method == 'iter':
            return dict(passes=self.smooth_iter.value())
        if method == 'km':
            return dict(k=self.k.value(), passes=self.smooth_km.value())
        return dict(window=self.window.value(), statistic=self.stat.currentText(), t=self.t.value())

    def calculate(self):
        method = METHODS[self.method.currentText()]
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        params = self.parameters(method)
        variants = comparison_settings(method, self.compare.currentText(), params)
        items = [('Исходное изображение', self.frame)]
        plots = []
        hint = ''
        for p in variants:
            result, caption, h, cuts = alg.segment(gray, method, **p)
            items.append((caption, result))
            if p == params:
                self.result = result
            if h is not None:
                title = f"Сглаживаний {p['passes']}" if method != 'ptile' else f"P = {p['percent']:g}%"
                if method == 'km':
                    title = f"k = {p['k']}   ·   {title}"
                plots.append((title, h, alg.peaks(h), cuts))
                if p == params:
                    values = ', '.join(f'{c:.1f}' for c in cuts) or 'нет'
                    hint = f'Оранжевые точки — пики. Красные линии — пороги. Текущие пороги T = {values}.'
        if method == 'adaptive':
            hint = 'C вычисляется в окне k × k для каждого пикселя. При увеличении T светлых участков становится меньше.'
        if method == 'edges':
            hint = 'Канни сохраняет сильные границы и соединённые с ними слабые участки.'
        self.display(items)
        self.hist.set_plots(plots)
        self.hint.setText(hint)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
