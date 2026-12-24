"""Общие элементы интерфейса и чтение видео."""
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QLocale
from PyQt6.QtGui import QImage, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSizePolicy, QSlider, QSpinBox,
    QVBoxLayout, QWidget
)

STYLE = """
QWidget {background:#f1f5f9; color:#152c43; font:10pt 'Segoe UI'}
QLabel#title {font-size:15pt; font-weight:600}
QLabel#caption {font-weight:600; color:#133954}
QLabel#hint {color:#415e72}
QPushButton, QSpinBox, QDoubleSpinBox, QComboBox {
 background:white; border:1px solid #bfced9; border-radius:5px; padding:5px 8px}
QPushButton:hover {background:#dcebf6}
QPushButton#primary {background:#006c71; color:white; border-color:#006c71}
QPushButton#primary:hover {background:#005157}
QWidget:disabled {color:#94a3b8}
QSlider::groove:horizontal {height:5px; border-radius:2px; background:#ccdae5}
QSlider::sub-page:horizontal {background:#00858b}
QSlider::handle:horizontal {background:#006c71; width:14px; margin:-5px 0; border-radius:7px}
"""


def row(parent):
    line = QHBoxLayout()
    line.setSpacing(8)
    parent.addLayout(line)
    return line


def button(line, text, callback, primary=False):
    control = QPushButton(text)
    if primary:
        control.setObjectName('primary')
    line.addWidget(control)
    control.clicked.connect(callback)
    return control


def combo(line, items):
    control = QComboBox()
    control.addItems(items)
    line.addWidget(control)
    return control


def number(line, name, low, high, value, step=1, digits=0):
    line.addWidget(QLabel(name))
    control = QDoubleSpinBox() if digits else QSpinBox()
    if digits:
        control.setDecimals(digits)
        control.setLocale(QLocale.c())
    control.setRange(low, high)
    control.setSingleStep(step)
    control.setValue(value)
    control.setKeyboardTracking(False)
    line.addWidget(control)
    return control


class ImageView(QWidget):
    """Масштабирование без искажения пропорций."""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(140, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = QImage()

    def set_array(self, array):
        a = np.ascontiguousarray(array, dtype=np.uint8)
        fmt = QImage.Format.Format_Grayscale8 if a.ndim == 2 else QImage.Format.Format_BGR888
        self.image = QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            box = self.rect()
            box.setSize(size)
            box.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(box, self.image)


class Viewer(QMainWindow):
    def __init__(self, title, pair=False):
        super().__init__()
        self.pair = pair
        self.cap = self.frame = self.next_frame = None
        self.index = -1
        self.setWindowTitle(title)
        self.resize(1140, 770)
        self.setStyleSheet(STYLE)
        root = QWidget()
        self.setCentralWidget(root)
        self.layout_main = QVBoxLayout(root)
        self.layout_main.setContentsMargins(16, 12, 16, 12)
        self.layout_main.setSpacing(10)
        bar = row(self.layout_main)
        heading = QLabel(title)
        heading.setObjectName('title')
        bar.addWidget(heading)
        bar.addStretch()
        button(bar, 'Пример', self.demo)
        button(bar, 'Открыть видео' if pair else 'Открыть файл', self.open_file, True)
        button(bar, 'Сохранить экран', self.screenshot)

        self.media = row(self.layout_main)
        self.filename = QLabel('Выберите файл')
        self.media.addWidget(self.filename)
        self.navigation = QWidget()
        nav = QHBoxLayout(self.navigation)
        nav.setContentsMargins(0, 0, 0, 0)
        self.media.addWidget(self.navigation, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        nav.addWidget(self.slider, 1)
        nav.addWidget(QLabel('Кадр'))
        self.position = QSpinBox()
        self.position.setKeyboardTracking(False)
        nav.addWidget(self.position)
        self.total = QLabel()
        nav.addWidget(self.total)
        self.position.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.seek)
        self.slider.setTracking(False)
        self.navigation.setEnabled(False)
        self.options = QVBoxLayout()
        self.layout_main.addLayout(self.options)
        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        self.layout_main.addLayout(self.grid, 1)
        self.panels = []
        for i in range(4):
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel()
            label.setObjectName('caption')
            view = ImageView()
            layout.addWidget(label)
            layout.addWidget(view, 1)
            self.grid.addWidget(panel, i//2, i%2)
            self.panels.append((panel, label, view))
            panel.setVisible(i < 2)
        self.hint = QLabel()
        self.hint.setObjectName('hint')
        self.hint.setWordWrap(True)
        self.layout_main.addWidget(self.hint)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self.refresh)

    def display(self, items):
        for i, (panel, label, view) in enumerate(self.panels):
            panel.setVisible(i < len(items))
            if i < len(items):
                caption, image = items[i]
                label.setText(caption)
                view.set_array(image)

    def demo(self):
        self.load(Path(__file__).with_name('car-detection.mp4'), 209)

    def open_file(self):
        formats = '*.mp4 *.avi *.mov *.mkv *.webm *.m4v'
        if not self.pair:
            formats += ' *.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp'
        name, _ = QFileDialog.getOpenFileName(self, 'Открыть', '', f'Файлы ({formats});;Все (*)')
        if name:
            self.load(Path(name))

    def load(self, path, start=1):
        try:
            video = path.suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.tiff','.tif','.webp'}
            cap = None
            if video:
                cap = cv2.VideoCapture(str(path))
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or count <= int(self.pair):
                    raise ValueError('Не удалось прочитать видео или слишком мало кадров.')
                start = min(start, count - int(self.pair))
                cap.set(cv2.CAP_PROP_POS_FRAMES, start-1)
                frame = cap.read()[1]
                following = cap.read()[1] if self.pair else None
            elif not self.pair:
                frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                count, following = 1, None
            else:
                raise ValueError('Выберите видео.')
            if frame is None or (self.pair and following is None):
                raise ValueError('Не удалось декодировать файл.')
        except Exception as exc:
            QMessageBox.warning(self, 'Открытие файла', str(exc))
            return
        if self.cap is not None:
            self.cap.release()
        self.cap, self.frame, self.next_frame = cap, frame, following
        self.index = start
        self.navigation.setEnabled(video)
        self.filename.setText(f'{path.name[:32]}  ·  {frame.shape[1]} × {frame.shape[0]}')
        for widget in [self.slider, self.position]:
            widget.blockSignals(True)
            widget.setRange(1, count-int(self.pair))
            widget.setValue(start)
            widget.blockSignals(False)
        self.total.setText(f'из {count}')
        self.changed_frame()

    def seek(self, index):
        if self.cap is None or index == self.index:
            return
        if index != self.index+1 or self.pair:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index-1)
        frame = self.cap.read()[1]
        following = self.cap.read()[1] if self.pair else None
        if frame is None or (self.pair and following is None):
            self.slider.setValue(self.index)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index)
            self.hint.setText('Не удалось прочитать кадр.')
            return
        self.index = index
        self.position.setValue(index)
        self.frame, self.next_frame = frame, following
        self.changed_frame()

    def changed_frame(self):
        self.refresh()

    def schedule(self, *_):
        self.refresh_timer.start(125)

    def refresh(self):
        self.refresh_timer.stop()
        if self.frame is not None:
            try:
                self.calculate()
            except Exception as exc:
                self.hint.setText(f'Ошибка обработки. {exc}')

    def save(self, image, default):
        if image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Сохранить', default+'.png', 'PNG (*.png)')
        if path:
            if not path.lower().endswith('.png'):
                path += '.png'
            try:
                if isinstance(image, QPixmap):
                    if not image.save(path):
                        raise OSError('Не удалось записать PNG.')
                else:
                    cv2.imencode('.png', image)[1].tofile(path)
            except Exception as exc:
                QMessageBox.warning(self, 'Сохранение', str(exc))

    def screenshot(self):
        self.save(self.grab(), 'comparison')

    def closeEvent(self, event):
        if self.cap is not None:
            self.cap.release()
        super().closeEvent(event)

class Histogram(QWidget):
    """Гистограммы в едином масштабе по высоте."""
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(140)
        self.setMaximumHeight(175)
        self.plots = []

    def set_plots(self, plots):
        self.plots = plots
        self.setVisible(bool(plots))
        self.update()

    def paintEvent(self, event):
        if not self.plots:
            return
        from PyQt6.QtGui import QColor, QPen
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('white'))
        width = self.width() // len(self.plots)
        bottom = self.height() - 23
        maximum = max(h.max() for _, h, _, _ in self.plots)
        for i, (name, h, modes, cuts) in enumerate(self.plots):
            left = i*width + 16
            def x(j):
                return left + round(j*(width-35)/255)

            def y(j):
                return bottom - round(h[j]/maximum * (bottom-32))

            painter.setPen(QColor('#163755'))
            painter.drawText(left, 18, f'{name}   ·   Пиков {len(modes)}')
            painter.setPen(QPen(QColor('#217d90'), max(1, (width-35)/255)))
            for j in range(256):
                painter.drawLine(x(j), bottom, x(j), y(j))
            painter.setPen(QColor('#b13834'))
            for cut in cuts:
                painter.drawLine(x(cut), 28, x(cut), bottom)
            painter.setPen(QPen(QColor('#f7961e'), 5))
            for j in modes:
                painter.drawPoint(x(j), y(j))
            painter.setPen(QColor('#415e72'))
            for j in [0, 64, 128, 192, 255]:
                painter.drawText(x(j)-8, bottom+17, str(j))
