"""整首歌的波形，也是定位用的滑桿：點哪裡就跳到哪裡。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QSlider, QWidget

from eunomos.gui.theme import ThemeManager

STEP = 4  # 每幾個像素一根
POINTS = 1200


def wave_peaks(path: Path, points: int = POINTS) -> np.ndarray:
    """整個檔案分成 points 格，每格最大的音量。"""
    x, _ = sf.read(str(path), dtype="float32", always_2d=True)
    mono = np.abs(x).max(axis=1)
    if not mono.size:
        return np.zeros(0, np.float32)
    return np.maximum.reduceat(mono, np.linspace(0, mono.size, min(points, mono.size), endpoint=False).astype(int))


class WaveOverview(QSlider):
    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._theme = theme_manager
        self._peaks = np.zeros(0, np.float32)
        self.setRange(0, 1000)
        self.setFixedHeight(48)
        self.setMinimumWidth(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("點一下跳到那裡")
        if theme_manager is not None:
            theme_manager.theme_reloaded.connect(lambda _t=None: self.update())

    def set_peaks(self, peaks: np.ndarray) -> None:
        self._peaks = np.asarray(peaks, np.float32)
        self.update()

    def _value_at(self, x: float) -> int:
        return int(round(max(0.0, min(1.0, x / max(1, self.width()))) * self.maximum()))

    def mousePressEvent(self, e) -> None:  # type: ignore[override]
        if e.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.setValue(self._value_at(e.position().x()))

    def mouseMoveEvent(self, e) -> None:  # type: ignore[override]
        if self.isSliderDown():
            self.setValue(self._value_at(e.position().x()))

    def mouseReleaseEvent(self, e) -> None:  # type: ignore[override]
        if self.isSliderDown():
            self.setSliderDown(False)  # 會送出 sliderReleased

    def paintEvent(self, _e) -> None:  # type: ignore[override]
        def c(key: str, fallback: str) -> QColor:
            return self._theme.color(key, fallback) if self._theme is not None else QColor(fallback)

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        w, mid = self.width(), self.height() / 2
        n = max(1, w // STEP)
        if self._peaks.size:
            at = np.linspace(0, self._peaks.size, n + 1).astype(int)
            tall = np.array([self._peaks[a:max(a + 1, b)].max() for a, b in zip(at, at[1:])])
            tall = tall / max(1e-6, float(tall.max()))
        else:
            tall = np.zeros(n)
        head = self.value() / max(1, self.maximum()) * w
        done, rest = c("pri", "#8a6e55"), c("rule2", "#cfbfab")
        for i, a in enumerate(tall):
            h = max(1.0, float(a) * (mid - 3))
            p.setBrush(done if i * STEP <= head and self._peaks.size else rest)
            p.drawRoundedRect(QRectF(i * STEP, mid - h, 1.6, 2 * h), 0.8, 0.8)
        if self.isEnabled():
            p.setBrush(c("key", "#b06b70"))
            p.drawRoundedRect(QRectF(min(max(0.0, head - 1.75), w - 3.5), 1, 3.5, self.height() - 2), 1.75, 1.75)
        p.end()
