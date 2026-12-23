"""頻譜：播放時看得到低音到高音各有多大聲。"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

LOW, HIGH, FLOOR = 30.0, 18000.0, -78.0
MARKS = ((100, "100"), (1000, "1k"), (10000, "10k"))


def bands(y: np.ndarray, sr: int, count: int = 72) -> np.ndarray:
    """每個頻段的 dB。頻段依音高等距；量到的值往高音每八度補 3 dB，一般的音樂看起來才會是平的。"""
    out = np.full(count, FLOOR)
    n = min(8192, y.shape[1])
    if n < 1024:
        return out
    mono = y[:, -n:].mean(axis=0) * np.hanning(n)
    power = (np.abs(np.fft.rfft(mono)) * 4 / n) ** 2 / 2
    freq = np.fft.rfftfreq(n, 1 / sr)
    edge = np.geomspace(LOW, min(HIGH, sr / 2), count + 1)
    total = np.concatenate([[0.0], np.cumsum(power)])
    where = np.interp(edge, freq, np.arange(freq.size))  # 低音的頻段比一格還窄，按比例分
    acc = np.interp(where, np.arange(total.size), total)
    db = 10 * np.log10(np.maximum(np.diff(acc), 1e-12))
    return np.maximum(db + 3 * np.log2(np.sqrt(edge[1:] * edge[:-1]) / 1000) * 0.5, FLOOR)


class SpectrumWidget(QWidget):
    def __init__(self, theme=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Spectrum")
        self.setFixedHeight(84)
        self.setAccessibleName("頻譜")
        self.setToolTip("左邊是低音，右邊是高音")
        self._theme = theme
        self.levels = np.full(72, FLOOR)
        if theme is not None:
            theme.theme_reloaded.connect(lambda _t: self.update())

    def feed(self, y: np.ndarray, sr: int) -> None:
        new = bands(y, sr, self.levels.size)
        self.levels = np.maximum(new, self.levels - 3.0)  # 往下掉得慢一點，眼睛才跟得上
        self.update()

    def rest(self) -> bool:
        """停止播放後慢慢落下；已經到底回傳 True。"""
        self.levels = np.maximum(self.levels - 4.0, FLOOR)
        self.update()
        return bool((self.levels <= FLOOR).all())

    def _c(self, key: str, fallback: str) -> QColor:
        return QColor(self._theme.color(key)) if self._theme is not None else QColor(fallback)

    def paintEvent(self, _e) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height() - 14)
        p.setPen(QPen(self._c("rule", "#d8cfc4"), 1))
        p.drawLine(QPointF(0, h), QPointF(w, h))
        if self._theme is not None:
            p.setFont(self._theme.font("mono", 10))
        for hz, label in MARKS:
            x = w * np.log(hz / LOW) / np.log(HIGH / LOW)
            p.setPen(QPen(self._c("rule", "#d8cfc4"), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            p.setPen(self._c("muted", "#8a7f74"))
            p.drawText(QRectF(x - 20, h + 1, 40, 13), Qt.AlignmentFlag.AlignCenter, label)
        ys = h * (1 - (self.levels - FLOOR) / -FLOOR)
        xs = (np.arange(self.levels.size) + 0.5) * w / self.levels.size
        path = QPainterPath(QPointF(0, h))
        for x, y in zip(xs, ys):
            path.lineTo(float(x), float(max(0.0, y)))
        path.lineTo(w, h)
        line = self._c("key", "#b06b70")
        fill = QColor(line)
        fill.setAlpha(56)
        p.fillPath(path, fill)
        p.setPen(QPen(line, 1.4))
        p.drawPath(path)
        p.end()
