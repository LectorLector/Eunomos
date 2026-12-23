"""線條圖示：同一套筆觸，顏色跟著主題。"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QPushButton, QWidget

from eunomos.gui.theme import ThemeManager

PATHS = {
    "menu": "M4 6h16M4 12h16M4 18h10",
    "mic": "M12 4a2.5 2.5 0 00-2.5 2.5v5a2.5 2.5 0 005 0v-5A2.5 2.5 0 0012 4zM6.5 11.5a5.5 5.5 0 0011 0M12 17v3",
    "history": "M4.5 12a7.5 7.5 0 102.4-5.5M4.5 4.5v4h4M12 8v4.5l3 1.8",
    "gear": "M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v3M12 18v3M3 12h3M18 12h3",
    "theme": "M12 4a8 8 0 100 16zM12 4a8 8 0 010 16",
    "undo": "M9 7l-5 5 5 5M4 12h11a5 5 0 010 10",
    "redo": "M15 7l5 5-5 5M20 12H9a5 5 0 000 10",
    "export": "M12 15V4M8 8l4-4 4 4M5 14v6h14v-6",
    "start": "M7 5v14M18 5l-8 7 8 7z",
    "loop": "M17 3l3 3-3 3M4 11V9a3 3 0 013-3h13M7 21l-3-3 3-3M20 13v2a3 3 0 01-3 3H4",
    "metro": "M8 4h8l3 16H5zM12 15l5-9",
    "send": "M12 19V5M6 11l6-6 6 6",
}
FILLED = {"play": "M7 4.5v15l12.5-7.5z", "pause": "M7 5h3.6v14H7zM13.4 5H17v14h-3.6z", "stop": "M7 7h10v10H7z",
          "record": "M12 6.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z"}
WING_BIG = "M268 168C322 150 386 226 398 318C406 384 388 436 366 462C316 430 262 312 268 168Z"
WING_SMALL = "M270 176C346 150 430 196 452 262C458 292 446 316 428 326C368 300 300 250 270 176Z"
BODY = ("M256 150C284 150 290 200 284 262C279 320 268 372 256 404C244 372 233 320 228 262C222 200 228 150 256 150Z"
        "M212 116C228 92 284 92 300 116C308 134 292 152 256 152C220 152 204 134 212 116Z")


def _draw(svg: str, size: int, ratio: float = 2.0) -> QPixmap:
    pm = QPixmap(QSize(int(size * ratio), int(size * ratio)))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(0, 0, pm.width(), pm.height()))
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def draw_icon(name: str, color: str, size: int = 18) -> QPixmap:
    if name in FILLED:
        body = f'<path fill="{color}" d="{FILLED[name]}"/>'
    else:
        body = (f'<path fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" '
                f'stroke-linejoin="round" d="{PATHS[name]}"/>')
    return _draw(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>', size)


def draw_mark(ink: str, left: str, right: str, size: int = 32) -> QPixmap:
    """蟬。希臘傳說裡的琴手 Eunomos 比賽時斷了一根弦，一隻蟬飛來替他唱出缺的那個音。"""
    wing = '<g fill="{}"><path opacity=".62" d="{}"/><path d="{}"/></g>'
    return _draw(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="40 70 432 432">' + wing.format(right, WING_SMALL, WING_BIG)
        + '<g transform="matrix(-1 0 0 1 512 0)">' + wing.format(left, WING_SMALL, WING_BIG) + "</g>"
        + f'<g fill="{ink}"><path d="{BODY}"/><circle cx="208" cy="116" r="15"/><circle cx="304" cy="116" r="15"/></g></svg>', size)


class IconButton(QPushButton):
    """只有圖示的按鈕。size 是看得到的大小，外面另外留 6px 給陰影。"""

    def __init__(self, name: str, tip: str, theme: ThemeManager | None = None, *, size: int = 34, color: str = "text2",
                 role: str = "icon", icon: int = 18, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._theme, self._name, self._color, self._size = theme, name, color, icon
        self.setProperty("role", role)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setIconSize(QSize(icon, icon))
        if not text:
            self.setFixedSize(size + 12, size + 12)
        self._paint_icon()
        if theme is not None:
            theme.theme_reloaded.connect(lambda _t=None: self._paint_icon())

    def set_icon(self, name: str, color: str | None = None) -> None:
        if (name, color or self._color) != (self._name, self._color):
            self._name, self._color = name, color or self._color
            self._paint_icon()

    def _paint_icon(self) -> None:
        def c(key: str) -> str:
            return self._theme.color(key).name() if self._theme is not None else "#5c5048"

        icon = QIcon(draw_icon(self._name, c(self._color), self._size))
        icon.addPixmap(draw_icon(self._name, c("faint"), self._size), QIcon.Mode.Disabled)
        if self.property("role") != "primary":
            icon.addPixmap(draw_icon(self._name, c("accent"), self._size), QIcon.Mode.Normal, QIcon.State.On)
        self.setIcon(icon)
