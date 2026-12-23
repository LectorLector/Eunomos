"""一排放不下就換行的排列（工具列用）。"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLayout, QLayoutItem, QWidget


class FlowLayout(QLayout):
    def __init__(self, parent: QWidget | None = None, h_gap: int = 14, v_gap: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h, self._v = h_gap, v_gap
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # type: ignore[override]
        self._items.append(item)

    def count(self) -> int:  # type: ignore[override]
        return len(self._items)

    def itemAt(self, i: int) -> QLayoutItem | None:  # type: ignore[override]
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int) -> QLayoutItem | None:  # type: ignore[override]
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # type: ignore[override]
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return True

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        return self._place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect: QRect) -> None:  # type: ignore[override]
        super().setGeometry(rect)
        self._place(rect, True)

    def sizeHint(self) -> QSize:  # type: ignore[override]
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # type: ignore[override]
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        return size

    def _place(self, rect: QRect, move: bool) -> int:
        rows: list[list[QLayoutItem]] = [[]]
        x = 0
        for it in self._items:
            if it.isEmpty():
                continue
            w = it.sizeHint().width()
            if rows[-1] and x + w > rect.width():
                rows.append([])
                x = 0
            rows[-1].append(it)
            x += w + self._h
        y = rect.y()
        for row in rows:
            h = max((it.sizeHint().height() for it in row), default=0)
            x = rect.x()
            for it in row:
                s = it.sizeHint()
                if move:
                    it.setGeometry(QRect(QPoint(x, y + (h - s.height()) // 2), s))
                x += s.width() + self._h
            y += h + self._v
        return max(0, y - self._v - rect.y())


def cluster(*widgets: QWidget | str, gap: int = 6) -> QWidget:
    """一起換行的一組控制項；字串會變成說明小字。"""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(gap)
    for w in widgets:
        if isinstance(w, str):
            lb = QLabel(w)
            lb.setObjectName("SectionHint")
            w = lb
        lay.addWidget(w)
    return box
