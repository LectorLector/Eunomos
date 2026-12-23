"""分段切換：編曲／捲簾／鼓格／混音，說話／指令。凹槽裡一次只有一個凸起。"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QPushButton, QWidget

from eunomos.speak import english

SHADOW = 6  # 素材圖外圍留給陰影的寬度
HEIGHT = 32


class SegmentsWidget(QFrame):
    chosen = Signal(str)

    def __init__(self, items: list[tuple[str, str]], parent: QWidget | None = None, *, width: int = 54) -> None:
        super().__init__(parent)
        self.setProperty("role", "segments")
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        made = [QPushButton(text, self) for _key, text in items]
        if english():  # 英文字比較寬
            width = max(width, *(b.fontMetrics().horizontalAdvance(b.text()) + 24 for b in made))
        for i, ((key, _text), b) in enumerate(zip(items, made)):
            b.setProperty("role", "segment")
            b.setCheckable(True)
            b.setGeometry(2 + i * width, 2, width + 2 * SHADOW, HEIGHT - 4 + 2 * SHADOW)
            b.clicked.connect(lambda _c=False, k=key: self.chosen.emit(k))
            self.group.addButton(b)
            self.buttons[key] = b
        self.setFixedSize(len(items) * width + 4 + 2 * SHADOW, HEIGHT + 2 * SHADOW)
        self.select(items[0][0])

    def select(self, key: str) -> None:
        self.buttons[key].setChecked(True)
        self.buttons[key].raise_()
