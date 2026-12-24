"""想自己決定的事：固定的欄位，可以選也可以打字，沒填的留給 Eunomos。每一格就是一條 `song want …`。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.plan import MODE_NAMES, ROOTS
from eunomos.ai.wish import PACES, STYLES
from eunomos.speak import back, tr

AUTO = "交給 Eunomos"
LENGTHS = ("1:00", "1:30", "2:00", "3:00", "4:00")
BOLD = (("保守", 2.0), ("適中", 5.0), ("大膽", 8.0))


def choice(items: list[tuple[str, Any]], *, typed: bool = False, hint: str = "") -> QComboBox:
    """下拉選單，第一項永遠是「交給 Eunomos」。typed：也可以直接打字。"""
    c = QComboBox()
    c.addItem(AUTO, "")
    for text, value in items:
        c.addItem(text, value)
    if typed:
        c.setEditable(True)
        c.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        c.lineEdit().setPlaceholderText(hint)
        c.setToolTip(hint)
    return c


class PlayerPicker(QFrame):
    """勾選樂器的小視窗。"""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("TopBarMenuPopup")
        grid = QGridLayout(self)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(5)
        self.boxes: dict[str, QCheckBox] = {}
        rows = -(-len(INSTRUMENTS) // 3)
        for i, inst in enumerate(INSTRUMENTS.values()):
            b = QCheckBox(inst.name)
            b.toggled.connect(lambda _on: self.changed.emit())
            grid.addWidget(b, i % rows, i // rows)
            self.boxes[inst.key] = b
        self.only = QCheckBox("只用勾起來的，不要加別的")
        self.only.toggled.connect(lambda _on: self.changed.emit())
        grid.addWidget(self.only, rows, 0, 1, 3)

    def chosen(self) -> list[str]:
        return [k for k, b in self.boxes.items() if b.isChecked()]


class OptionsCard(QFrame):
    def __init__(self, session: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OptionsCard")
        self.session = session
        self._quiet = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 10, 8)
        lay.setSpacing(6)
        note = QLabel("都可以不填。沒填的交給 Eunomos。")
        note.setObjectName("ChatNote")
        lay.addWidget(note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        lay.addLayout(grid)

        self.bpm = choice([(v[2], k) for k, v in PACES.items()], typed=True, hint="每分鐘幾拍，40 到 200")
        self.beats = choice([(f"{b} 拍", str(b)) for b in range(3, 8)])
        self.root = choice([(r, r) for r in ROOTS])
        self.mode = choice([(n, m) for m, n in MODE_NAMES.items()])
        self.style = choice([(s, s) for s in STYLES], typed=True, hint="也可以自己寫")
        self.solo = choice([("鋼琴獨奏，可以炫技", "piano")])
        self.solo.setToolTip("兩隻手分開寫，寫得出很密的快速音群。只用鋼琴、四拍子，寫一首要十幾分鐘")
        self.length = choice([(t, t) for t in LENGTHS], typed=True, hint="幾分幾秒，用冒號隔開")
        self.bold = choice([(t, f"{v:g}") for t, v in BOLD])
        self.picker = PlayerPicker(self)
        self.players = QPushButton(AUTO)
        self.players.setProperty("role", "field")
        self.players.clicked.connect(self._pick_players)
        self.error = QLabel("")
        self.error.setObjectName("ChatSay")
        self.error.setProperty("tone", "error")
        self.error.setWordWrap(True)
        self.error.hide()

        def row(i: int, text: str, *widgets: QWidget) -> None:
            cap = QLabel(text)
            cap.setObjectName("StatCaption")
            grid.addWidget(cap, i, 0)
            for k, w in enumerate(widgets):
                w.setMinimumWidth(60)
                w.setAccessibleName(text)
                grid.addWidget(w, i, 1 + k, 1, 1 if len(widgets) > 1 else 2)

        row(0, "速度", self.bpm)
        row(1, "拍子", self.beats)
        row(2, "調", self.root, self.mode)
        row(3, "風格", self.style)
        row(4, "寫法", self.solo)
        row(5, "樂器", self.players)
        row(6, "長度", self.length)
        row(7, "和聲", self.bold)
        self.grid = grid
        lay.addWidget(self.error)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.clear_btn = QPushButton("全部交給 Eunomos")
        self.clear_btn.setProperty("role", "tool")
        self.clear_btn.clicked.connect(lambda: self._run("song want clear"))
        foot.addWidget(self.clear_btn)
        lay.addLayout(foot)

        for name, box in (("bpm", self.bpm), ("beats", self.beats), ("style", self.style), ("solo", self.solo), ("length", self.length), ("bold", self.bold)):
            if box.isEditable():
                box.lineEdit().editingFinished.connect(lambda n=name, b=box: self._typed(n, b))
            box.activated.connect(lambda _i, n=name, b=box: self._chosen(n, b))
        self.root.activated.connect(self._key)
        self.mode.activated.connect(self._key)
        self.picker.changed.connect(self._players)
        self.sync()

    changed = Signal()

    def add_row(self, text: str, w: QWidget) -> None:
        cap = QLabel(text)
        cap.setObjectName("StatCaption")
        i = self.grid.rowCount()
        self.grid.addWidget(cap, i, 0)
        self.grid.addWidget(w, i, 1, 1, 2)

    # ── 填 ──
    def _run(self, line: str) -> None:
        if self._quiet:
            return
        try:
            self.session.execute_script(line)
            self.error.hide()
        except Exception as exc:  # 填了做不到的值：說明原因，欄位回到原本的樣子
            self.error.setText(str(exc))
            self.error.show()
        self.sync()
        self.changed.emit()

    def _chosen(self, name: str, box: QComboBox) -> None:
        self._run(f"song want {name} {box.currentData() or 'auto'}")

    def _typed(self, name: str, box: QComboBox) -> None:
        text = " ".join(back(box.currentText()).split()).replace('"', "”").replace("'", "’")
        if not self._quiet and text != self._shown(name):
            self._run(f'song want {name} "{text or "auto"}"')

    def _key(self, _i: int) -> None:
        root, mode = self.root.currentData(), self.mode.currentData()
        self._run(f"song want key {root or 'auto'}\nsong want mode {mode or 'auto'}")

    def _pick_players(self) -> None:
        self.picker.adjustSize()
        at = self.players.mapToGlobal(QPoint(0, 0))
        self.picker.move(at.x(), max(0, at.y() - self.picker.height()))
        self.picker.show()

    def _players(self) -> None:
        names = ",".join(self.picker.chosen())
        self._run(f"song want {'only' if self.picker.only.isChecked() else 'with'} {names or 'auto'}")

    # ── 顯示 ──
    def _shown(self, name: str) -> str:
        w = self.session.wish
        if name == "bpm":
            return f"{w.bpm:g}" if w.bpm else PACES[w.pace][2] if w.pace else AUTO
        if name == "style":
            return w.style or AUTO
        return f"{w.seconds // 60}:{w.seconds % 60:02d}" if w.seconds else AUTO

    def sync(self) -> None:
        """讓每一格跟著真正的設定，用指令改的也會顯示。"""
        w = self.session.wish
        self._quiet = True
        for name, box in (("bpm", self.bpm), ("style", self.style), ("length", self.length)):
            box.setCurrentIndex(max(-1, box.findText(self._shown(name))))
            box.setEditText(tr(self._shown(name)))
        self.beats.setCurrentIndex(max(0, self.beats.findData(str(w.beats or ""))))
        self.root.setCurrentIndex(max(0, self.root.findData(w.root)))
        self.mode.setCurrentIndex(max(0, self.mode.findData(w.mode)))
        self.bold.setCurrentIndex(max(0, self.bold.findData(f"{w.bold:g}" if w.bold is not None else "")))
        self.solo.setCurrentIndex(max(0, self.solo.findData("piano" if w.solo else "")))
        for k, b in self.picker.boxes.items():
            b.setChecked(k in w.players)
        if w.players:
            self.picker.only.setChecked(w.only)
        text = "、".join(INSTRUMENTS[k].name for k in w.players)
        self.players.setText(self.players.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 190) if text else AUTO)
        self.players.setToolTip(text or "勾選想聽到的樂器")
        self._quiet = False
