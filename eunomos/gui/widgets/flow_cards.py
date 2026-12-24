"""做新歌的三張卡片：你說過的話、三條旋律、段落表。每一格都可以自己改，改了就是一條指令。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFocusEvent, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtWidgets import QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.plan import Song
from eunomos.ai.talk import SLOTS
from eunomos.ai.tunes import BACK, SING, Tune
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.icons import IconButton
from eunomos.gui.widgets.keys import KeySound
from eunomos.speak import english, tr

HINTS = {
    "題材": "寫什麼人、地方或事情", "用途": "放在哪裡、多長", "氣氛": "聽起來怎樣", "起伏": "從頭到尾怎麼變", "聲音": "想聽到的樂器",
    "速度": "快慢、拍子", "不要": "不想聽到什麼",
}


def plain(text: str) -> str:
    """放得進指令引號裡的一行字。"""
    return " ".join(text.split()).replace('"', "”").replace("'", "’")


WRITE = "song write\nbalance\nrun"
AUTO = f"song auto\n{WRITE}"  # 不再問，直接建立專案並且寫完


class GrowingText(QPlainTextEdit):
    """Enter 送出，Shift+Enter 換行；高度跟著內容長，最多四行。"""

    submitted = Signal()

    def __init__(self, hint: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setPlaceholderText(hint)
        self.setAccessibleName(hint)
        self.setTabChangesFocus(True)
        self.textChanged.connect(self._fit)
        self._fit()

    def _fit(self) -> None:
        lines = max(1, min(4, int(self.document().size().height())))
        self.setFixedHeight(lines * self.fontMetrics().lineSpacing() + 12)

    def event(self, e: QEvent) -> bool:
        r = super().event(e)
        if e.type() in (QEvent.Type.Resize, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit()
            QTimer.singleShot(0, self, self._fit)  # 換行要等裡面排好才算得準
        return r

    def keyPressEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(e)


class PageField(GrowingText):
    left = Signal()

    def focusOutEvent(self, e: QFocusEvent) -> None:  # type: ignore[override]
        super().focusOutEvent(e)
        self.left.emit()


class Card(QFrame):
    """卡片的外框：標題、內容、最下面一排按鈕。run(指令) 是馬上做完的小修改，成功回傳 True。"""

    ask = Signal(str, str)  # （要說的話, 指令）：要等一會兒的事，交給對話欄

    def __init__(self, title: str, run: Callable[[str], bool], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("IdeaCard")
        self._run = run
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 12, 12, 8)
        self.lay.setSpacing(6)
        self.title = QLabel(title)
        self.title.setObjectName("IdeaTitle")
        self.title.setWordWrap(True)
        self.lay.addWidget(self.title)

    def buttons(self, *items: tuple[str, str, str]) -> list[QPushButton]:
        """（文字, 指令, 樣式）；最後一個靠右。"""
        row = QHBoxLayout()
        row.setSpacing(4)
        out = []
        for i, (text, script, role) in enumerate(items):
            b = QPushButton(text)
            b.setProperty("role", role)
            b.clicked.connect(lambda _c=False, t=text, s=script: self.ask.emit(t, s))
            if i == len(items) - 1:
                row.addStretch(1)
            row.addWidget(b)
            out.append(b)
        self.lay.addLayout(row)
        return out


class PageCard(Card):
    """使用者說過的話，一格一格。點進去就能改；空的格子由 Eunomos 決定。"""

    def __init__(self, page: dict[str, list[str]], run: Callable[[str], bool], solo: bool = False, again: bool = False) -> None:
        super().__init__("你說過的話", run)
        note = QLabel("每一格都可以改。空著的由 Eunomos 決定。")
        note.setObjectName("ChatNote")
        self.lay.addWidget(note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self.fields: dict[str, PageField] = {}
        self._was: dict[str, str] = {}
        for i, k in enumerate(SLOTS):
            cap = QLabel(k)
            cap.setObjectName("StatCaption")
            cap.setContentsMargins(0, 13, 0, 0)
            well = QFrame()
            well.setProperty("role", "well")
            inner = QVBoxLayout(well)
            inner.setContentsMargins(2, 0, 2, 0)
            f = PageField(HINTS[k])
            f.setObjectName("PageField")
            f.setAccessibleName(k)
            f.setPlainText(tr("；".join(page.get(k, []))))
            f.left.connect(lambda k=k: self._save(k))
            f.submitted.connect(lambda k=k: self._save(k))
            inner.addWidget(f)
            grid.addWidget(cap, i, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(well, i, 1)
            self.fields[k], self._was[k] = f, f.toPlainText()
        self.lay.addLayout(grid)
        if solo:
            self.go = QPushButton("寫成歌")
            self.go.setProperty("role", "ton")
            self.go.clicked.connect(self._solo)
            self.lay.addWidget(self.go, 0, Qt.AlignmentFlag.AlignRight)
        else:
            self.hear, self.go = self.buttons(("再寫三條" if again else "先聽三條旋律", "song tunes", "tool"), ("寫成歌", AUTO, "ton"))

    def _save(self, k: str) -> None:
        text = plain(self.fields[k].toPlainText())
        if text != plain(self._was[k]):
            self._was[k] = text
            self._run(f'song page {k} "{text}"' if text else f"song page {k}")

    def _solo(self) -> None:
        words = "，".join(plain(f.toPlainText()) for k, f in self.fields.items() if k != "不要" and f.toPlainText().strip())
        self.ask.emit(self.go.text(), AUTO if not words else f'song mine "{words}"\n{WRITE}')


class Contour(QWidget):
    """一條旋律的樣子：橫的是時間，直的是高低。"""

    def __init__(self, tune: Tune, theme: ThemeManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.line, self.beats = tune.line(), tune.bars * tune.beats
        self.setFixedHeight(46)
        self.setAccessibleName(f"旋律，{len(self.line)} 個音")

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        if not self.line:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._theme.color("key", "#9a575c") if self._theme is not None else QColor("#9a575c"))
        low, high = min(n.pitch for n in self.line), max(n.pitch for n in self.line)
        row, w = (self.height() - 6) / max(8, high - low + 1), self.width()
        for n in self.line:
            y = 3 + (high - n.pitch) * row
            p.drawRoundedRect(QRectF(n.start / self.beats * w, y, max(3.0, n.dur / self.beats * w - 1.5), max(3.0, row - 0.5)), 1.5, 1.5)
        p.end()


class Strength(QWidget):
    """這一段多強：五根柱子，點第幾根就是幾。"""

    chosen = Signal(int)

    def __init__(self, value: int, theme: ThemeManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme, self.value = theme, value
        self.setFixedSize(50, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._tell()

    def _tell(self) -> None:
        text = f"強度 {self.value}，1 最安靜，5 最強"
        self.setToolTip(text)
        self.setAccessibleName(text)

    def choose(self, value: int) -> None:
        value = max(1, min(5, value))
        if value != self.value:
            self.value = value
            self._tell()
            self.update()
            self.chosen.emit(value)

    def mousePressEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        self.choose(int(e.position().x() // 10) + 1)

    def keyPressEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        by = {Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1, Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1}.get(Qt.Key(e.key()))
        self.choose(self.value + by) if by else super().keyPressEvent(e)

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(5):
            name, plan_b = ("key", "#9a575c") if i < self.value else ("rule2", "#cfbfab")
            c = QColor(self._theme.color(name, plan_b)) if self._theme is not None else QColor(plan_b)
            if not self.isEnabled():
                c.setAlpha(110)
            p.setBrush(c)
            tall = 6 + 3.5 * i
            p.drawRoundedRect(QRectF(i * 10 + 1, self.height() - 2 - tall, 7, tall), 1.5, 1.5)
        if self.hasFocus():
            p.setBrush(QColor("#8e595c") if self._theme is None else self._theme.color("accent"))
            p.drawEllipse(QPointF(self.width() - 2, 2), 2, 2)
        p.end()


def singers(now: str, keys: list[str]) -> QComboBox:
    box = QComboBox()
    if english():  # 英文名字長，選單的寬度跟著卡片，不跟著最長的名字
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(4)
    for k in dict.fromkeys([now, *keys]):
        box.addItem(INSTRUMENTS[k].name, k)
    return box


class TuneCard(Card):
    """一條旋律：聽、換人唱、改速度、重寫，或就用這條。"""

    play = Signal(int)

    def __init__(self, no: int, tune: Tune, theme: ThemeManager | None, run: Callable[[str], bool]) -> None:
        super().__init__("", run)
        self.no, self.tune = no, tune
        self.lay.removeWidget(self.title)
        head = QHBoxLayout()
        head.setSpacing(4)
        self.play_btn = IconButton("play", f"聽第 {no} 條", theme, color="on_key", role="primary", size=30, icon=14)
        self.play_btn.clicked.connect(lambda: self.play.emit(self.no))
        self.title.setText("你的旋律" if tune.own else f"第 {no} 條")
        head.addWidget(self.play_btn)
        head.addWidget(self.title, 1)
        self.lay.addLayout(head)
        if not tune.own:
            source = QLabel(f"寫的是「{tune.source}」")
            source.setObjectName("IdeaText")
            source.setWordWrap(True)
            self.lay.addWidget(source)
        self.lay.addWidget(Contour(tune, theme))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.lead = singers(tune.lead, SING)
        self.lead.setToolTip("誰唱旋律")
        self.lead.activated.connect(lambda _i: self._change("lead", self.lead.currentData(), tune.lead))
        row.addWidget(self.lead, 1)
        if tune.back:
            self.back = singers(tune.back, BACK)
            self.back.setToolTip("誰伴奏")
            self.back.activated.connect(lambda _i: self._change("back", self.back.currentData(), tune.back))
            row.addWidget(self.back, 1)
        self.bpm = QSpinBox()
        self.bpm.setRange(40, 200)
        self.bpm.setValue(round(tune.bpm))
        self.bpm.setToolTip("每分鐘幾拍")
        self.bpm.setFixedWidth(46)
        self.bpm.editingFinished.connect(lambda: self._change("bpm", str(self.bpm.value()), str(round(tune.bpm))))
        row.addWidget(self.bpm)
        self.lay.addLayout(row)
        use = (f"就用第 {no} 條" if not tune.own else "就用我的", f"song tune {no}", "ton")
        self.use = self.buttons(*([] if tune.own else [("重寫這條", f"song tunes {no}", "tool")]), use)[-1]

    def _change(self, what: str, value: str, was: str) -> None:
        if value != was and self.isEnabled():
            name = INSTRUMENTS[value].name if value in INSTRUMENTS else value
            text = {"lead": f"改由{name}唱", "back": f"改由{name}伴奏", "bpm": f"速度改成 {name}"}[what]
            self.ask.emit(f"第 {self.no} 條{text}", f"song tune {self.no} {what} {value}")

    def playing(self, on: bool) -> None:
        self.play_btn.set_icon("stop" if on else "play")


class PlanCard(Card):
    """段落表：長度、強度、誰唱。寫了音符以後長度鎖住，其他的改了可以只重寫那幾段。"""

    def __init__(self, song: Song, theme: ThemeManager | None, run: Callable[[str], bool], written: bool, fixed: set[int], arrange: bool) -> None:
        super().__init__(song.title, run)
        self.song, self._theme, self._written, self._fixed, self._can_arrange = song, theme, written, fixed, arrange
        self.rows: list[dict[str, Any]] = []
        self.note = QLabel("")
        self.note.setObjectName("ChatNote")
        self.note.setWordWrap(True)
        self.lay.addWidget(self.note)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(3, 1)
        self.lay.addLayout(self.grid)
        for i in range(len(song.sections)):
            self._row(i)
        if written:
            self.go = self.buttons(("只重寫改過的段落", "song write changed\nrun", "ton"))[0]
            self.go.setEnabled(False)
        else:
            first = [("重排一次", "song arrange", "tool")] if arrange else []
            self.go = self.buttons(*first, ("換旋律", "song back", "tool"), ("寫成歌", WRITE, "ton"))[-1]
        self._sum()

    def _sum(self) -> None:
        s = self.song
        sec = round(s.bars * s.beats * 60 / s.bpm)
        self.note.setText(f"每分鐘 {s.bpm:g} 拍，{s.beats} 拍子，{s.bars} 小節，大約 {sec // 60}:{sec % 60:02d}")

    def _row(self, i: int) -> None:
        sec, at = self.song.sections[i], i * 2
        name = QLabel(sec.name)
        bars = QSpinBox()
        bars.setRange(2, 24)
        bars.setValue(sec.bars)
        bars.setFixedWidth(36)
        bars.setToolTip("幾小節")
        bars.setEnabled(not self._written)
        power = Strength(sec.energy, self._theme)
        lead = singers(sec.lead, [k for k in self.song.palette if k not in ("drums", "timpani")])
        lead.setToolTip("誰唱旋律")
        others = QLabel("和" + "、".join(INSTRUMENTS[k].name for k in sec.players if k != sec.lead) if len(sec.players) > 1 else "獨奏")
        others.setObjectName("ChatNote")
        others.setWordWrap(True)
        others.setContentsMargins(0, 0, 0, 6)
        cut = QPushButton("×")
        cut.setProperty("role", "compact")
        cut.setFixedWidth(26)
        cut.setToolTip(f"拿掉「{sec.name}」")
        cut.setAccessibleName(cut.toolTip())
        cut.setVisible(not self._written and i not in self._fixed)
        row = {"name": sec.name, "bars": bars, "power": power, "lead": lead, "all": [name, bars, power, lead, cut, others]}
        self.rows.append(row)
        bars.editingFinished.connect(lambda: self._set(row, "bars", bars.value()))
        power.chosen.connect(lambda v: self._set(row, "energy", v))
        lead.activated.connect(lambda _i: self._set(row, "lead", lead.currentData()))
        cut.clicked.connect(lambda: self._cut(row))
        for col, w in enumerate((name, bars, power, lead, cut)):
            self.grid.addWidget(w, at, col)
        self.grid.addWidget(others, at + 1, 0, 1, 5)

    def _set(self, row: dict[str, Any], what: str, value: Any) -> None:
        i = self.rows.index(row)
        sec = self.song.sections[i]
        if getattr(sec, what) == value or not self.isEnabled():
            return
        if self._run(f"song set {i + 1} {what} {value}"):
            setattr(sec, what, value)
            if what == "lead" and value not in sec.players:
                sec.players.insert(0, value)
            self._sum()
            if self._written:
                self.go.setEnabled(True)
        elif what == "bars":
            row["bars"].setValue(sec.bars)
        elif what == "energy":
            row["power"].value = sec.energy
            row["power"].update()
        else:
            row["lead"].setCurrentIndex(row["lead"].findData(sec.lead))

    def _cut(self, row: dict[str, Any]) -> None:
        i = self.rows.index(row)
        if self._run(f"song cut {i + 1}"):
            self.song.sections.pop(i)
            self.rows.pop(i)
            for w in row["all"]:
                w.hide()
            self._sum()


class Listening(QTimer):
    """一次只播一條旋律；播完、換一條、停下來，按鈕都跟著變。"""

    started = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.sound = KeySound(self)
        self._card: TuneCard | None = None
        self.setInterval(120)
        self.timeout.connect(self._look)

    def toggle(self, card: TuneCard) -> None:
        again = card is self._card
        self.stop_all()
        if again:
            return
        self.started.emit()
        self.sound.file(card.tune.audio)
        self._card = card
        card.playing(True)
        self.start()

    def _look(self) -> None:
        if not self.sound.playing:
            self.stop_all()

    def stop_all(self) -> None:
        self.stop()
        self.sound.stop()
        card, self._card = self._card, None
        if card is not None:
            card.playing(False)
