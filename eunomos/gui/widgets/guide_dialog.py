"""「帶我做」：八個小步驟，由使用者自己把一首歌想出來。

每一頁只問一件事、只做一個動作，做了馬上聽得到。沒有分數，也沒有對錯。Eunomos 只負責問和配樂：
畫面、心跳、調、第一句、怎麼接下去、誰來唱、整首的起伏，都是使用者決定的。
每一頁都可以交給 Eunomos。全部做完才一次寫成指令，所以和其他作法一樣能復原。
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from eunomos import speak
from eunomos.ai import guide, hum, idea
from eunomos.ai.hum import Melody, RawNote
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.plan import MODE_NAMES, ROOTS
from eunomos.ai.score import Note
from eunomos.console.record_commands import rec_settings
from eunomos.engine.recorder import AudioInput
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.hum_dialog import MelodyView
from eunomos.gui.widgets.icons import IconButton
from eunomos.gui.widgets.keys import SR, KeySound, Pads, key_text
from eunomos.gui.widgets.segments import SegmentsWidget

SINGERS = [k for k in INSTRUMENTS if k not in ("drums", "timpani", "double_bass", "electric_bass", "tuba")]
VOICES = 6
MOST_LINES = 4  # 一句種子加上最多三句
LENGTHS = (("一分半", 90), ("兩分鐘", 120), ("三分鐘", 180), ("四分鐘", 240))
PAGES = (
    ("閉上眼睛。你現在在哪裡？", "寫下你看到的，還有什麼正在動。一兩句就好，寫給自己看的也可以。"),
    ("那裡的心跳多快？", "看著你的畫面，跟著它敲空白鍵，或點中間的圓。"),
    ("", "答案只有你知道，想到什麼就寫什麼。"),
    ("那裡的光是什麼樣子？", "每一張都按按看，同一張多按幾次也會不一樣。停在最像的那一張。"),
    ("如果那裡會說話，第一句是什麼？", "三到六個音就夠了。每個鍵都在你選的光裡，怎麼彈都不會錯。"),
    ("它接下來說什麼？", "按一張聽聽看，不喜歡就再按一次。喜歡就留下來，最多接三句。"),
    ("誰來替那裡說話？", "按一下，它就唱你的旋律給你聽。"),
    ("從開始到最後，那裡發生了什麼？", "用滑鼠畫一條線，越高越激動。再點線下面的一格，標出「沒想到的那一刻」。"),
)


class _Painted(QWidget):
    def __init__(self, theme: ThemeManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme

    def _c(self, key: str, fallback: str = "#8e8174", alpha: int = 255) -> QColor:
        c = QColor(self._theme.color(key, fallback)) if self._theme is not None else QColor(fallback)
        c.setAlpha(alpha)
        return c


class PulseView(_Painted):
    """跟著敲的圓。敲夠了以後，它會自己照著那個速度跳。"""

    tapped = Signal(float)
    beat = Signal(int)  # 一小節裡的第幾下，從 0 算

    def __init__(self, theme: ThemeManager | None, parent: QWidget | None = None) -> None:
        super().__init__(theme, parent)
        self.bpm: float | None = None
        self.beats = 4
        self._zero = 0.0
        self._last = -1
        self._glow = 0.0
        self.setMinimumHeight(230)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("跟著畫面的速度敲空白鍵")
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def run(self, on: bool) -> None:
        self._timer.start() if on else self._timer.stop()

    def tap(self) -> None:
        now = time.perf_counter()
        self._zero, self._last, self._glow = now, 0, 1.0
        self.tapped.emit(now)
        self.update()

    def _tick(self) -> None:
        self._glow *= 0.93
        if self.bpm:
            n = int((time.perf_counter() - self._zero) * self.bpm / 60)
            if n > self._last:
                if self._last >= 0 or n == 0:
                    self.beat.emit(n % self.beats)
                self._last, self._glow = n, 1.0 if n % self.beats == 0 else 0.6
        self.update()

    def mousePressEvent(self, _e: QMouseEvent) -> None:  # type: ignore[override]
        self.setFocus()
        self.tap()

    def keyPressEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        if e.key() == Qt.Key.Key_Space:
            if not e.isAutoRepeat():
                self.tap()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, r = QPointF(self.width() / 2, self.height() / 2), 58.0
        p.setPen(Qt.PenStyle.NoPen)
        for k in (3, 2, 1):
            p.setBrush(self._c("key", alpha=int(34 * self._glow)))
            p.drawEllipse(c, r + 16 * k * self._glow, r + 16 * k * self._glow)
        p.setBrush(self._c("key", alpha=int(120 + 135 * self._glow)))
        p.drawEllipse(c, r, r)
        p.setPen(self._c("on_key", "#faf6ef"))
        if self._theme is not None:
            p.setFont(self._theme.font("ui", 22 if self.bpm else 14))
        p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, f"{self.bpm:g}" if self.bpm else "敲這裡")
        p.end()


class SketchView(MelodyView):
    """看第一句；選「畫」的時候可以直接在上面畫線。"""

    drawn = Signal(list)

    def __init__(self, theme: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(theme, parent)
        self.drawing = False
        self._line: list[tuple[float, float]] = []
        self.setMinimumHeight(150)

    def _point(self, e: QMouseEvent) -> tuple[float, float]:
        at = e.position()
        return min(0.999, max(0.0, at.x() / self.width())), min(1.0, max(0.0, 1 - at.y() / self.height()))

    def mousePressEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        if self.drawing:
            self._line = [self._point(e)]
            self.show_melody(None)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        if self.drawing and self._line:
            (x0, y0), (x1, y1) = self._line[-1], self._point(e)
            n = max(1, int(abs(x1 - x0) * 60))
            self._line += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)]
            self.update()

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:  # type: ignore[override]
        if self.drawing and self._line:
            line, self._line = self._line, []
            self.drawn.emit(line)

    def paintEvent(self, e: Any) -> None:  # type: ignore[override]
        if not self._line:
            super().paintEvent(e)
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(self._c("key"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline([QPointF(x * self.width(), (1 - y) * self.height()) for x, y in self._line])
        p.end()


class CurveView(_Painted):
    """整首歌的起伏。上面畫線，下面一格一格是線分出來的段落。"""

    changed = Signal()
    POINTS = 96
    STRIP = 30

    def __init__(self, theme: ThemeManager | None, parent: QWidget | None = None) -> None:
        super().__init__(theme, parent)
        self.line: list[float | None] = [None] * self.POINTS
        self.parts: list[tuple[int, float]] = []
        self.turn = 0
        self._at: tuple[int, float] | None = None
        self.setMinimumHeight(250)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("畫出整首歌的起伏")

    def clear(self) -> None:
        self.line, self.parts, self.turn = [None] * self.POINTS, [], 0
        self.update()

    def full(self) -> list[float]:
        """沒畫到的地方，沿用最近畫過的高度。"""
        known = [i for i, y in enumerate(self.line) if y is not None]
        return [float(self.line[min(known, key=lambda k: abs(k - i))] or 0.0) for i in range(self.POINTS)] if known else []

    def _put(self, x: float, y: float) -> None:
        i = min(self.POINTS - 1, max(0, int(x / self.width() * self.POINTS)))
        v = min(0.999, max(0.0, 1 - y / (self.height() - self.STRIP)))
        a, va = self._at or (i, v)
        for k in range(min(a, i), max(a, i) + 1):
            self.line[k] = v if i == a else va + (v - va) * (k - a) / (i - a)
        self._at = (i, v)

    def mousePressEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        x, y = e.position().x(), e.position().y()
        if y > self.height() - self.STRIP:
            if self.parts:
                k = guide.scene_at(self.parts, x / self.width())
                self.turn = 0 if self.turn == k else k
                self.changed.emit()
        else:
            self._at = None
            self._put(x, y)
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        if self._at is not None:
            self._put(e.position().x(), e.position().y())
            self.update()

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:  # type: ignore[override]
        if self._at is not None:
            self._at = None
            self.parts = guide.scenes(self.full())
            self.turn = min(self.turn, len(self.parts))
            self.changed.emit()
            self.update()

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height() - self.STRIP
        pts = [QPointF((i + 0.5) / self.POINTS * w, (1 - y) * h) for i, y in enumerate(self.line) if y is not None]
        if not pts:
            p.setPen(self._c("muted"))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "從左邊開始畫，一筆畫到右邊")
        else:
            path = QPainterPath(QPointF(pts[0].x(), h))
            for q in pts:
                path.lineTo(q)
            path.lineTo(QPointF(pts[-1].x(), h))
            p.fillPath(path, self._c("key", alpha=40))
            p.setPen(QPen(self._c("key"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPolyline(pts)
        whole, x = sum(n for _, n in self.parts), 0.0
        for i, (_, n) in enumerate(self.parts, 1):
            cell = QRectF(x + 2, h + 4, n / whole * w - 4, self.STRIP - 6)
            on = i == self.turn
            p.setPen(QPen(self._c("rule2"), 1))
            if i > 1:
                p.drawLine(QPointF(x, 0), QPointF(x, h))
            p.setBrush(self._c("key") if on else self._c("chip", "#fdfaf5"))
            p.drawRoundedRect(cell, 6, 6)
            p.setPen(self._c("on_key", "#faf6ef") if on else self._c("muted"))
            text = str(i) if not on else next((t for t in ("沒想到的那一刻", "沒想到") if p.fontMetrics().horizontalAdvance(t) < cell.width() - 6), "!")
            p.drawText(cell, Qt.AlignmentFlag.AlignCenter, text)
            x += n / whole * w
        p.end()


class GuideDialog(QDialog):
    """write(畫面, 指令) 由主視窗提供；busy() 為真時不能用語言模型。關掉視窗只是收起來，做到一半的東西還在。"""

    _wondered = Signal(int, object)
    _hummed = Signal(object, str)

    def __init__(
        self, session: Any, write: Callable[[str, str], bool], theme_manager: ThemeManager | None = None, parent: QWidget | None = None,
        audio_input: Callable[..., Any] = AudioInput, busy: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("GuideDialog")
        self.setWindowTitle("一步一步做")
        self.resize(760, 610)
        self.session, self._write, self._theme, self._busy = session, write, theme_manager, busy
        self._audio_input = audio_input
        self._in: Any = None
        self._chunks: list[np.ndarray] = []
        self._rng = random.Random()
        self._asked = ""
        self._ticket = 0
        self.sound = KeySound(self)
        self.sound.failed.connect(self._say)
        if theme_manager is not None:
            theme_manager.apply_to(self)
        self._build()
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self._wondered.connect(self._show_wonder)
        self._hummed.connect(self._show_hummed)
        self.restart()

    # ── 版面 ──────────────────────────────────────────────────────────
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(34, 22, 34, 20)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.where = QLabel("")
        self.where.setObjectName("StatCaption")
        again = QPushButton("重新開始")
        again.setProperty("role", "tool")
        again.clicked.connect(self.restart)
        head.addWidget(self.where, 1)
        head.addWidget(again)
        lay.addLayout(head)
        self.title = QLabel("")
        self.title.setObjectName("EmptyTitle")
        self.title.setWordWrap(True)
        self.hint = QLabel("")
        self.hint.setObjectName("EmptySubtitle")
        self.hint.setWordWrap(True)
        lay.addWidget(self.title)
        lay.addWidget(self.hint)
        lay.addSpacing(6)
        self.pages = QStackedWidget()
        for make in (self._place_page, self._pulse_page, self._wonder_page, self._colour_page, self._seed_page,
                     self._grow_page, self._voice_page, self._curve_page):
            self.pages.addWidget(make())
        lay.addWidget(self.pages, 1)
        self.note = QLabel("")
        self.note.setObjectName("SettingsNote")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        foot = QHBoxLayout()
        self.back_btn = QPushButton("上一步")
        self.back_btn.clicked.connect(lambda: self.go(self.page - 1))
        self.skip_btn = QPushButton("這一步交給 Eunomos")
        self.skip_btn.setProperty("role", "tool")
        self.skip_btn.clicked.connect(self._skip)
        self.next_btn = QPushButton("下一步")
        self.next_btn.setProperty("role", "primary")
        self.next_btn.clicked.connect(self._next)
        for w in (self.back_btn, self.skip_btn, self.next_btn):
            w.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        foot.addStrut(48)
        foot.addWidget(self.back_btn)
        foot.addStretch(1)
        foot.addWidget(self.skip_btn)
        foot.addSpacing(8)
        foot.addWidget(self.next_btn)
        lay.addLayout(foot)

    @staticmethod
    def _well(inner: QWidget) -> QFrame:
        well = QFrame()
        well.setProperty("role", "well")
        lay = QVBoxLayout(well)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.addWidget(inner)
        return well

    @staticmethod
    def _page(*rows: Any, stretch: int = 0) -> QWidget:
        """直排；stretch 是要撐開的那一列，-1 是都不撐開，靠上放。"""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        for i, r in enumerate(rows):
            if isinstance(r, QWidget):
                lay.addWidget(r, int(i == stretch))
            else:
                lay.addLayout(r, int(i == stretch))
        if stretch < 0:
            lay.addStretch(1)
        return w

    def _writing(self, name: str) -> QPlainTextEdit:
        t = QPlainTextEdit()
        t.setObjectName("GuideText")
        t.setAccessibleName(name)
        t.setTabChangesFocus(True)
        t.textChanged.connect(self._refresh)
        t.setMaximumHeight(190)
        return t

    def _cards(self, items: list[tuple[str, str]], columns: int, click: Callable[[str], None]) -> tuple[QGridLayout, dict[str, QPushButton]]:
        grid, group, out = QGridLayout(), QButtonGroup(self), {}
        grid.setSpacing(2)
        for i, (key, text) in enumerate(items):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("role", "card" if columns == 3 else "")
            b.clicked.connect(lambda _c=False, k=key: click(k))
            group.addButton(b)
            grid.addWidget(b, i // columns, i % columns)
            out[key] = b
        return grid, out

    def _place_page(self) -> QWidget:
        self.place = self._writing("你看到的地方")
        row = QHBoxLayout()
        self.door_btn = QPushButton("想不到，問我一個問題")
        self.door_btn.clicked.connect(self._door)
        self.door = QLabel("")
        self.door.setObjectName("EmptySubtitle")
        self.door.setWordWrap(True)
        row.addWidget(self.door_btn)
        row.addWidget(self.door, 1)
        return self._page(self._well(self.place), row, stretch=-1)

    def _pulse_page(self) -> QWidget:
        self.pulse = PulseView(self._theme)
        self.pulse.tapped.connect(self._tap)
        self.pulse.beat.connect(self._tick)
        row = QHBoxLayout()
        cap = QLabel("每幾下會想踩重一點")
        cap.setObjectName("StatCaption")
        self.beats_pick = SegmentsWidget([(str(b), str(b)) for b in range(3, 8)], width=44)
        for b in self.beats_pick.buttons.values():
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.beats_pick.chosen.connect(self._set_beats)
        row.addStretch(1)
        row.addWidget(cap)
        row.addWidget(self.beats_pick)
        row.addStretch(1)
        return self._page(self.pulse, row)

    def _wonder_page(self) -> QWidget:
        self.answer = self._writing("你的回答")
        return self._page(self._well(self.answer), stretch=-1)

    def _colour_page(self) -> QWidget:
        grid, self.colour_cards = self._cards([(m, t) for t, m in guide.COLOURS], 3, self._set_colour)
        return self._page(grid, stretch=-1)

    def _seed_page(self) -> QWidget:
        self.seed_way = SegmentsWidget([("play", "彈"), ("draw", "畫"), ("hum", "哼")], width=60)
        self.seed_way.chosen.connect(self._set_seed_way)
        self.seed_view = SketchView(self._theme)
        self.seed_view.drawn.connect(self._drawn)
        self.pads = Pads(self._theme, self.sound)
        self.pads.pressed.connect(self._pad_down)
        self.pads.released.connect(self._pad_up)
        self.rec_btn = IconButton("record", "開始錄音", self._theme, size=42, color="on_key", role="primary", icon=22)
        self.rec_btn.setObjectName("HumRecBtn")
        self.rec_btn.clicked.connect(self._record)
        self.seed_listen, self.seed_clear = QPushButton("聽聽看"), QPushButton("重來")
        self.seed_listen.clicked.connect(lambda: self._hear(self.seed))
        self.seed_clear.clicked.connect(self._clear_seed)
        row = QHBoxLayout()
        row.addWidget(self.seed_way)
        row.addWidget(self.rec_btn)
        row.addStretch(1)
        for b in (self.seed_clear, self.seed_listen):
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            row.addWidget(b)
        row.addStrut(54)
        return self._page(self._well(self.seed_view), self.pads, row)

    def _grow_page(self) -> QWidget:
        self.phrase_view = MelodyView(self._theme)
        self.phrase_view.setMinimumHeight(150)
        grid, self.grow_cards = self._cards(list(guide.GROWTHS), 4, self._try)
        row = QHBoxLayout()
        self.drop_btn, self.whole_btn, self.keep_btn = QPushButton("拿掉最後一句"), QPushButton("從頭聽"), QPushButton("留下這一句")
        self.keep_btn.setProperty("role", "ton")
        self.drop_btn.clicked.connect(self._drop)
        self.whole_btn.clicked.connect(lambda: self._hear(self.tune()))
        self.keep_btn.clicked.connect(self._keep)
        row.addWidget(self.drop_btn)
        row.addWidget(self.whole_btn)
        row.addStretch(1)
        row.addWidget(self.keep_btn)
        return self._page(self._well(self.phrase_view), grid, row)

    def _voice_page(self) -> QWidget:
        grid, self.voice_cards = self._cards([(str(i), "") for i in range(VOICES)], 3, lambda i: self._set_voice(self.voices[int(i)]))
        row = QHBoxLayout()
        other = QPushButton("換一批")
        other.clicked.connect(self._other_voices)
        self.voice_pick = QComboBox()
        self.voice_pick.addItem("或自己選", "")
        for k in SINGERS:
            self.voice_pick.addItem(INSTRUMENTS[k].name, k)
        self.voice_pick.activated.connect(lambda _i: self.voice_pick.currentData() and self._set_voice(self.voice_pick.currentData()))
        row.addWidget(other)
        row.addStretch(1)
        row.addWidget(self.voice_pick)
        return self._page(grid, row, stretch=-1)

    def _curve_page(self) -> QWidget:
        self.curve = CurveView(self._theme)
        self.curve.changed.connect(self._refresh)
        row = QHBoxLayout()
        cap = QLabel("整首大約")
        cap.setObjectName("StatCaption")
        self.length = QComboBox()
        for text, s in LENGTHS:
            self.length.addItem(text, s)
        clear = QPushButton("重畫")
        clear.clicked.connect(lambda: (self.curve.clear(), self._refresh()))
        row.addWidget(cap)
        row.addWidget(self.length)
        row.addStretch(1)
        row.addWidget(clear)
        return self._page(self._well(self.curve), row)

    # ── 走一步 ────────────────────────────────────────────────────────
    def restart(self) -> None:
        w = self.session.wish
        self._ticket += 1
        self.page = 0
        self.bpm: float | None = w.bpm
        self.beats: int = w.beats or 4
        self.root: str = w.root or self._rng.choice(ROOTS)
        self.mode: str = w.mode
        self.lines: list[list[Note]] = []  # 第一句，以及留下來的每一句
        self.trial: list[Note] = []
        self.voice: str = w.lead
        self.question = self._rng.choice(guide.WONDERS)
        self.voices: list[str] = self._rng.sample(SINGERS, VOICES)
        self._taps: list[float] = []
        self._played: list[list[float]] = []
        self._asked = ""
        self.place.clear()
        self.answer.clear()
        self.door.clear()
        self.curve.clear()
        self.length.setCurrentIndex(1)
        self.pulse.bpm, self.pulse.beats = self.bpm, self.beats
        self.beats_pick.select(str(self.beats))
        self.seed_way.select("play")
        self._set_seed_way("play")
        for cards in (self.colour_cards, self.grow_cards, self.voice_cards):
            self._uncheck(cards)
        if self.mode:
            self.colour_cards[self.mode].setChecked(True)
        self.go(0)

    @staticmethod
    def _uncheck(cards: dict[str, QPushButton]) -> None:
        for b in cards.values():
            b.group().setExclusive(False)
            b.setChecked(False)
            b.group().setExclusive(True)

    @property
    def seed(self) -> list[Note]:
        return self.lines[0] if self.lines else []

    @property
    def key(self) -> tuple[str, str]:
        return self.root, self.mode or "minor"

    @property
    def tempo(self) -> float:
        return self.bpm or 84.0

    def tune(self) -> list[Note]:
        return guide.join(self.lines, self.beats) if self.lines else []

    def picture(self) -> str:
        """使用者自己的話，一個字都不改。"""
        parts = [" ".join(t.toPlainText().split()) for t in (self.place, self.answer)]
        return "，".join(p.rstrip("。，") for p in parts if p).replace('"', "”").replace("'", "’")

    def ready(self) -> bool:
        """這一頁做完了沒有。"""
        return (
            len(self.place.toPlainText().strip()) >= 2, self.bpm is not None, bool(self.answer.toPlainText().strip()), bool(self.mode),
            len(self.seed) >= 2, bool(self.lines), bool(self.voice), bool(self.curve.parts),
        )[self.page]

    def go(self, page: int) -> None:
        self._stop_record()
        self.sound.stop()
        page = 4 if page == 5 and not self.lines else page  # 沒有第一句，就沒有下一句可以接
        self.page = max(0, min(len(PAGES) - 1, page))
        self.pages.setCurrentIndex(self.page)
        title, hint = PAGES[self.page]
        self.where.setText(f"第 {self.page + 1} 步，共 {len(PAGES)} 步")
        self.title.setText(title or self.question)
        self.hint.setText(hint)
        self._say("")
        self.pulse.run(self.page == 1 and self.isVisible())
        self.back_btn.setVisible(self.page > 0)
        self.next_btn.setText("寫成歌" if self.page == len(PAGES) - 1 else "下一步")
        if self.page == 1:
            self.sound.warm()
            self._wonder()
            self._tempo_note()
        elif self.page == 3 and self.mode:
            self._name_colour()
        elif self.page == 4:
            self.pads.set_scale(guide.ladder(*self.key))
            midi = self.pads.open_midi()
            self._say(f"用滑鼠、電腦鍵盤的 A 到 L，或「{midi}」彈都可以。" if midi else "用滑鼠，或電腦鍵盤的 A 到 L 彈都可以。")
            self._show_seed()
        elif self.page == 5:
            self._show_phrase()
        elif self.page == 6:
            self._show_voices()
        focus = {0: self.place, 1: self.pulse, 2: self.answer, 4: self.pads}.get(self.page)
        if focus is not None:
            focus.setFocus()
        self._refresh()

    def _next(self) -> None:
        if not self.ready():
            return
        self.go(self.page + 1) if self.page < len(PAGES) - 1 else self.finish()

    def _skip(self) -> None:
        """這一步交給 Eunomos。速度和調要先有，後面才彈得下去，所以現在就替他選好並且說出來。"""
        p = self.page
        if p == 0:
            self.place.clear()
        elif p == 1:
            self.bpm, self._taps = float(self._rng.randint(58, 124)), []
        elif p == 2:
            self.answer.clear()
        elif p == 3:
            self.mode = self._rng.choice([m for _, m in guide.COLOURS])
        elif p == 4:
            self._clear_seed()
        elif p == 5:
            self.lines, self.trial = self.lines[:1], []
        elif p == 6:
            self.voice = ""
        elif p == 7:
            self.curve.clear()
            self.finish()
            return
        self.go(6 if p == 4 else p + 1)
        if p == 1:
            self._say(f"Eunomos 選了每分鐘 {self.bpm:g} 拍。")
        elif p == 3:
            self._say(f"Eunomos 選了{MODE_NAMES[self.mode]}。用滑鼠，或電腦鍵盤的 A 到 L 彈都可以。")

    def _refresh(self) -> None:
        if not hasattr(self, "page"):
            return  # 還在建立版面
        self.next_btn.setEnabled(self.ready())
        for w in (self.seed_listen, self.seed_clear):
            w.setEnabled(bool(self.seed))
        self.keep_btn.setEnabled(bool(self.trial))
        self.drop_btn.setEnabled(len(self.lines) > 1)
        for b in self.grow_cards.values():
            b.setEnabled(len(self.lines) < MOST_LINES)

    def _say(self, text: str) -> None:
        self.note.setText(text)

    def _hear(self, notes: list[Note], key: str = "piano") -> None:
        self.sound.phrase(notes, self.tempo, key)

    # ── 1 地方 ──
    def _door(self) -> None:
        self.door.setText(self._rng.choice([d for d in guide.DOORS if d != self.door.text()]))
        self.place.setFocus()

    # ── 2 心跳 ──
    def _tap(self, t: float) -> None:
        if self._taps and t - self._taps[-1] > 3:
            self._taps = []
        self._taps.append(t)
        self.sound.on(48, 80)
        bpm = guide.tempo(self._taps)
        if bpm:
            self.bpm = self.pulse.bpm = bpm
            self._tempo_note()
        else:
            self._say("再敲幾下。")
        self._refresh()

    def _tempo_note(self) -> None:
        self.pulse.bpm = self.bpm
        if self.bpm:
            self._say(f"每分鐘 {self.bpm:g} 拍。覺得太快或太慢，就再敲一次。")

    def _tick(self, n: int) -> None:
        self.sound.on(48 if n == 0 else 60, 78 if n == 0 else 46)

    def _set_beats(self, text: str) -> None:
        self.beats = self.pulse.beats = int(text)
        self.lines, self.trial, self._played = self.lines[:1], [], []  # 小節變了，接的句子要重新接
        self.pulse.setFocus()

    # ── 3 追問 ──
    def _wonder(self) -> None:
        """他敲速度的時候，語言模型在背景想一個只屬於這個畫面的問題。"""
        text = " ".join(self.place.toPlainText().split())
        if not text or text == self._asked or self._busy() or self.session.runtime.missing():
            return
        self._asked = text
        self._ticket += 1
        ticket, seed = self._ticket, self._rng.randrange(1, 2**30)

        def work() -> None:
            try:
                lm = self.session.runtime.language()
                d = idea.wonder(lm, speak.hear(lm, text), seed)
                speak.explain(lm, [str(d["question"])])
                self._wondered.emit(ticket, d)
            except Exception:  # 想不出來就用原本的問題，不打斷他
                pass

        threading.Thread(target=work, daemon=True).start()

    def _show_wonder(self, ticket: int, d: Any) -> None:
        if ticket != self._ticket or (self.page == 2 and self.answer.toPlainText().strip()):
            return
        self.question = str(d["question"]).strip()
        picks = [k for k in dict.fromkeys(d["voices"]) if k in SINGERS]
        self.voices = (picks + [k for k in self.voices if k not in picks])[:VOICES]
        if self.page == 2:
            self.title.setText(self.question)

    # ── 4 光 ──
    def _set_colour(self, mode: str) -> None:
        if mode != self.mode and self.lines:
            self.lines, self.trial = [], []
        self.mode = mode
        self.sound.phrase(guide.taste_of(self.root, mode, self._rng), 76)
        self._name_colour()
        self._refresh()

    def _name_colour(self) -> None:
        self._say(f"音樂裡叫它「{MODE_NAMES[self.mode]}」。")

    # ── 5 第一句 ──
    def _set_seed_way(self, way: str) -> None:
        self._stop_record()
        self.seed_view.drawing = way == "draw"
        self.seed_view.setCursor(Qt.CursorShape.CrossCursor if way == "draw" else Qt.CursorShape.ArrowCursor)
        self.seed_view.hint = {"play": "彈了就會出現在這裡", "draw": "在這裡畫一條線，高低就是音的高低", "hum": "按圓鈕開始哼，再按一次停"}[way]
        self.pads.setVisible(way == "play")
        self.rec_btn.setVisible(way == "hum")
        if way == "play":
            self.pads.setFocus()
        self.seed_view.update()

    def _pad_down(self, pitch: int, t: float) -> None:
        if self._played and t - max(n[2] or n[1] for n in self._played) > 2.5:
            self._played = []  # 停了一下才又彈，就是想重新說一次
        self._played.append([pitch, t, 0.0])

    def _pad_up(self, pitch: int, t: float) -> None:
        note = next((n for n in reversed(self._played) if n[0] == pitch and not n[2]), None)
        if note is None:
            return
        note[2] = max(note[1] + 0.05, t)
        done = [(int(p), a, b) for p, a, b in self._played if b]
        self._take(guide.from_keys(done, self.tempo, self.beats, self.key))

    def _drawn(self, line: list[tuple[float, float]]) -> None:
        m = guide.from_line(line, self.tempo, self.beats, self.key)
        if m is not None:
            self._take(m)
            self._hear(self.seed)

    def _take(self, m: Melody) -> None:
        self.lines, self.trial = [m.notes], []
        self._show_seed()
        self._refresh()

    def _show_seed(self) -> None:
        self.seed_view.show_melody(self._melody(self.seed))

    def _melody(self, notes: list[Note]) -> Melody | None:
        return Melody(notes, self.tempo, self.beats, *self.key, 0.0, exact=True) if notes else None

    def _clear_seed(self) -> None:
        self.lines, self.trial, self._played = [], [], []
        self._show_seed()
        self.pads.setFocus()
        self._refresh()

    def _record(self) -> None:
        if self._in is not None:
            self._stop_record(use=True)
            return
        self._chunks = []

        def heard(_t: float, x: np.ndarray) -> None:
            self._chunks.append(x)

        self.sound.stop()
        try:
            self._in = self._audio_input(SR, heard, rec_settings()["input"])
        except Exception as exc:  # 沒有麥克風，或系統沒給權限
            self._say(f"打不開麥克風：{exc}")
            return
        self.rec_btn.set_icon("stop")
        self._say("正在聽，哼完再按一次圓鈕。錄音只留在這台電腦上。")

    def _stop_record(self, use: bool = False) -> None:
        port, self._in = self._in, None
        if port is None:
            return
        port.close()
        self.rec_btn.set_icon("record")
        if not use or not self._chunks:
            return
        self._say("正在整理你哼的旋律。")
        x, args = np.concatenate(self._chunks, axis=1), (self.tempo, self.beats, self.key)

        def work() -> None:
            try:
                self._hummed.emit(hum.tidy(hum.listen(x, SR), *args), "")
            except hum.HumError as exc:
                self._hummed.emit(None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _show_hummed(self, m: Any, error: str) -> None:
        if m is None:
            self._say(error)
        elif self.page == 4:
            self._take(m)
            self._say(f"聽到 {len(m.notes)} 個音，已經放進你選的光裡。")
            self._hear(self.seed)

    # ── 6 接下去 ──
    def _show_phrase(self) -> None:
        self.phrase_view.fresh = sum(guide.span(p, self.beats) for p in self.lines) * self.beats if self.trial else 1e9
        self.phrase_view.show_melody(self._melody(guide.join([*self.lines, *([self.trial] if self.trial else [])], self.beats) if self.lines else []))
        n = len(self.lines)
        self._say("現在有第一句。" if n == 1 else f"現在有 {n} 句。" + ("夠了，可以往下走。" if n == MOST_LINES else ""))

    def _try(self, how: str) -> None:
        old = self.trial
        for _ in range(6):  # 再按一次同一張，盡量給不一樣的
            self.trial = guide.grow(self.seed, how, *self.key, self.beats, self._rng)
            if self.trial != old:
                break
        self._show_phrase()
        self._hear(guide.join([self.lines[-1], self.trial], self.beats))  # 從上一句開始聽，才知道接得順不順
        self._refresh()

    def _keep(self) -> None:
        if self.trial and len(self.lines) < MOST_LINES:
            self.lines.append(self.trial)
        self.trial = []
        self._uncheck(self.grow_cards)
        self._show_phrase()
        self._refresh()

    def _drop(self) -> None:
        if len(self.lines) > 1:
            self.lines.pop()
        self.trial = []
        self._show_phrase()
        self._refresh()

    # ── 7 誰來唱 ──
    def _show_voices(self) -> None:
        self._uncheck(self.voice_cards)
        for i, k in enumerate(self.voices):
            self.voice_cards[str(i)].setText(INSTRUMENTS[k].name)
            self.voice_cards[str(i)].setChecked(k == self.voice)
        self.voice_pick.setCurrentIndex(max(0, self.voice_pick.findData(self.voice)))

    def _other_voices(self) -> None:
        self.voices = self._rng.sample([k for k in SINGERS if k not in self.voices], VOICES)
        self._show_voices()

    def _set_voice(self, key: str) -> None:
        self.voice = key
        self._show_voices()
        inst = INSTRUMENTS[key]
        notes = self.tune() or guide.taste_of(self.root, self.key[1], self._rng)[2:]
        m = self._melody(notes)
        assert m is not None
        self._hear(m.into_range(inst.low, inst.high).notes, key)
        self._refresh()

    # ── 寫成歌 ──
    def script(self) -> str:
        """他決定的每一件事都是一行指令。"""
        out, after = [], []
        tune = self.tune()
        if tune:
            items, at = [], 0.0
            for n in tune:
                if n.start - at > 1e-6:
                    items.append(key_text(None, n.start - at))
                items.append(key_text(n.pitch, n.dur))
                at = n.end
            out += ["hum notes " + " ".join(items), f"hum bpm {self.tempo:g}", f"hum beats {self.beats}", f"hum key {self.key[0]} {self.key[1]}"]
        else:
            for name, value in (("bpm", f"{self.bpm:g}" if self.bpm else ""), ("beats", str(self.beats)), ("key", f"{self.root} {self.mode}" if self.mode else "")):
                if value:
                    out.append(f"song want {name} {value}")
                    after.append(name)
        want = [("lead", self.voice), ("length", str(self.length.currentData()))]
        if self.curve.parts:
            want.append(("curve", ",".join(f"{e}:{n:g}" for e, n in self.curve.parts)))
            if self.curve.turn:
                want.append(("turn", str(self.curve.turn)))
        for name, value in want:
            if value:
                out.append(f"song want {name} {value}")
                after.append(name)
        said = self.picture()
        if said:
            out.append(f'{"hum" if tune else "song"} mine "{said}"')
        else:  # 一句話都沒寫：整首交給 Eunomos
            out += ["song fresh", *(["hum tune"] if tune else []), "song auto"]
        out += [f"song want {name} auto" for name in after]  # 這些只屬於這一首
        return "\n".join([*out, "song write", "balance", "run"])

    def finish(self) -> None:
        if self._write(self.picture(), self.script()):
            self.restart()
            self.hide()
        else:
            self._say("Eunomos 正在忙，等它做完再按一次。")

    # ── 視窗 ──
    def showEvent(self, e: Any) -> None:  # type: ignore[override]
        super().showEvent(e)
        self.sound.warm()  # 走到要彈的那一頁時，琴已經準備好了
        self.pulse.run(self.page == 1)

    def hideEvent(self, e: Any) -> None:  # type: ignore[override]
        self._stop_record()
        self.pulse.run(False)
        self.pads.close_midi()
        self.sound.close()
        super().hideEvent(e)
