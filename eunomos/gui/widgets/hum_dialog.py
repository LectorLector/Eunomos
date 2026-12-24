"""給一段旋律：用哼的、照節奏彈，或一個音一個音放。修一修，再發展成歌或放進目前的歌。

錄音只存在 Eunomos 自己的暫存資料夾，辨識也在這台電腦上做。每個修正都是一條 `hum …` 指令。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from eunomos.ai.hum import Melody
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.plan import MODE_NAMES, ROOTS
from eunomos.console.record_commands import rec_settings
from eunomos.engine.midi_edit import pitch_name
from eunomos.engine.recorder import AudioInput
from eunomos.gui.theme import ThemeManager, repolish
from eunomos.gui.widgets.icons import IconButton
from eunomos.gui.widgets.keys import KeySound, Piano, key_text
from eunomos.gui.widgets.flow_cards import AUTO
from eunomos.gui.widgets.segments import SegmentsWidget

SR = 48000
LONGEST_S = 60.0
STEPS = (("1/4", 1.0), ("1/8", 0.5), ("1/16", 0.25))
WAYS = [("hum", "哼"), ("play", "彈"), ("step", "一個一個放")]
NOTE_LENGTHS = (("四拍", 4.0), ("兩拍", 2.0), ("一拍半", 1.5), ("一拍", 1.0), ("半拍", 0.5), ("四分之一拍", 0.25))
PAUSE_S = 2.0  # 彈到一半停下來想，最多算這麼長的休息


class MelodyView(QWidget):
    """整理好的旋律（實心），後面淡淡的線是原本哼的音高。"""

    KEYS = 40

    def __init__(self, theme: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.melody: Melody | None = None
        self.head: float | None = None  # 播放到第幾拍
        self.level = 0.0
        self.recording = False
        self.fresh = 1e9  # 從第幾拍開始是還沒留下來的，用另一個顏色
        self.hint = "用「噠」或「嗚」哼最清楚"
        self._levels: list[float] = []
        self.setMinimumHeight(190)

    def show_melody(self, m: Melody | None) -> None:
        self.melody, self.recording, self._levels = m, False, []
        self.update()

    def push_level(self, level: float) -> None:
        self.recording = True
        self._levels.append(level)
        self.update()

    def _c(self, key: str, fallback: str = "#8e8174") -> QColor:
        return self._theme.color(key, fallback) if self._theme is not None else QColor(fallback)

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        if self.recording:
            self._paint_levels(p, w, h)
        elif self.melody is not None and self.melody.notes:
            self._paint_notes(p, self.melody, w, h)
        else:
            p.setPen(self._c("muted"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
        p.end()

    def _paint_levels(self, p: QPainter, w: int, h: int) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._c("key"))
        shown = self._levels[-(w // 4):]
        for i, a in enumerate(shown):
            tall = max(1.5, min(1.0, a * 2.2) * (h / 2 - 12))
            p.drawRoundedRect(QRectF(i * 4, h / 2 - tall, 2, 2 * tall), 1, 1)

    def _paint_notes(self, p: QPainter, m: Melody, w: int, h: int) -> None:
        low, high = min(n.pitch for n in m.notes) - 2, max(n.pitch for n in m.notes) + 2
        beats = m.bars * m.beats
        row = h / (high - low + 1)
        x = lambda b: self.KEYS + b / beats * (w - self.KEYS - 4)  # noqa: E731
        y = lambda pitch: (high - pitch) * row  # noqa: E731
        if self._theme is not None:
            p.setFont(self._theme.font("mono", 11))
        for b in range(beats + 1):
            p.setPen(QPen(self._c("rule2" if b % m.beats == 0 else "rule"), 1))
            p.drawLine(int(x(b)), 0, int(x(b)), h)
        last = -99.0
        for pitch in sorted({n.pitch for n in m.notes}, reverse=True):
            if y(pitch) - last >= 13:
                p.setPen(self._c("muted"))
                p.drawText(QRectF(0, y(pitch) + row / 2 - 8, self.KEYS - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, pitch_name(pitch))
                last = y(pitch)
        faint = self._c("faint")
        faint.setAlpha(120)
        p.setPen(QPen(faint, 1.4))
        t0 = m.raw[0].start if m.raw else 0.0
        for i, r in enumerate(m.raw):
            a, b = (r.start - t0) * m.bpm / 60, (r.end - t0) * m.bpm / 60
            if m.uneven and i < len(m.notes):  # 每一句各自對過拍子，照整理好的位置畫
                a, b = m.notes[i].start, m.notes[i].start + b - a
            yy = y(r.pitch + m.moved) + row / 2
            p.drawLine(int(x(a)), int(yy), int(min(w, x(b))), int(yy))
        if len(m.phrases) > 1:  # 每一句從哪裡開始
            p.setPen(QPen(self._c("key"), 1.4, Qt.PenStyle.DashLine))
            for k, phrase in enumerate(m.phrases, 1):
                at = int(x(phrase[0].start))
                p.drawLine(at, 0, at, h)
                p.drawText(QRectF(at + 4, 1, 40, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(k))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._c("group_keys"))
        tall = max(5.0, min(row - 1.5, 12.0))
        for n in m.notes:
            p.setBrush(self._c("key" if n.start >= self.fresh else "group_keys"))
            p.drawRoundedRect(QRectF(x(n.start) + 1, y(n.pitch) + (row - tall) / 2, max(4.0, x(n.end) - x(n.start) - 2), tall), 2.5, 2.5)
        if self.head is not None and self.head <= beats:
            p.setBrush(self._c("key"))
            p.drawRoundedRect(QRectF(x(self.head) - 1.5, 0, 3, h), 1.5, 1.5)


class HumDialog(QDialog):
    """run(script) 由主視窗提供：在背景跑指令，做完後主視窗呼叫 `refresh`。"""

    def __init__(
        self, session: Any, run: Callable[[str], Any], theme_manager: ThemeManager | None = None, parent: QWidget | None = None,
        audio_input: Callable[..., Any] = AudioInput,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("HumDialog")
        self.setWindowTitle("給一段旋律")
        self.resize(680, 600)
        self.session, self._run, self._theme = session, run, theme_manager
        self._audio_input = audio_input
        self.midi_name = ""
        self._in: Any = None
        self._chunks: list[np.ndarray] = []
        self._level = 0.0
        self._started = 0.0
        self._suppress = False
        self.way, self.joining = "hum", False
        self._played: list[list[float]] = []  # [音高, 按下, 放開]，秒
        self._idle = 0.0  # 扣掉停下來想的時間
        self._items: list[tuple[int | None, float]] = []  # 一個一個放的（音高, 幾拍）
        self.sound = KeySound(self)
        self.sound.failed.connect(lambda t: self._say(t, "clip"))
        if theme_manager is not None:
            theme_manager.apply_to(self)
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self.sound.started.connect(self._playing)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)  # 在琴鍵上按 Enter 不會誤觸別的按鈕
        self.set_way("hum")

    # ── 版面 ──────────────────────────────────────────────────────────
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 18)
        lay.setSpacing(8)
        title = QLabel("給一段旋律")
        title.setObjectName("ProjectBadge")
        self.status = QLabel("")
        self.status.setObjectName("SettingsNote")
        self.status.setWordWrap(True)
        head = QHBoxLayout()
        self.ways = SegmentsWidget(WAYS, width=84)
        self.ways.chosen.connect(self.set_way)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.ways)
        lay.addLayout(head)
        lay.addWidget(self.status)

        well = QFrame()
        well.setProperty("role", "well")
        wl = QVBoxLayout(well)
        wl.setContentsMargins(4, 0, 4, 0)
        self.view = MelodyView(self._theme)
        wl.addWidget(self.view)
        lay.addWidget(well, 1)

        self.keys = Piano(self._theme, self.sound)
        self.keys.pressed.connect(self._key_down)
        self.keys.released.connect(self._key_up)
        lay.addWidget(self.keys)

        row = QHBoxLayout()
        row.setSpacing(2)
        self.rec_btn = IconButton("record", "錄音", self._theme, color="on_key", role="primary", text="開始哼")
        self.rec_btn.setObjectName("HumStartBtn")
        self.rec_btn.clicked.connect(self.toggle_record)
        self.file_btn = QPushButton("用現成的錄音檔")
        self.file_btn.clicked.connect(self._pick_file)
        self.listen_btn = IconButton("play", "聽整理好的旋律", self._theme, text="聽聽看")
        self.listen_btn.clicked.connect(self.listen)
        row.addStrut(48)
        row.addWidget(self.rec_btn)
        row.addWidget(self.file_btn)
        self.length = QComboBox()
        for name, value in NOTE_LENGTHS:
            self.length.addItem(name, value)
        self.length.setCurrentIndex(3)
        self.length.setToolTip("下一個音要多長")
        self.length.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.length.activated.connect(lambda _i: self.keys.setFocus())
        self.rest_btn, self.back_btn, self.again_btn = QPushButton("休息"), QPushButton("退一個"), QPushButton("重來")
        self.rest_btn.clicked.connect(lambda: self._put(None))
        self.back_btn.clicked.connect(self._take_back)
        self.again_btn.clicked.connect(self._start_over)
        self.lower_btn, self.higher_btn = QPushButton("琴鍵低八度"), QPushButton("琴鍵高八度")
        self.lower_btn.clicked.connect(lambda: self.keys.shift(-1))
        self.higher_btn.clicked.connect(lambda: self.keys.shift(1))
        for w in (self.length, self.rest_btn, self.back_btn, self.again_btn, self.lower_btn, self.higher_btn):
            if w is not self.length:
                w.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # 用滑鼠按這些鈕時，琴鍵還是聽得到電腦鍵盤
            row.addWidget(w)
        self.fix_btn = QPushButton("修正")
        self.fix_btn.setToolTip("聽錯的地方在這裡改：調、速度、拍子、音高")
        self.fix_btn.setCheckable(True)
        self.fix_btn.toggled.connect(self._show_fix)
        row.addStretch(1)
        row.addWidget(self.fix_btn)
        row.addWidget(self.listen_btn)
        lay.addLayout(row)

        self.fix = QWidget()
        grid = QHBoxLayout(self.fix)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        def caption(text: str) -> None:
            c = QLabel(text)
            c.setObjectName("StatCaption")
            grid.addWidget(c)

        self.root, self.mode, self.beats, self.step = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        self.root.addItems(list(ROOTS))
        for m, name in MODE_NAMES.items():
            self.mode.addItem(name, m)
        for b in range(3, 8):
            self.beats.addItem(f"{b} 拍", b)
        for name, value in STEPS:
            self.step.addItem(name, value)
        self.first = QComboBox()
        self.first.setToolTip("旋律不是從第一拍開始的時候改這裡")
        self.bpm = QSpinBox()
        self.bpm.setRange(40, 200)
        self.bpm.setKeyboardTracking(False)
        caption("調")
        grid.addWidget(self.root)
        grid.addWidget(self.mode)
        caption("速度")
        grid.addWidget(self.bpm)
        caption("一小節")
        grid.addWidget(self.beats)
        caption("第一個音在")
        grid.addWidget(self.first)
        caption("最短的音")
        grid.addWidget(self.step)
        grid.addStretch(1)
        self.root.activated.connect(self._set_key)
        self.mode.activated.connect(self._set_key)
        self.bpm.valueChanged.connect(lambda v: self._tweak(f"hum bpm {v}"))
        self.beats.activated.connect(lambda _i: self._tweak(f"hum beats {self.beats.currentData()}"))
        self.first.activated.connect(lambda _i: self._tweak(f"hum start {self.first.currentData():g}"))
        self.step.activated.connect(lambda _i: self._tweak(f"hum step {self.step.currentText()}"))
        lay.addWidget(self.fix)
        self.fix.hide()

        self.moves = QWidget()
        ml = QHBoxLayout(self.moves)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        c = QLabel("音高")
        c.setObjectName("StatCaption")
        ml.addWidget(c)
        ml.addSpacing(4)
        self.move_btns: list[QPushButton] = []
        for text, by in (("低八度", -12), ("低半音", -1), ("高半音", 1), ("高八度", 12)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, n=by: self._tweak(f"hum move {n:+d}"))
            self.move_btns.append(b)
            ml.addWidget(b)
        ml.addStretch(1)
        lay.addWidget(self.moves)
        self.moves.hide()

        self.use = QWidget()
        ul = QHBoxLayout(self.use)
        ul.setContentsMargins(0, 0, 0, 0)
        ul.setSpacing(4)
        self.wish = QLineEdit()
        self.wish.setPlaceholderText("想要什麼樣的歌（可以不填）")
        self.wish.returnPressed.connect(self._grow)
        self.grow_btn = QPushButton("寫成歌")
        self.grow_btn.setProperty("role", "primary")
        self.grow_btn.clicked.connect(self._grow)
        ul.addWidget(self.wish, 1)
        ul.addWidget(self.grow_btn)
        lay.addWidget(self.use)

        self.place = QWidget()
        pl = QHBoxLayout(self.place)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        cap = QLabel("或放進目前的歌")
        cap.setObjectName("StatCaption")
        self.track = QComboBox()
        self.at = QSpinBox()
        self.at.setRange(1, 999)
        self.at.setPrefix("第 ")
        self.at.setSuffix(" 小節")
        self.place_btn = QPushButton("放進去")
        self.place_btn.clicked.connect(self._place)
        pl.addWidget(cap)
        pl.addWidget(self.track)
        pl.addWidget(self.at)
        pl.addWidget(self.place_btn)
        pl.addStretch(1)
        lay.addWidget(self.place)

    def _show_fix(self, on: bool) -> None:
        self.fix.setVisible(on)
        self.moves.setVisible(on)

    def set_joining(self, on: bool) -> None:
        """正在挑旋律的時候給的，放進去一起挑；其他時候直接寫成歌。"""
        self.joining = on
        self.wish.setVisible(not on)
        self.grow_btn.setText("放進去一起選" if on else "寫成歌")

    # ── 三種輸入 ──────────────────────────────────────────────────────
    def set_way(self, way: str) -> None:
        if self._in is not None:
            self.stop_record()
        self.way = way
        self.ways.select(way)
        for w, ways in ((self.rec_btn, ("hum",)), (self.file_btn, ("hum",)), (self.keys, ("play", "step")), (self.length, ("step",)),
                        (self.rest_btn, ("step",)), (self.back_btn, ("step",)), (self.again_btn, ("play", "step")),
                        (self.lower_btn, ("play", "step")), (self.higher_btn, ("play", "step"))):
            w.setVisible(way in ways)
        self.view.hint = {
            "hum": "用「噠」或「嗚」哼最清楚",
            "play": "直接彈，節奏會跟著你",
            "step": "先選長短，再按一個鍵，就放進一個音",
        }[way]
        self._played, self._items, self._idle = [], [], 0.0
        if way != "hum":
            self.sound.warm()
            self.midi_name = self.keys.open_midi()
            self.keys.setFocus()
        else:
            self.keys.close_midi()
        self.refresh()

    def _key_down(self, pitch: int, t: float) -> None:
        if self.way == "step":
            self._put(pitch)
            return
        if self._played:
            last = max(n[2] or n[1] for n in self._played)
            self._idle += max(0.0, t - self._idle - last - PAUSE_S)
        self._played.append([pitch, t - self._idle, 0.0])

    def _key_up(self, pitch: int, t: float) -> None:
        if self.way != "play":
            return
        note = next((n for n in reversed(self._played) if n[0] == pitch and not n[2]), None)
        if note is None:
            return
        note[2] = max(note[1] + 0.05, t - self._idle)
        done = sorted((n for n in self._played if n[2]), key=lambda n: n[1])
        zero = done[0][1]
        # 旋律一次只有一個音：下一個音按下去時，前一個就算放開了
        ends = [min(n[2], m[1]) for n, m in zip(done, done[1:])] + [done[-1][2]]
        words = [f"{pitch_name(int(n[0]))}@{n[1] - zero:.3f}-{e - zero:.3f}" for n, e in zip(done, ends) if e - n[1] >= 0.03]
        if words:
            self._do("hum played " + " ".join(words))

    def _put(self, pitch: int | None) -> None:
        if pitch is None and not self._items:
            return
        self._items.append((pitch, float(self.length.currentData())))
        self._write_items()

    def _take_back(self) -> None:
        if self._items:
            self._items.pop()
            self._write_items()

    def _write_items(self) -> None:
        if any(p is not None for p, _ in self._items):
            self._do("hum notes " + " ".join(key_text(p, d) for p, d in self._items))
        else:
            self._start_over()

    def _start_over(self) -> None:
        self._played, self._items, self._idle = [], [], 0.0
        self.session.hummed = None
        self.refresh()

    def _do(self, script: str) -> None:
        try:
            self.session.execute_script(script)
        except Exception as exc:
            self.refresh(str(exc))
            return
        self.refresh()

    # ── 狀態 ──────────────────────────────────────────────────────────
    @property
    def melody(self) -> Melody | None:
        return self.session.hummed

    def refresh(self, error: str = "") -> None:
        """指令做完後更新畫面。"""
        m = self.melody
        self._suppress = True
        self.view.show_melody(m)
        for w in (self.fix, self.moves, self.use, self.place, self.listen_btn, self.fix_btn):
            w.setEnabled(m is not None)
        if (self.rec_btn.property("role") == "primary") != (m is None):  # 有旋律以後，主要的按鈕換成「寫成歌」
            self.rec_btn.setProperty("role", "primary" if m is None else "")
            self.rec_btn.set_icon("record", "on_key" if m is None else "text2")
            repolish(self.rec_btn)
        if m is not None:
            self.root.setCurrentText(m.root)
            self.mode.setCurrentIndex(self.mode.findData(m.mode))
            self.bpm.setValue(round(m.bpm))
            self.beats.setCurrentIndex(self.beats.findData(m.beats))
            self.step.setCurrentIndex(self.step.findData(m.step))
            self.first.clear()
            for k in range(2 * m.beats):
                self.first.addItem(f"第 {1 + k / 2:g} 拍", 1 + k / 2)
            self.first.setCurrentIndex(max(0, round(2 * m.first)))
            self.step.setEnabled(not m.exact)
        tracks = [t for t in (self.session.recipe or {}).get("tracks", []) if t["instrument_type"] in ("sound", "vst3")]
        now = self.track.currentData()
        self.track.clear()
        for t in tracks:
            inst = INSTRUMENTS.get(str(t.get("sound") or ""))
            self.track.addItem(inst.name if inst else t["id"], t["id"])
        self.track.setCurrentIndex(max(0, self.track.findData(now)))
        self.place.setVisible(bool(tracks))
        self._suppress = False
        if error:
            self._say(error, "clip")
        elif m is not None:
            self._say(f"{'放了' if m.exact else '聽到'} {len(m.notes)} 個音，{m.bars} 小節。")
        elif self.way == "hum":
            self._say("哼一段，Eunomos 會用它寫一首歌。錄音只留在這台電腦上。")
        else:
            midi = f"「{self.midi_name}」也接好了。" if self.midi_name else "接上 MIDI 鍵盤再打開這個視窗，也可以用它彈。"
            self._say(f"用滑鼠按琴鍵，或用電腦鍵盤的 Z 到 M、Q 到 U。{midi}")

    def _say(self, text: str, state: str = "") -> None:
        self.status.setText(text)
        color = self._theme.color(state).name() if state and self._theme is not None else ""
        self.status.setStyleSheet(f"color: {color};" if color else "")

    def set_busy(self, busy: bool) -> None:
        for w in (self.rec_btn, self.file_btn, self.grow_btn, self.place_btn):
            w.setEnabled(not busy)
        if busy:
            self._say("正在聽你哼的旋律")

    # ── 錄音 ──────────────────────────────────────────────────────────
    @property
    def recording(self) -> bool:
        return self._in is not None

    def toggle_record(self) -> None:
        self.stop_record() if self.recording else self.start_record()

    def start_record(self) -> None:
        self._chunks, self._level = [], 0.0

        def heard(_t: float, x: np.ndarray) -> None:
            self._chunks.append(x)
            self._level = float(np.max(np.abs(x), initial=0.0))

        try:
            self._in = self._audio_input(SR, heard, rec_settings()["input"])
        except Exception as exc:  # 沒有麥克風、被別的程式占用、系統沒給權限
            self._say(f"打不開麥克風：{exc}", "clip")
            return
        self._started = time.monotonic()
        self.view.show_melody(None)
        self.rec_btn.set_icon("stop")
        self.rec_btn.setText("哼完了")
        self._timer.start()

    def stop_record(self) -> None:
        if self._in is None:
            return
        self._in.close()
        self._in = None
        self._timer.stop()
        self.rec_btn.set_icon("record")
        self.rec_btn.setText("重新哼")
        if not self._chunks:
            self.refresh("沒有錄到聲音，請檢查麥克風")
            return
        path = Path(self.session.workspace_dir) / "hum.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.concatenate(self._chunks, axis=1).T, SR, subtype="FLOAT")
        self._listen_to(path)

    def _tick(self) -> None:
        if self.recording:
            past = time.monotonic() - self._started
            self.view.push_level(self._level)
            self._say(f"正在錄音 {past:.0f} 秒")
            if past >= LONGEST_S:
                self.stop_record()
        elif self.view.head is not None and self.melody is not None:
            self.view.head = (time.monotonic() - self._started) * self.melody.bpm / 60
            if self.view.head > self.melody.bars * self.melody.beats:
                self._stop_listening()
            self.view.update()

    def _pick_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "選一段哼唱", "", "錄音 (*.wav *.mp3 *.flac *.ogg *.aiff)")
        if f:
            self._listen_to(Path(f))

    def _listen_to(self, path: Path) -> None:
        self.set_busy(True)
        if self._run(f'hum "{path}"') is None:
            self.set_busy(False)
            self.refresh("Eunomos 正在忙，等它做完再試一次")

    # ── 修正與試聽 ─────────────────────────────────────────────────────
    def _tweak(self, script: str) -> None:
        if not self._suppress and self.melody is not None:
            self._do(script)

    def _set_key(self, _i: int) -> None:
        self._tweak(f"hum key {self.root.currentText()} {self.mode.currentData()}")

    def listen(self) -> None:
        if self.view.head is not None:
            self._stop_listening()
            return
        m = self.melody
        if m is None:
            return
        self.sound.phrase(m.notes, m.bpm)

    def _playing(self, _tag: Any) -> None:
        self.view.head, self._started = 0.0, time.monotonic()
        self.listen_btn.set_icon("stop")
        self._timer.start()

    def _stop_listening(self) -> None:
        if self.view.head is None:
            return
        self.view.head = None
        self._timer.stop()
        self.listen_btn.set_icon("play")
        self.sound.stop()
        self.view.update()

    # ── 用它 ──────────────────────────────────────────────────────────
    def _grow(self) -> None:
        wish = " ".join(self.wish.text().split()).replace('"', "”").replace("'", "’")
        script = "hum tune" if self.joining else (f'hum tune "{wish}"' if wish else "hum tune") + f"\n{AUTO}"
        if self._run(script) is not None:
            self.accept()

    def _place(self) -> None:
        if self._run(f'hum place "{self.track.currentData()}" {self.at.value()}') is not None:
            self.accept()

    def done(self, r: int) -> None:  # type: ignore[override]
        if self._in is not None:  # 關掉視窗＝不要這次錄音
            self._in.close()
            self._in = None
        self._stop_listening()
        self._timer.stop()
        self.keys.close_midi()
        self.sound.close()
        super().done(r)
