"""步進音序器面板：把某一小節的音符用格子看與改（MIDI 是唯一真相，不另存 pattern）。

每個滑鼠操作都轉成 `step …`／`sampler …` 指令交給 executor；畫面由 `session.on_edit_changed` 刷新。
"""

from __future__ import annotations

import weakref
from typing import Any, Callable

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from eunomos.console.parser import quote as _q
from eunomos.console.pattern_commands import ACCENT_ADD, SOFT_SUB, STEP_VEL, step_ticks
from eunomos.engine.midi_edit import pitch_name
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.track_style import track_title

AUDIO_EXTS = (".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3")
_LEVELS = "-oxX"


class _StepCanvas(QWidget):
    LABEL_W = 150
    HEAD_H = 20
    ROW_H = 26

    def __init__(self, owner: "StepSeqWidget") -> None:
        super().__init__()
        self.setObjectName("StepSeqCanvas")
        self.setAcceptDrops(True)
        self.o = owner

    # ── 座標 ──
    def cell_rect(self, row: int, col: int) -> QRectF:
        w = (self.width() - self.LABEL_W) / max(1, self.o.steps)
        return QRectF(self.LABEL_W + col * w, self.HEAD_H + row * self.ROW_H, w, self.ROW_H)

    def row_at(self, y: float) -> int | None:
        r = int((y - self.HEAD_H) // self.ROW_H)
        return r if y >= self.HEAD_H and 0 <= r < len(self.o.rows) else None

    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        r = self.row_at(y)
        if r is None or x < self.LABEL_W or x >= self.width():
            return None
        c = int((x - self.LABEL_W) / ((self.width() - self.LABEL_W) / self.o.steps))
        return (r, min(c, self.o.steps - 1))

    def _c(self, key: str, fallback: str) -> QColor:
        t = self.o._theme
        return t.color(key, fallback) if t is not None else QColor(fallback)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        o = self.o
        p = QPainter(self)
        bg, alt = self._c("bg", "#131211"), self._c("sub", "#201e1c")
        line, accent = self._c("rule2", "#2c2925"), self._c("key", "#e46a3d")
        text, muted = self._c("text", "#ece6dc"), self._c("muted", "#958c80")
        p.fillRect(self.rect(), bg)
        group = max(1, round(o.steps / max(1, o.beats)))
        for col in range(o.steps):
            head = self.cell_rect(0, col)
            head.moveTop(0)
            head.setHeight(self.HEAD_H)
            p.setPen(accent if col == o.play_col else muted)
            p.drawText(head, Qt.AlignmentFlag.AlignCenter, str(col // group + 1) if col % group == 0 else "·")
        for r, pitch in enumerate(o.rows):
            y = self.HEAD_H + r * self.ROW_H
            if pitch == o.selected_pitch:
                p.fillRect(QRectF(0, y, self.LABEL_W, self.ROW_H), self._c("sel", "#2e2a25"))
            p.setPen(text)
            p.drawText(QRectF(8, y, self.LABEL_W - 10, self.ROW_H), Qt.AlignmentFlag.AlignVCenter, o.row_label(pitch))
            for col, ch in enumerate(o.patterns.get(pitch, [])):
                rect = self.cell_rect(r, col)
                if (col // group) % 2 == 0:
                    p.fillRect(rect, alt)
                if col == o.play_col:
                    p.fillRect(rect, self._c("sel", "#2e2a25"))
                p.setPen(QPen(line, 1))
                p.drawRect(rect)
                if ch != "-":  # 力度：輕＝矮、一般＝中、重＝滿
                    h = {"o": 0.35, "x": 0.62, "X": 0.9}[ch] * (self.ROW_H - 4)
                    fill = QColor(accent)
                    fill.setAlpha({"o": 130, "x": 200, "X": 255}[ch])
                    p.fillRect(QRectF(rect.x() + 3, rect.bottom() - 2 - h, rect.width() - 6, h), fill)
        p.end()

    def mousePressEvent(self, e) -> None:  # type: ignore[override]
        pos = e.position()
        row = self.row_at(pos.y())
        if row is None:
            return
        cell = self.cell_at(pos.x(), pos.y())
        if cell is None:
            self.o.select_row(self.o.rows[row])
            return
        pitch = self.o.rows[cell[0]]
        cur = self.o.patterns[pitch][cell[1]]
        if e.button() == Qt.MouseButton.LeftButton:
            self.o.set_cell(pitch, cell[1], "x" if cur == "-" else "-")
        elif e.button() == Qt.MouseButton.RightButton:
            self.o.set_cell(pitch, cell[1], {"x": "X", "X": "o", "o": "x", "-": "X"}[cur])

    def wheelEvent(self, e) -> None:  # type: ignore[override]
        cell = self.cell_at(e.position().x(), e.position().y())
        d = e.angleDelta().y()
        if cell is None or d == 0 or self.o.patterns[self.o.rows[cell[0]]][cell[1]] == "-":
            e.ignore()  # 讓捲動區處理
            return
        pitch = self.o.rows[cell[0]]
        i = _LEVELS.index(self.o.patterns[pitch][cell[1]])
        new = max(1, min(3, i + (1 if d > 0 else -1)))
        if new != i:
            self.o.set_cell(pitch, cell[1], _LEVELS[new])
        e.accept()

    def _audio_path(self, e) -> str | None:
        for u in e.mimeData().urls():
            if u.isLocalFile() and u.toLocalFile().lower().endswith(AUDIO_EXTS):
                return u.toLocalFile()
        return None

    def dragEnterEvent(self, e) -> None:  # type: ignore[override]
        if self.o.is_sampler and self._audio_path(e):
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e) -> None:  # type: ignore[override]
        row, path = self.row_at(e.position().y()), self._audio_path(e)
        if row is not None and path:
            self.o.load_sample(self.o.rows[row], path)
            e.acceptProposedAction()


STEP_CHOICES = ["8", "12", "16", "20", "24", "28", "32"]


class StepSeqWidget(QFrame):
    roll_view_requested = Signal()

    def __init__(
        self,
        session: Any,
        track_id: str,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
        *,
        executor: Callable[[str], list[Any]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("StepSeq")
        self._session, self._track, self._theme, self._executor = session, track_id, theme_manager, executor
        self.steps, self.beats, self.play_col = 16, 4, -1
        self.rows: list[int] = []
        self.patterns: dict[int, list[str]] = {}
        self.selected_pitch: int | None = None
        self.is_sampler = False
        self._pads: dict[str, Any] = {}
        self._melodic: dict[str, Any] | None = None
        self._swing = 50
        self._steps_picked = False
        self._span = (0, 1920)
        self._tmap: Any = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        r1 = QHBoxLayout()
        r2 = QHBoxLayout()
        self.title_label = QLabel("")
        self.title_label.setObjectName("SectionTitle")
        self.info_label = QLabel("")
        self.info_label.setObjectName("SectionHint")

        def button(text: str, name: str, slot: Callable[[], None], tip: str = "") -> QPushButton:
            b = QPushButton(text)
            b.setObjectName(name)
            b.setProperty("role", "compact")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False: slot())
            return b

        def hint(text: str) -> QLabel:
            lb = QLabel(text)
            lb.setObjectName("SectionHint")
            return lb

        self.roll_btn = button("鋼琴捲簾", "StepSeqRollBtn", self.roll_view_requested.emit)
        self.bar_spin = QSpinBox()
        self.bar_spin.setObjectName("StepSeqBar")
        self.bar_spin.setRange(1, 3000)
        self.prev_btn = button("◀", "StepSeqPrev", lambda: self.bar_spin.setValue(self.bar_spin.value() - 1), "上一小節")
        self.next_btn = button("▶", "StepSeqNext", lambda: self.bar_spin.setValue(self.bar_spin.value() + 1), "下一小節")
        self.steps_combo = QComboBox()
        self.steps_combo.setObjectName("StepSeqSteps")
        self.steps_combo.addItems(STEP_CHOICES)
        self.steps_combo.setCurrentText("16")
        self.swing_slider = QSlider(Qt.Orientation.Horizontal)
        self.swing_slider.setObjectName("StepSeqSwing")
        self.swing_slider.setRange(50, 75)
        self.swing_slider.setFixedWidth(110)
        self.swing_label = hint("50%")
        self.fill_spin = QSpinBox()
        self.fill_spin.setObjectName("StepSeqFillTo")
        self.fill_spin.setRange(1, 3000)
        self.fill_spin.setValue(8)
        self.fill_btn = button("填滿到", "StepSeqFill", self.fill, "把目前小節複製到指定小節為止")
        self.sample_btn = button("換取樣…", "StepSeqSample", self.choose_sample, "先點左側墊名，再換取樣檔（也可拖檔案到該列）")
        for w in (self.title_label, self.roll_btn):
            r1.addWidget(w)
        r1.addStretch(1)
        r1.addWidget(self.sample_btn)
        for w in (hint("小節"), self.prev_btn, self.bar_spin, self.next_btn, hint("格數"), self.steps_combo,
                  hint("搖擺"), self.swing_slider, self.swing_label, self.fill_btn, self.fill_spin):
            r2.addWidget(w)
        r2.addStretch(1)
        r2.addWidget(self.info_label)
        lay.addLayout(r1)
        lay.addLayout(r2)
        self.canvas = _StepCanvas(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(self.canvas)
        lay.addWidget(area, 1)

        self.bar_spin.valueChanged.connect(lambda _v: self.refresh())
        self.steps_combo.currentTextChanged.connect(self._on_steps)
        self.swing_slider.valueChanged.connect(self._on_swing_moved)
        self.swing_slider.sliderReleased.connect(lambda: self.apply_swing(self.swing_slider.value()))

        ref = weakref.ref(self)

        def cb(kind: str, raw: str) -> None:
            w = ref()
            try:
                if w is not None:
                    w.refresh()
                    return
            except RuntimeError:  # 視窗已被 Qt 回收
                pass
            if cb in session.on_edit_changed:
                session.on_edit_changed.remove(cb)

        self._cb = cb
        session.on_edit_changed.append(cb)
        self.refresh()

    def detach(self) -> None:
        if self._cb in self._session.on_edit_changed:
            self._session.on_edit_changed.remove(self._cb)

    # ── 讀取 ──
    def row_label(self, pitch: int) -> str:
        pad = self._pads.get(str(pitch))
        return f"{pad.get('name') or pitch_name(pitch)}（{pitch}）" if pad else f"{pitch_name(pitch)}（{pitch}）"

    def _bar_notes(self) -> list[Any]:
        t0, length = self._span
        m = self._session.edit_model
        try:
            return [n for n in m.notes(self._track) if t0 <= n.start < t0 + length]
        except Exception:
            return []

    def _infer_swing(self, notes: list[Any]) -> int:
        t0, length = self._span
        pair = 2 * length / self.steps
        ratios = sorted(f for f in (((n.start - t0) % pair) / pair for n in notes) if 0.49 <= f <= 0.76)
        return max(50, min(75, round(ratios[len(ratios) // 2] * 100))) if ratios else self._swing

    def refresh(self, infer: bool = True) -> None:
        m = self._session.edit_model
        rec = self._session.recipe or {}
        tr = next((t for t in rec.get("tracks", []) if t["id"] == self._track), None)
        if m is None or tr is None:
            self.rows, self.patterns = [], {}
            self.canvas.update()
            return
        self.title_label.setText(track_title(tr))
        self.is_sampler = tr.get("instrument_type") == "sampler"
        cfg = tr.get("sampler") or {}
        self._pads, self._melodic = cfg.get("pads") or {}, cfg.get("melodic")
        bar = self.bar_spin.value()
        self._span = (m.bar_to_tick(bar), m.bar_length_ticks(bar))
        den = 4
        for st, _n, d in m.timesig_events():
            if st <= self._span[0]:
                den = d
        self.beats = max(1, round(self._span[1] / (m.tpb * 4 / den)))
        if not self._steps_picked and self.beats * 4 != self.steps and str(self.beats * 4) in STEP_CHOICES:
            self.steps = self.beats * 4  # 三拍的歌一小節是 12 格
            self.steps_combo.blockSignals(True)
            self.steps_combo.setCurrentText(str(self.steps))
            self.steps_combo.blockSignals(False)
        self._tmap = m.tempo_map()
        try:
            used = {n.pitch for n in m.notes(self._track)}
        except Exception:
            used = set()
        if self._pads:
            pads = sorted(int(k) for k in self._pads)
            self.rows = pads + sorted(used - set(pads))
        else:
            if self._melodic:
                used.add(int(self._melodic.get("root", 60)))
            self.rows = sorted(used or {60}, reverse=True)
        notes = self._bar_notes()
        if infer:
            self._swing = self._infer_swing(notes)
        self.patterns = self._read_patterns(notes)
        self.swing_slider.blockSignals(True)
        self.swing_slider.setValue(self._swing)
        self.swing_slider.blockSignals(False)
        self.swing_label.setText(f"{self._swing}%")
        self.sample_btn.setVisible(self.is_sampler)
        self.canvas.setMinimumHeight(self.canvas.HEAD_H + self.canvas.ROW_H * len(self.rows) + 2)
        self.canvas.setMinimumWidth(self.canvas.LABEL_W + 14 * self.steps)
        self.canvas.update()

    def _read_patterns(self, notes: list[Any]) -> dict[int, list[str]]:
        starts = [s for s, _d in step_ticks(*self._span, self.steps, self._swing)]
        out = {p: ["-"] * self.steps for p in self.rows}
        for n in notes:
            if n.pitch not in out:
                continue
            i = min(range(self.steps), key=lambda k: abs(starts[k] - n.start))
            ch = "X" if n.vel >= STEP_VEL + ACCENT_ADD / 2 else "o" if n.vel <= STEP_VEL - SOFT_SUB / 2 else "x"
            if _LEVELS.index(ch) > _LEVELS.index(out[n.pitch][i]):
                out[n.pitch][i] = ch
        return out

    # ── 操作（一律發指令） ──
    def _exec(self, text: str) -> None:
        try:
            if self._executor is not None:
                res = self._executor(text) or []
            else:
                res = self._session.execute_script(text)
        except Exception as exc:  # 指令錯誤不應讓介面當掉
            self.info_label.setText(str(exc))
            return
        self.info_label.setText(res[-1].message if res else "")

    def _set_line(self, pitch: int, pattern: list[str]) -> str:
        swing = f" swing={self._swing}" if self._swing > 50 else ""
        return f"step set {_q(self._track)} {self.bar_spin.value()} {pitch} {''.join(pattern)}{swing}"

    def set_cell(self, pitch: int, col: int, ch: str) -> None:
        pattern = list(self.patterns[pitch])
        pattern[col] = ch
        self.selected_pitch = pitch
        self._exec(self._set_line(pitch, pattern))

    def _on_steps(self, text: str) -> None:
        self.steps, self.play_col = int(text), -1
        self._steps_picked = True
        self.refresh()

    def _on_swing_moved(self, v: int) -> None:
        self.swing_label.setText(f"{v}%")
        if not self.swing_slider.isSliderDown():
            self.apply_swing(v)

    def apply_swing(self, value: int) -> None:
        if value == self._swing:
            return
        old = {p: pat for p, pat in self.patterns.items() if set(pat) != {"-"}}
        self._swing = value
        if old:
            self._exec("\n".join(self._set_line(p, pat) for p, pat in old.items()))
        self._swing = value  # 只有偶數格有音時推不回 swing，沿用使用者選的值
        self.refresh(infer=False)

    def fill(self) -> None:
        a, b = sorted((self.bar_spin.value(), self.fill_spin.value()))
        if a != b:
            self._exec(f"step fill {_q(self._track)} {self.bar_spin.value()} to {a}-{b}")

    def select_row(self, pitch: int) -> None:
        self.selected_pitch = pitch
        self.canvas.update()

    def load_sample(self, pitch: int, path: str) -> None:
        if self._melodic:
            self._exec(f'sampler melodic {_q(self._track)} "{path}" root={self._melodic.get("root", 60)}')
        else:
            self._exec(f'sampler pad {_q(self._track)} {pitch} "{path}"')

    def choose_sample(self) -> None:
        if self.selected_pitch is None and not self._melodic:
            self.info_label.setText("先點左側的墊名")
            return
        path, _ = QFileDialog.getOpenFileName(self, "選擇取樣檔", "", f"音訊檔 ({' '.join('*' + e for e in AUDIO_EXTS)})")
        if path:
            self.load_sample(self.selected_pitch if self.selected_pitch is not None else 60, path)

    def set_playhead_s(self, sec: float) -> None:
        col = -1
        if self._tmap is not None:
            from eunomos.gui.widgets.piano_roll import seconds_to_tick

            rel = seconds_to_tick(self._tmap, sec) - self._span[0]
            if 0 <= rel < self._span[1]:
                col = int(rel * self.steps / self._span[1])
        if col != self.play_col:
            self.play_col = col
            self.canvas.update()
