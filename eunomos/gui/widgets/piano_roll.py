"""鋼琴捲簾編輯器（PianoRollWidget）與彈出視窗（PianoRollDialog）。

- 左側固定鋼琴鍵、上方小節尺、中央音符格線、底部力度欄；水平／垂直捲動由自有捲軸控制。
- 橫軸以 tick 線性排列（拍線依拍號事件），播放頭與小節尺的秒數仍走速度地圖。
- 視窗裁剪（bisect）：5000 音符捲動／縮放每幀 < 16 ms。
- 編輯一律轉成指令列交給 `executor`（主視窗以 source="mouse" 執行並回顯在終端機）：
  拖曳時只在本地預覽，放開滑鼠才送出「一條」指令；視圖由 `session.on_edit_changed` 刷新（含終端機 undo）。
- 沒有 session 時（舊式呼叫）維持唯讀顯示。
"""

from __future__ import annotations

import weakref
from collections import deque
from bisect import bisect_left, bisect_right
from fractions import Fraction
from typing import Any, Callable

import mido
from PySide6.QtCore import QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollBar,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QMenu,
)

from eunomos.console.parser import quote as _q
from eunomos.engine import controls
from eunomos.engine.midi_edit import (
    CHORD_TYPES,
    NOTE_NAMES,
    SCALES,
    parse_grid_quarters,
    parse_length_quarters,
    pitch_name,
)
from eunomos.engine import midi_in
from eunomos.engine.midi_io import TempoMap
from eunomos.ai.plan import MODE_NAMES
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.flow import FlowLayout, cluster
from eunomos.gui.widgets.track_style import GROUP_NAMES, display_track_name, track_title

_BLACK_PCS = frozenset({1, 3, 6, 8, 10})

GRID_CHOICES = ["1/4", "1/8", "1/16", "1/32", "1/8t", "1/16t"]
LENGTH_CHOICES = ["1/1", "1/2", "1/4", "1/8", "1/16", "1/32", "1/4.", "1/8.", "1/8t", "1/16t"]


def _pitch_name(pitch: int) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


def _build_bar_beat_times(
    tmap: TempoMap | None,
    length_s: float,
    beats_per_bar: int = 4,
) -> tuple[list[tuple[int, float]], list[float]]:
    """依 TempoMap 產生 (小節號, 秒數) 與所有拍線秒數（完整保留速度變化）。"""
    total_s = max(1.0, float(length_s))
    bars: list[tuple[int, float]] = []
    beats: list[float] = []
    if tmap is None or tmap.ticks_per_beat <= 0:
        # 退化備援（120 BPM）
        bar_s = beats_per_bar * 0.5
        b = 1
        t = 0.0
        while t <= total_s + bar_s:
            bars.append((b, t))
            for k in range(1, beats_per_bar):
                bt = t + k * 0.5
                if bt <= total_s + bar_s:
                    beats.append(bt)
            t += bar_s
            b += 1
        return bars, beats

    tpb = tmap.ticks_per_beat
    bar_ticks = tpb * max(1, beats_per_bar)
    bar_idx = 0
    while True:
        t = tmap.tick_to_seconds(bar_idx * bar_ticks)
        bars.append((bar_idx + 1, t))
        if t > total_s + 2.0 and bar_idx >= 1:
            break
        for k in range(1, beats_per_bar):
            beats.append(tmap.tick_to_seconds(bar_idx * bar_ticks + k * tpb))
        bar_idx += 1
        if bar_idx > 2000:
            break
    return bars, beats


def seconds_to_tick(tmap: TempoMap | None, sec: float, default_tpb: int = 480) -> float:
    """秒 → tick（走速度地圖）。"""
    if tmap is None:
        return max(0.0, sec) * default_tpb * 2.0  # 120 BPM 備援
    i = max(0, bisect_right(tmap.starts_s, sec) - 1)
    base_tick, tempo = tmap.events[i]
    return base_tick + mido.second2tick(max(0.0, sec - tmap.starts_s[i]), tmap.ticks_per_beat, tempo)


def length_token(dur_ticks: int, tpb: int) -> str:
    """tick 長度 → 指令用長度字串（優先音符分數 1/8、1/16t、1/4.，否則 6 位小數的拍數）。"""
    dur = int(dur_ticks)
    for d in (1, 2, 4, 8, 16, 32, 64):
        for suf, mult in (("", Fraction(1)), ("t", Fraction(2, 3)), (".", Fraction(3, 2))):
            if Fraction(4, d) * mult * tpb == dur:
                return f"1/{d}{suf}"
    return (f"{dur / tpb:.6f}").rstrip("0").rstrip(".") or "0"


def signed_beats_token(dtick: int, tpb: int) -> str:
    s = (f"{abs(dtick) / tpb:.6f}").rstrip("0").rstrip(".") or "0"
    return ("-" if dtick < 0 else "+") + s


# 內部音符記錄：(start_tick, end_tick, pitch, velocity, id)
_N_START, _N_END, _N_PITCH, _N_VEL, _N_ID = range(5)

# 電腦鍵盤琴鍵（兩排＝兩個八度）：Z S X D C… 與 Q 2 W 3 E…
_STEP_KEYS = {getattr(Qt.Key, f"Key_{ch}"): off for off, ch in enumerate("ZSXDCVGBHNJM")}
_STEP_KEYS.update({getattr(Qt.Key, f"Key_{ch}"): off + 12 for off, ch in enumerate("Q2W3ER5T6Y7U")})


def section_spans(session: Any) -> list[tuple[str, int, int]]:
    """每一段（名稱, 第幾小節, 到第幾小節）。"""
    secs = sorted(session.sections, key=lambda s: int(s["bar_start"]))
    return [(str(s["name"]), int(s["bar_start"]), int(s["bar_end"])) for s in secs]


def midi_input_names() -> tuple[list[str], str]:
    """(MIDI 輸入埠名稱, 不能用時的原因)。"""
    names = midi_in.input_names()
    return names, "" if names else "找不到 MIDI 鍵盤"


class _PianoRollCanvas(QWidget):
    """鋼琴捲簾主畫布：鍵盤、小節尺、音符格線、力度欄皆在同一元件內，自己管理捲動偏移。"""

    seek_requested = Signal(float)
    view_changed = Signal()
    selection_changed = Signal()
    hover_text = Signal(str)
    zoom_changed = Signal(float)
    heard = Signal(int, int)  # 音高、力度；力度 0 是放開
    tool_wanted = Signal(str)  # 用鍵盤換工具
    bars_picked = Signal()  # 在小節尺上選了幾小節，或取消

    KEY_W = 58
    RULER_H = 26
    VEL_H = 72
    EDGE_PX = 8
    MARGIN = 28  # 單獨看一段時，兩邊留一點空

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PianoRollCanvas")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 220)
        self._theme = theme_manager

        # 內容
        self._notes: list[tuple[int, int, int, int, int]] = []
        self._starts: list[int] = []
        self._max_dur = 0
        self._by_id: dict[int, tuple[int, int, int, int, int]] = {}
        self._tpb = 480
        self._bars: list[tuple[int, int, int, int]] = [(0, 1, 1920, 480)]  # (tick, 小節號, 小節長, 拍長)
        self._bar_ticks: list[int] = [0]
        self._tmap: TempoMap | None = None
        self._end_tick = 1920 * 4
        self._group_name = "other"
        self._ghosts: list[tuple[str, list[int], list[tuple[int, int, int]], int]] = []
        self._ghost_on = False
        self._scale_pcs: frozenset[int] | None = None
        self._loop_ticks: tuple[int, int] | None = None
        self._span: tuple[int, int] | None = None  # 只編輯這一段；外面的看得到、動不到
        self._picked: tuple[int, int] | None = None  # 在小節尺上選的幾小節
        self._own: frozenset[int] = frozenset()  # AI 重寫時會留著的音

        # 檢視
        self._ppb = 80.0
        self._row_h = 14
        self._sx = 0.0
        self._sy = 0.0
        self._playhead_tick = 0.0

        # 編輯狀態
        self._sel: set[int] = set()
        self._tool = "draw"  # draw | select | chord
        self._snap_on = True
        self._grid_txt = "1/16"
        self._grid_q = Fraction(1, 4)
        self._len_txt = "1/8"
        self._len_q = Fraction(1, 2)
        self.step_mode = False
        self.step_tick = 0
        self.step_octave = 4  # Z 排的八度（C4＝60）
        self._default_vel = 80
        self._chord_type = "maj"
        self._readonly = True
        self.track_key = ""
        self.run_command: Callable[[str], list[Any]] | None = None
        self.model_fn: Callable[[], Any] | None = None
        self.playhead_tick_fn: Callable[[], float] | None = None

        self._ringing: int | None = None  # 正在響的試聽音
        self._drag: dict[str, Any] | None = None
        self._preview: dict[int, tuple[int, int, int, int]] = {}
        self._new_rect: tuple[int, int, int] | None = None  # (start, end, pitch) 繪製中的新音符
        self._rubber: QRect | None = None
        self._mouse_pos: tuple[float, float] | None = None
        self._vel_cache: tuple[int, list[QColor]] | None = None
        self.lane = ""  # 下方那一條畫什麼：空的是力度，其餘是控制器名稱
        self._lane_pts: list[tuple[int, int]] = []
        self._lane_line: tuple[int, int, int, int] | None = None  # 正在畫的線：起點 tick、值、終點 tick、值

        if self._theme is not None:
            self._theme.theme_reloaded.connect(lambda _t: self._on_theme())

    # ───────────────────────── 內容 ─────────────────────────
    def _on_theme(self) -> None:
        self._vel_cache = None
        self.update()

    def set_content(
        self,
        notes: list[tuple[int, int, int, int, int]],
        *,
        tpb: int,
        bars: list[tuple[int, int, int, int]],
        tmap: TempoMap | None,
        end_tick: int,
        group_name: str | None = None,
    ) -> None:
        srt = sorted(notes, key=lambda n: (n[_N_START], n[_N_PITCH], n[_N_ID]))
        self._notes = srt
        self._starts = [n[_N_START] for n in srt]
        self._max_dur = max((n[_N_END] - n[_N_START] for n in srt), default=0)
        self._by_id = {n[_N_ID]: n for n in srt}
        self._tpb = max(1, int(tpb))
        self._bars = list(bars) or [(0, 1, self._tpb * 4, self._tpb)]
        self._bar_ticks = [b[0] for b in self._bars]
        self._tmap = tmap
        self._end_tick = max(int(end_tick), self._bars[-1][0] + self._bars[-1][2])
        if group_name is not None:
            self._group_name = group_name
        self._sel &= set(self._by_id)
        self._clamp_scroll()
        self.view_changed.emit()
        self.selection_changed.emit()
        self.update()

    # ───────────────────────── 下方的控制器 ─────────────────────────
    def set_lane(self, name: str, pts: list[tuple[int, int]]) -> None:
        self.lane, self._lane_pts = name, pts
        self.update()

    def _lane_limits(self) -> tuple[int, int, int]:
        return controls.limits(controls.find(self.lane))

    def _lane_y(self, v: float) -> int:
        low, high, _ = self._lane_limits()
        return int(self.height() - 4 - (self.VEL_H - 14) * (v - low) / (high - low))

    def _lane_value(self, y: float) -> int:
        low, high, rest = self._lane_limits()
        v = low + (self.height() - 4 - y) / (self.VEL_H - 14) * (high - low)
        if self.lane == controls.BEND and abs(v) < 500:  # 彎音靠近中間就回到不彎
            v = rest
        return max(low, min(high, round(v)))

    def _in_lane(self, x: float, y: float) -> bool:
        return bool(self.lane) and x >= self.KEY_W and y >= self.height() - self.VEL_H

    def cmd_lane_line(self, t0: int, v0: int, t1: int, v1: int) -> None:
        """在下方畫一條線。踏板是從這裡踩到那裡。"""
        head = f"{self.track_key} {self.lane}"
        if t1 < t0:
            t0, v0, t1, v1 = t1, v1, t0, v0
        if self.lane in ("pedal", "soft"):
            if t1 > t0:
                self._run(f"ctrl line {head} {self._fmt_pos(t0)} 127 {self._fmt_pos(t1)} 127\nctrl set {head} {self._fmt_pos(t1)} 0")
        elif t1 == t0:
            self._run(f"ctrl set {head} {self._fmt_pos(t0)} {v1}")
        else:
            self._run(f"ctrl line {head} {self._fmt_pos(t0)} {v0} {self._fmt_pos(t1)} {v1}")

    def _paint_lane(self, p: QPainter, x0: int, x1: int, col: QColor, acc: QColor) -> None:
        *_, rest = self._lane_limits()
        zero = self._lane_y(0 if self.lane == controls.BEND else self._lane_limits()[0])
        pts = [(-(10**9), rest), *self._lane_pts, (10**9, self._lane_pts[-1][1] if self._lane_pts else rest)]
        fill = QColor(col)
        fill.setAlpha(70)
        for (a, v), (b, _) in zip(pts, pts[1:]):
            xa, xb = max(x0, int(self._tick_to_x(max(a, 0)))), min(x1, int(self._tick_to_x(b)) if b < 10**9 else x1)
            if xb <= xa:
                continue
            y = self._lane_y(v)
            p.fillRect(xa, min(y, zero), xb - xa, max(1, abs(zero - y)), fill)
            p.fillRect(xa, y, xb - xa, 2, col)
        if self._lane_line is not None:
            a, va, b, vb = self._lane_line
            p.setPen(QPen(acc, 2))
            p.drawLine(int(self._tick_to_x(a)), self._lane_y(va), int(self._tick_to_x(b)), self._lane_y(vb))

    def set_ghosts(self, ghosts: list[tuple[str, list[tuple[int, int, int]]]]) -> None:
        out = []
        for grp, notes in ghosts:
            srt = sorted(notes)
            out.append((grp, [n[0] for n in srt], srt, max((n[1] - n[0] for n in srt), default=0)))
        self._ghosts = out
        self.update()

    def set_ghost_visible(self, on: bool) -> None:
        self._ghost_on = bool(on)
        self.update()

    def set_scale_pcs(self, pcs: frozenset[int] | None) -> None:
        self._scale_pcs = pcs
        self.update()

    def set_loop_ticks(self, rng: tuple[int, int] | None) -> None:
        self._loop_ticks = rng
        self.update()

    def dimmed_pitch(self, pitch: int) -> bool:
        return self._scale_pcs is not None and (pitch % 12) not in self._scale_pcs

    def set_readonly(self, ro: bool) -> None:
        self._readonly = bool(ro)

    def set_tool(self, tool: str) -> None:
        self._tool = tool

    def set_step_mode(self, on: bool) -> None:
        self.step_mode = bool(on)
        if on:
            self.step_tick = max(0, self._snap(self._playhead_tick, floor=True))
            self.setFocus()
        self.update()

    def step_input(self, pitch: int, vel: int | None = None) -> list[int]:
        """在步進游標加一個目前長度的音符，成功就前進。"""
        if not 0 <= pitch <= 127:
            return []
        dur = max(1, int(round(float(self._len_q * self._tpb))))
        ids = self.cmd_add_note(self.step_tick, pitch, dur, vel)
        if ids:
            self._ring(pitch, vel or 0, short=True)
            self.step_tick += dur
            self.update()
        return ids

    def _step_key(self, key: int) -> bool:
        dur = max(1, int(round(float(self._len_q * self._tpb))))
        if key in _STEP_KEYS:
            self.step_input((self.step_octave + 1) * 12 + _STEP_KEYS[key])
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Equal):
            self.step_octave = max(0, min(8, self.step_octave + (1 if key == Qt.Key.Key_Equal else -1)))
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self._sel:
            self.step_tick = max(0, self.step_tick + (dur if key == Qt.Key.Key_Right else -dur))
        else:
            return False
        self.update()
        return True

    def set_snap(self, on: bool) -> None:
        self._snap_on = bool(on)
        self.update()

    def set_grid(self, text: str) -> None:
        self._grid_txt = text
        self._grid_q = parse_grid_quarters(text)
        self.update()

    def set_note_length(self, text: str) -> None:
        self._len_txt = text
        self._len_q = parse_length_quarters(text)

    def set_default_velocity(self, v: int) -> None:
        self._default_vel = max(1, min(127, int(v)))

    def set_chord_type(self, kind: str) -> None:
        self._chord_type = kind

    def selected_ids(self) -> list[int]:
        return sorted(self._sel)

    def set_selection(self, ids) -> None:
        new = set(ids) & set(self._by_id)
        if new != self._sel:
            self._sel = new
            self.selection_changed.emit()
        self.update()

    def note_count(self) -> int:
        return len(self._notes)

    # ───────────────────────── 單獨一段、選幾小節 ─────────────────────────
    def set_span(self, span: tuple[int, int] | None) -> None:
        """只編輯這一段（tick）；None 是整首。畫面盡量縮放到看得到整段。"""
        if span == self._span:
            return
        self._span = span
        self._picked = None
        self._sel = {i for i in self._sel if self._inside(self._by_id[i])}
        if span is not None:
            beats = max(1.0, (span[1] - span[0]) / self._tpb)
            self._ppb = max(24.0, min(200.0, (self._grid_w() - 2 * self.MARGIN) / beats))
            self._sx = span[0] * self._ppt - self.MARGIN
            here = sorted(n[_N_PITCH] for n in self._notes if self._inside(n))
            if here:
                self._sy = (127 - here[len(here) // 2]) * self._row_h - self._grid_h() / 2
            self.zoom_changed.emit(self._ppb)
        self._clamp_scroll()
        self.view_changed.emit()
        self.selection_changed.emit()
        self.bars_picked.emit()
        self.update()

    def move_span(self, span: tuple[int, int] | None) -> None:
        """同一段的位置變了（前面加減過小節），畫面不跳。"""
        self._span = span
        self._clamp_scroll()

    def pick_bars(self, span: tuple[int, int] | None) -> None:
        if span != self._picked:
            self._picked = span
            self.bars_picked.emit()
            self.update()

    def picked_bars(self) -> tuple[int, int] | None:
        return self._picked

    def set_own(self, ids: frozenset[int]) -> None:
        self._own = ids
        self.update()

    def _inside(self, n: tuple[int, int, int, int, int]) -> bool:
        return self._span is None or self._span[0] <= n[_N_START] < self._span[1]

    def _open_at(self, tick: float) -> bool:
        return self._span is None or self._span[0] <= tick < self._span[1]

    def _everything(self) -> str:
        """沒有選音符時，工具用在哪裡：整軌，或打開的這一段。"""
        return "all" if self._span is None else f"range {self._fmt_pos(self._span[0])}-{self._fmt_pos(self._span[1])}"

    def center_on_notes(self) -> None:
        if self._notes:
            ps = sorted(n[_N_PITCH] for n in self._notes)
            mid = ps[len(ps) // 2]
        else:
            mid = 66
        gh = self._grid_h()
        self._sy = (127 - mid) * self._row_h - gh / 2
        self._sx = max(0.0, (self._starts[0] - self._tpb) * self._ppt) if self._starts else 0.0
        self._clamp_scroll()
        self.view_changed.emit()
        self.update()

    # ───────────────────────── 座標 ─────────────────────────
    @property
    def _ppt(self) -> float:
        return self._ppb / self._tpb

    def _grid_h(self) -> int:
        return max(1, self.height() - self.RULER_H - self.VEL_H)

    def _grid_w(self) -> int:
        return max(1, self.width() - self.KEY_W)

    def content_width(self) -> float:
        return self._end_tick * self._ppt

    def content_height(self) -> float:
        return 128.0 * self._row_h

    def _clamp_scroll(self) -> None:
        low, high = self.scroll_limits()
        self._sx = max(low, min(self._sx, high))
        self._sy = max(0.0, min(self._sy, max(0.0, self.content_height() - self._grid_h())))

    def scroll_limits(self) -> tuple[float, float]:
        if self._span is None:
            return 0.0, max(0.0, self.content_width() - self._grid_w())
        low = self._span[0] * self._ppt - self.MARGIN
        return low, max(low, self._span[1] * self._ppt + self.MARGIN - self._grid_w())

    def scroll_pos(self) -> tuple[float, float]:
        return self._sx, self._sy

    def set_scroll(self, sx: float | None = None, sy: float | None = None) -> None:
        if sx is not None:
            self._sx = float(sx)
        if sy is not None:
            self._sy = float(sy)
        self._clamp_scroll()
        self.update()

    def set_zoom(self, px_per_beat: float, anchor_x: float | None = None) -> None:
        ppb = max(8.0, min(400.0, float(px_per_beat)))
        if anchor_x is None:
            anchor_x = self.KEY_W + self._grid_w() / 2
        anchor_tick = self._x_to_tick(anchor_x)
        self._ppb = ppb
        self._sx = anchor_tick * self._ppt - (anchor_x - self.KEY_W)
        self._clamp_scroll()
        self.view_changed.emit()
        self.zoom_changed.emit(ppb)
        self.update()

    def zoom_px_per_beat(self) -> float:
        return self._ppb

    def _tick_to_x(self, t: float) -> float:
        return self.KEY_W + t * self._ppt - self._sx

    def _x_to_tick(self, x: float) -> float:
        return (x - self.KEY_W + self._sx) / self._ppt

    def _pitch_to_y(self, pitch: int) -> float:
        return self.RULER_H + (127 - pitch) * self._row_h - self._sy

    def _y_to_pitch(self, y: float) -> int:
        return max(0, min(127, 127 - int((y - self.RULER_H + self._sy) // self._row_h)))

    def set_playhead_s(self, sec: float) -> None:
        self._playhead_tick = seconds_to_tick(self._tmap, max(0.0, float(sec)), self._tpb)
        self.update()

    def playhead_tick(self) -> float:
        return self._playhead_tick

    # ───────────────────────── 吸附 ─────────────────────────
    def _grid_ticks(self) -> float:
        return max(1.0, float(self._grid_q * self._tpb))

    def _snap(self, tick: float, *, floor: bool = False) -> int:
        if tick < 0:
            tick = 0.0
        if not self._snap_on:
            return int(round(tick))
        bi = max(0, bisect_right(self._bar_ticks, tick) - 1)
        t0 = self._bar_ticks[bi]
        g = self._grid_ticks()
        rel = (tick - t0) / g
        n = int(rel // 1) if floor else int(round(rel))
        return max(0, int(round(t0 + n * g)))

    def _min_len(self) -> int:
        return max(1, int(round(self._grid_ticks()))) if self._snap_on else max(1, self._tpb // 32)

    # ───────────────────────── 繪製 ─────────────────────────
    def _vel_colors(self, base: QColor, bg: QColor) -> list[QColor]:
        key = base.rgb() ^ (bg.rgb() << 1)
        if self._vel_cache is not None and self._vel_cache[0] == key:
            return self._vel_cache[1]
        out = []
        for v in range(128):
            a = 0.38 + 0.62 * max(0.0, min(1.0, v / 127.0))
            out.append(
                QColor(
                    int(bg.red() + (base.red() - bg.red()) * a),
                    int(bg.green() + (base.green() - bg.green()) * a),
                    int(bg.blue() + (base.blue() - bg.blue()) * a),
                )
            )
        self._vel_cache = (key, out)
        return out

    def _c(self, key: str, fallback: str) -> QColor:
        return self._theme.color(key, fallback) if self._theme is not None else QColor(fallback)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        W, H = self.width(), self.height()
        rh = self._row_h
        ppt = self._ppt
        sx, sy = self._sx, self._sy
        gx0, gy0, gy1 = self.KEY_W, self.RULER_H, H - self.VEL_H
        gw = W - gx0

        c_bg = self._c("arr_bg", "#131211")
        c_row_w = self._c("piano_row_white", "#171614")
        c_row_b = self._c("piano_row_black", "#131211")
        c_oct = self._c("piano_octave_line", "#2c2925")
        c_bar = self._c("arr_grid_bar", "#2c2925")
        c_beat = self._c("arr_grid_beat", "#211f1c")
        c_ruler = self._c("arr_ruler_bg", "#171614")
        c_txt = self._c("muted", "#958c80")
        c_key_w = self._c("piano_white_key", "#ece6dc")
        c_key_b = self._c("piano_black_key", "#262320")
        c_key_bd = self._c("piano_key_border", "#2c2925")
        c_key_lbl = self._c("piano_key_label", "#131211")
        c_vel_bg = self._c("piano_vel_bg", "#0f0e0d")
        c_acc = self._c("accent", "#e46a3d")
        c_tint = self._c("accent_tint_bg", "#392219")
        base = self._theme.group_color(self._group_name) if self._theme else QColor("#7f9cf0")
        vcols = self._vel_colors(base, c_row_w)
        edge = base.darker(165)

        p.fillRect(0, 0, W, H, c_bg)

        t0 = self._x_to_tick(gx0)
        t1 = self._x_to_tick(W)

        # ── 格線區（裁剪）──
        p.setClipRect(gx0, gy0, gw, gy1 - gy0)
        first = int(sy // rh)
        last = min(127, first + int((gy1 - gy0) / rh) + 2)
        dim = QColor(c_bg)
        dim.setAlpha(185)
        pcs = self._scale_pcs
        for i in range(first, last + 1):
            pitch = 127 - i
            y = int(gy0 + i * rh - sy)
            pc = pitch % 12
            p.fillRect(gx0, y, gw, rh, c_row_b if pc in _BLACK_PCS else c_row_w)
            if pcs is not None and pc not in pcs:
                p.fillRect(gx0, y, gw, rh, dim)
            if pc == 0:
                p.fillRect(gx0, y + rh - 1, gw, 1, c_oct)

        # 垂直線：小節／拍／吸附格
        lines = self._vertical_lines(t0, t1)
        c_sub = QColor(c_beat)
        c_sub.setAlpha(110)
        for x, kind in lines:
            col = c_bar if kind == 2 else (c_beat if kind == 1 else c_sub)
            p.fillRect(x, gy0, 1, gy1 - gy0, col)

        # 幽靈音符（其他軌，淡淡的、群組色）
        if self._ghost_on and self._ghosts:
            for grp, starts, notes, mdur in self._ghosts:
                gc = self._theme.group_color(grp) if self._theme else QColor("#888888")
                gc = QColor(gc)
                gc.setAlpha(70)
                lo = bisect_left(starts, t0 - mdur)
                hi = bisect_right(starts, t1)
                for i in range(lo, hi):
                    s, e, pi = notes[i]
                    if e < t0:
                        continue
                    y = int(gy0 + (127 - pi) * rh - sy)
                    if y + rh < gy0 or y > gy1:
                        continue
                    x0 = int(gx0 + s * ppt - sx)
                    p.fillRect(x0, y + 2, max(2, int(gx0 + e * ppt - sx) - x0), max(2, rh - 4), gc)

        # 主要音符（視窗裁剪）
        notes = self._notes
        lo = bisect_left(self._starts, t0 - self._max_dur)
        hi = bisect_right(self._starts, t1)
        pv = self._preview
        sel = self._sel
        nh = max(3, rh - 2)
        sel_draw: list[tuple[int, int, int, int]] = []
        for i in range(lo, hi):
            n = notes[i]
            e = n[1]
            if e < t0:
                continue
            nid = n[4]
            if pv and nid in pv:
                continue
            y = int(gy0 + (127 - n[2]) * rh - sy) + 1
            if y + nh < gy0 or y > gy1:
                continue
            x0 = int(gx0 + n[0] * ppt - sx)
            w = max(3, int(gx0 + e * ppt - sx) - x0)
            if sel and nid in sel:
                sel_draw.append((x0, y, w, nh))
                continue
            p.fillRect(x0, y, w, nh, edge)
            if w > 2 and nh > 2:
                p.fillRect(x0 + 1, y + 1, w - 2, nh - 2, vcols[n[3]])
        if self._own:  # 自己改過的音：左邊有一條亮線
            mark = QColor(c_acc)
            for i in range(lo, hi):
                n = notes[i]
                if n[4] in self._own and n[1] >= t0 and n[4] not in pv:
                    p.fillRect(int(gx0 + n[0] * ppt - sx), int(gy0 + (127 - n[2]) * rh - sy) + 1, 3, nh, mark)
        if sel_draw or pv or self._new_rect is not None:
            full = vcols[127]
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(c_acc, 1))
            items = list(sel_draw)
            for s, e, pi, v in pv.values():
                items.append((int(gx0 + s * ppt - sx), int(gy0 + (127 - pi) * rh - sy) + 1, max(3, int((e - s) * ppt)), nh))
            if self._new_rect is not None:
                s, e, pi = self._new_rect
                items.append((int(gx0 + s * ppt - sx), int(gy0 + (127 - pi) * rh - sy) + 1, max(3, int((e - s) * ppt)), nh))
            for x0, y, w, h in items:
                p.fillRect(x0, y, w, h, full)
                p.drawRect(x0, y, w - 1, h - 1)
        if self._rubber is not None:
            rb = self._rubber.normalized()
            tint = QColor(c_acc)
            tint.setAlpha(40)
            p.fillRect(rb, tint)
            p.setPen(QPen(c_acc, 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rb.adjusted(0, 0, -1, -1))
        if self._picked is not None:
            x0, x1 = max(gx0, int(self._tick_to_x(self._picked[0]))), min(W, int(self._tick_to_x(self._picked[1])))
            tint = QColor(c_acc)
            tint.setAlpha(26)
            p.fillRect(x0, gy0, max(0, x1 - x0), gy1 - gy0, tint)
        self._shade(p, gx0, W, gy0, gy1, c_bg)
        p.setClipping(False)

        # ── 力度欄 ──
        p.fillRect(gx0, gy1, gw, self.VEL_H, c_vel_bg)
        p.setClipRect(gx0, gy1, gw, self.VEL_H)
        for x, kind in lines:
            if kind >= 1:
                p.fillRect(x, gy1, 1, self.VEL_H, c_beat if kind == 1 else c_bar)
        p.fillRect(gx0, gy1 + 10 + (self.VEL_H - 14) // 2, gw, 1, c_beat)  # 約 64 的參考線
        vb = H - 4
        vh = self.VEL_H - 14
        if self.lane:
            self._paint_lane(p, gx0, W, base, c_acc)
        for i in range(lo, hi) if not self.lane else ():
            n = notes[i]
            if n[1] < t0:
                continue
            nid = n[4]
            v = pv[nid][3] if (pv and nid in pv) else n[3]
            x0 = int(gx0 + n[0] * ppt - sx)
            bh = max(2, int(vh * v / 127.0))
            col = c_acc if (nid in sel or (pv and nid in pv)) else vcols[v]
            p.fillRect(x0, vb - bh, 3, bh, col)
        self._shade(p, gx0, W, gy1, H, c_vel_bg)
        p.setClipping(False)
        p.fillRect(gx0, gy1, gw, 1, c_bar)

        # ── 左側鍵盤 ──
        p.fillRect(0, gy0, gx0, gy1 - gy0, c_key_bd)
        p.setClipRect(0, gy0, gx0, gy1 - gy0)
        font_sm = self._theme.font("mono", 10) if self._theme else QFont()
        p.setFont(font_sm)
        for i in range(first, last + 1):
            pitch = 127 - i
            y = int(gy0 + i * rh - sy)
            pc = pitch % 12
            black = pc in _BLACK_PCS
            p.fillRect(0, y, gx0 - 1, rh - 1, c_key_b if black else c_key_w)
            if pc == 0:
                p.setPen(c_key_lbl)
                p.drawText(2, y, gx0 - 7, rh, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), _pitch_name(pitch))
        p.setClipping(False)
        # 力度欄標籤
        p.fillRect(0, gy1, gx0, self.VEL_H, c_vel_bg)
        p.setPen(c_txt)
        p.drawText(4, gy1 + 3, gx0 - 8, 14, int(Qt.AlignmentFlag.AlignLeft), controls.LABELS.get(self.lane, self.lane) if self.lane else "力度")
        top, low = ("+2", "-2") if self.lane == controls.BEND else ("127", "0")
        p.drawText(4, gy1 + 13, gx0 - 8, 12, int(Qt.AlignmentFlag.AlignRight), top)
        p.drawText(4, H - 14, gx0 - 8, 12, int(Qt.AlignmentFlag.AlignRight), low)
        p.fillRect(0, gy1, gx0, 1, c_bar)

        # ── 小節尺 ──
        p.fillRect(gx0, 0, gw, gy0, c_ruler)
        if self._loop_ticks is not None:
            lx0 = int(self._tick_to_x(self._loop_ticks[0]))
            lx1 = int(self._tick_to_x(self._loop_ticks[1]))
            p.fillRect(max(gx0, lx0), 0, max(0, min(W, lx1) - max(gx0, lx0)), gy0 - 1, c_tint)
        p.setClipRect(gx0, 0, gw, gy0)
        if self._picked is not None:
            tint = QColor(c_acc)
            tint.setAlpha(90)
            x0 = int(self._tick_to_x(self._picked[0]))
            p.fillRect(x0, 0, int(self._tick_to_x(self._picked[1])) - x0, gy0 - 1, tint)
        p.setPen(c_txt)
        for x, kind in lines:
            if kind == 2:
                p.fillRect(x, 0, 1, gy0, c_bar)
            elif kind == 1 and self._ppb >= 24:
                p.fillRect(x, gy0 - 6, 1, 5, c_bar)
        bi0 = max(0, bisect_right(self._bar_ticks, t0) - 1)
        for bi in range(bi0, len(self._bars)):
            bt, bno = self._bars[bi][0], self._bars[bi][1]
            if bt > t1:
                break
            p.drawText(int(self._tick_to_x(bt)) + 3, 0, 44, gy0 - 8, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), str(bno))
        p.setClipping(False)
        p.fillRect(0, 0, gx0, gy0, c_ruler)
        p.setPen(c_txt)
        p.drawText(4, 0, gx0 - 6, gy0, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), "音高")
        p.fillRect(0, gy0 - 1, W, 1, c_bar)
        p.fillRect(gx0 - 1, 0, 1, H, c_bar)

        # 力度拖曳數值
        if self._drag is not None and self._drag.get("mode") == "vel" and self._drag.get("value") is not None and self._mouse_pos:
            p.setPen(c_acc)
            p.drawText(int(self._mouse_pos[0]) + 10, gy1 + 4, 70, 14, int(Qt.AlignmentFlag.AlignLeft), f"vel {self._drag['value']}")

        # 播放頭（強調色）
        if self.step_mode:  # 步進游標（虛線）
            sx = int(self._tick_to_x(self.step_tick))
            if sx >= self.KEY_W:
                p.setPen(QPen(self.palette().highlight().color(), 2, Qt.PenStyle.DashLine))
                p.drawLine(sx, self.RULER_H, sx, self.height())
        px = int(self._tick_to_x(self._playhead_tick))
        if gx0 <= px < W:
            p.fillRect(px, 0, 1, H, c_acc)
        p.end()

    def _shade(self, p: QPainter, x0: int, x1: int, y0: int, y1: int, colour: QColor) -> None:
        """單獨看一段時，把外面蓋淡。"""
        if self._span is None:
            return
        veil = QColor(colour)
        veil.setAlpha(170)
        a, b = int(self._tick_to_x(self._span[0])), int(self._tick_to_x(self._span[1]))
        if a > x0:
            p.fillRect(x0, y0, a - x0, y1 - y0, veil)
        if b < x1:
            p.fillRect(max(x0, b), y0, x1 - max(x0, b), y1 - y0, veil)

    def _vertical_lines(self, t0: float, t1: float) -> list[tuple[int, int]]:
        """可見範圍內的垂直線：[(x, 種類)]，種類 2=小節 1=拍 0=吸附格。"""
        out: list[tuple[int, int]] = []
        ppt = self._ppt
        g = self._grid_ticks()
        show_sub = self._snap_on and g * ppt >= 6.0
        bi0 = max(0, bisect_right(self._bar_ticks, t0) - 1)
        for bi in range(bi0, len(self._bars)):
            bt, _no, blen, beat = self._bars[bi]
            if bt > t1:
                break
            out.append((int(self._tick_to_x(bt)), 2))
            nb = max(1, blen // max(1, beat))
            for k in range(1, nb):
                out.append((int(self._tick_to_x(bt + k * beat)), 1))
            if show_sub:
                n = 1
                while n * g < blen - 1e-6:
                    tt = n * g
                    k = tt / beat
                    if abs(k - round(k)) > 1e-6:
                        out.append((int(self._tick_to_x(bt + tt)), 0))
                    n += 1
        return out

    # ───────────────────────── 命中測試 ─────────────────────────
    def _hit_note(self, x: float, y: float) -> tuple[tuple[int, int, int, int, int], str] | None:
        if y < self.RULER_H or y >= self.height() - self.VEL_H or x < self.KEY_W:
            return None
        t = self._x_to_tick(x)
        pitch = self._y_to_pitch(y)
        slack = 3.0 / self._ppt
        lo = bisect_left(self._starts, t - self._max_dur - slack)
        hi = bisect_right(self._starts, t + slack)
        for i in range(hi - 1, lo - 1, -1):
            n = self._notes[i]
            if n[_N_PITCH] != pitch or not self._inside(n):
                continue
            x0 = self._tick_to_x(n[_N_START])
            x1 = max(x0 + 3, self._tick_to_x(n[_N_END]))
            if x0 - 1 <= x <= x1 + 1:
                edge_w = min(float(self.EDGE_PX), (x1 - x0) / 3.0)
                return n, ("edge" if x >= x1 - edge_w else "body")
        return None

    def _hit_vel(self, x: float, y: float) -> int | None:
        gy1 = self.height() - self.VEL_H
        if y < gy1 or x < self.KEY_W:
            return None
        t = self._x_to_tick(x)
        slack = 4.0 / self._ppt
        lo = bisect_left(self._starts, t - slack)
        hi = bisect_right(self._starts, t + slack)
        target = self._vel_from_y(y)
        best, bd = None, 1e9
        for i in range(lo, hi):
            n = self._notes[i]
            if abs(self._tick_to_x(n[_N_START]) + 1.5 - x) > 4.5 or not self._inside(n):
                continue
            d = abs(n[_N_VEL] - target)
            if d < bd:
                best, bd = n[_N_ID], d
        return best

    def _vel_from_y(self, y: float) -> int:
        vb = self.height() - 4
        vh = self.VEL_H - 14
        return max(1, min(127, int(round((vb - y) / vh * 127.0))))

    # ───────────────────────── 指令 ─────────────────────────
    def _can_edit(self) -> bool:
        return (not self._readonly) and self.run_command is not None

    def _fmt_pos(self, tick: int) -> str:
        m = self.model_fn() if self.model_fn else None
        if m is not None:
            return m.format_position(int(tick))
        return str(int(tick))

    def _run(self, text: str) -> list[Any]:
        if not self._can_edit():
            return []
        assert self.run_command is not None
        return self.run_command(text) or []

    @staticmethod
    def _ids_from(results: list[Any]) -> list[int]:
        out: list[int] = []
        for r in results:
            if getattr(r, "ok", False) and isinstance(getattr(r, "data", None), dict):
                out.extend(int(i) for i in r.data.get("ids", []) or [])
        return out

    def cmd_add_note(self, start: int, pitch: int, dur: int, vel: int | None = None) -> list[int]:
        vel = self._default_vel if vel is None else vel
        text = f"note add {_q(self.track_key)} {self._fmt_pos(start)} {pitch_name(pitch)} {length_token(dur, self._tpb)} {vel}"
        return self._ids_from(self._run(text))

    def cmd_delete(self, ids: list[int]) -> None:
        if ids:
            self._run(f"note del {_q(self.track_key)} {' '.join(map(str, sorted(ids)))}")

    def cmd_move(self, ids: list[int], dtick: int, dsemi: int) -> None:
        if ids and (dtick or dsemi):
            self._run(
                f"note move {_q(self.track_key)} {' '.join(map(str, sorted(ids)))} "
                f"{signed_beats_token(dtick, self._tpb)} {dsemi:+d}"
            )

    def cmd_len(self, ids: list[int], dur: int) -> None:
        if ids:
            self._run(f"note len {_q(self.track_key)} {' '.join(map(str, sorted(ids)))} {length_token(dur, self._tpb)}")

    def cmd_vel(self, ids: list[int], vel: int) -> None:
        if ids:
            self._run(f"note vel {_q(self.track_key)} {' '.join(map(str, sorted(ids)))} {int(vel)}")

    def cmd_chord(self, start: int, root_pitch: int) -> list[int]:
        dur = self._len_ticks()
        text = (
            f"chord {self.track_key} {self._fmt_pos(start)} {pitch_name(root_pitch)} "
            f"{self._chord_type} {length_token(dur, self._tpb)} {self._default_vel}"
        )
        return self._ids_from(self._run(text))

    def _len_ticks(self) -> int:
        return max(1, int(round(float(self._len_q * self._tpb))))

    def cmd_quantize(self, strength: int = 100, selection_only: bool = False) -> None:
        base = f"quantize {self.track_key} {self._grid_txt}" + (f" {strength}%" if strength < 100 else "")
        if not selection_only:
            where = self._everything()
            self._run(base if where == "all" else f"{base} {where}")
            return
        sel = sorted((n for n in self._notes if n[_N_ID] in self._sel), key=lambda n: n[_N_START])
        if not sel:
            return
        # 依時間把選取音符分段；每段範圍內不可夾到未選取音符的起點
        unsel_starts = sorted(n[_N_START] for n in self._notes if n[_N_ID] not in self._sel)
        runs: list[list[tuple[int, int, int, int, int]]] = []
        for n in sel:
            if runs:
                a = runs[-1][0][_N_START]
                k = bisect_right(unsel_starts, a)
                clean = not (k < len(unsel_starts) and unsel_starts[k] <= n[_N_START])
                if clean:
                    runs[-1].append(n)
                    continue
            runs.append([n])
        lines = []
        for r in runs:
            a, b = r[0][_N_START], r[-1][_N_START] + 1
            lines.append(f"{base} range {self._fmt_pos(a)}-{self._fmt_pos(b)}")
        self._run("\n".join(lines))

    def cmd_tool(self, tool: str, tail: str = "") -> None:
        """對選取的音符用一個工具；沒有選取就是整軌，或打開的這一段。"""
        ids = self.selected_ids()
        who = f"ids {','.join(map(str, ids))}" if ids else self._everything()
        fresh = self._ids_from(self._run(f"note {tool} {_q(self.track_key)} {who} {tail}".strip()))
        if ids and fresh:
            self.set_selection(fresh)

    def select_all(self) -> None:
        self.set_selection(i for i, n in self._by_id.items() if self._inside(n))

    def delete_selection(self) -> None:
        self.cmd_delete(self.selected_ids())

    def nudge_selection(self, dticks: int, dsemi: int) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        mn = min(self._by_id[i][_N_START] for i in ids)
        dticks = max(dticks, -mn)
        ps = [self._by_id[i][_N_PITCH] for i in ids]
        dsemi = max(-min(ps), min(127 - max(ps), dsemi))
        self.cmd_move(ids, dticks, dsemi)
        if dsemi:
            self._ring(self._by_id[ids[0]][_N_PITCH] if ids[0] in self._by_id else ps[0] + dsemi, short=True)

    # 剪貼簿（跨視窗共用）
    _CLIP: dict[str, Any] = {"track": "", "ids": [], "data": []}

    def copy_selection(self) -> None:
        ids = self.selected_ids()
        if ids:
            data = [tuple(self._by_id[i][:4]) for i in ids]
            type(self)._CLIP = {"track": self.track_key, "ids": ids, "data": data, "id": id(self.model_fn)}

    def paste_at(self, tick: int | None = None) -> list[int]:
        clip = type(self)._CLIP
        data = clip.get("data") or []
        if not data or not self._can_edit():
            return []
        if tick is None:
            if self._mouse_pos is not None and self.underMouse() and self._in_grid(*self._mouse_pos):
                tick = self._snap(self._x_to_tick(self._mouse_pos[0]))
            else:
                tick = int(self.playhead_tick_fn()) if self.playhead_tick_fn else int(self._playhead_tick)
        tick = int(tick)
        t_min = min(d[0] for d in data)
        src = clip.get("track", "")
        ids = list(clip.get("ids", []))
        m = self.model_fn() if self.model_fn else None
        same_data = False
        if m is not None and src:
            try:
                cur = {n.id: (n.start, n.start + n.dur, n.pitch, n.vel) for n in m.notes(src)}
                same_data = all(i in cur and cur[i] == tuple(d) for i, d in zip(ids, data))
            except Exception:
                same_data = False
        if same_data:
            dst = "" if src == self.track_key else f" {_q(self.track_key)}"
            text = f"note copy {_q(src)} {' '.join(map(str, ids))} to {self._fmt_pos(tick)}{dst}"
        else:
            lines = []
            for s, e, pi, v in data:
                lines.append(
                    f"note add {_q(self.track_key)} {self._fmt_pos(tick + s - t_min)} {pitch_name(pi)} "
                    f"{length_token(e - s, self._tpb)} {v}"
                )
            text = "\n".join(lines)
        new_ids = self._ids_from(self._run(text))
        if new_ids:
            self.set_selection(new_ids)
        return new_ids

    # ───────────────────────── 試聽 ─────────────────────────
    def _ring(self, pitch: int | None, vel: int = 0, short: bool = False) -> None:
        """彈一個音；pitch 是 None 就放開。short：自己放開（鍵盤操作沒有放開的時候）。"""
        if pitch == self._ringing and not short:
            return
        if self._ringing is not None:
            self.heard.emit(self._ringing, 0)
        self._ringing = pitch
        if pitch is not None:
            self.heard.emit(pitch, max(1, vel or self._default_vel))
            if short:
                QTimer.singleShot(350, self, lambda: self._ring(None) if self._ringing == pitch else None)

    # ───────────────────────── 滑鼠 ─────────────────────────
    def _in_grid(self, x: float, y: float) -> bool:
        return x >= self.KEY_W and self.RULER_H <= y < self.height() - self.VEL_H

    def _hover_info(self, x: float, y: float) -> None:
        if self._in_grid(x, y):
            t = self._snap(self._x_to_tick(x))
            self.hover_text.emit(f"{self._fmt_pos(t)}  {pitch_name(self._y_to_pitch(y))}")
        else:
            self.hover_text.emit("")

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        self.setFocus()
        x, y = event.position().x(), event.position().y()
        self._mouse_pos = (x, y)
        mods = event.modifiers()
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        if event.button() == Qt.MouseButton.RightButton:
            if self._in_lane(x, y) and self._can_edit() and self._lane_pts:
                self._run(f"ctrl clear {self.track_key} {self.lane}")
                return
            hit = self._hit_note(x, y)
            if hit is not None and self._can_edit():
                nid = hit[0][_N_ID]
                self.cmd_delete(self.selected_ids() if nid in self._sel else [nid])
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        # 小節尺：定位
        if y < self.RULER_H and x >= self.KEY_W:
            if shift and self._can_edit():  # 按住 Shift 在小節尺上拖：選幾小節
                self._drag = {"mode": "bars", "tick": self._x_to_tick(x)}
                self._pick_to(self._x_to_tick(x))
                return
            self._drag = {"mode": "seek"}
            self._seek_to(x)
            return
        if x < self.KEY_W and y < self.height() - self.VEL_H:  # 左邊的琴鍵可以彈
            self._drag = {"mode": "key"}
            self._ring(self._y_to_pitch(y))
            return
        if not self._can_edit():
            if self._in_grid(x, y):
                self._drag = {"mode": "seek"}
                self._seek_to(x)
            return
        if self.step_mode and self._in_grid(x, y):  # 步進模式：點畫面＝移動游標
            self.step_tick = max(0, self._snap(self._x_to_tick(x), floor=True))
            self.update()
            return
        if self._in_lane(x, y):
            t, v = max(0, self._snap(self._x_to_tick(x))), self._lane_value(y)
            self._drag = {"mode": "lane", "tick": t, "value": v}
            self._lane_line = (t, v, t, v)
            self.update()
            return
        # 力度欄
        vid = self._hit_vel(x, y) if not self.lane else None
        if vid is not None:
            targets = self.selected_ids() if vid in self._sel else [vid]
            self._drag = {"mode": "vel", "ids": targets, "value": None}
            self._update_vel_drag(y)
            return
        if not self._in_grid(x, y):
            return
        hit = self._hit_note(x, y)
        t_raw = self._x_to_tick(x)
        self.pick_bars(None)
        if hit is None and self._tool != "select" and not self._open_at(t_raw):
            self.hover_text.emit("這裡是別段，左上角選「整首」就能改")
            return
        if self._tool == "chord" and hit is None:
            ids = self.cmd_chord(self._snap(t_raw, floor=True), self._y_to_pitch(y))
            self._ring(self._y_to_pitch(y), short=True)
            if ids:
                self.set_selection(ids)
            return
        if hit is not None:
            n, part = hit
            nid = n[_N_ID]
            if shift:
                s = set(self._sel)
                s.symmetric_difference_update({nid})
                self.set_selection(s)
                self._drag = {"mode": "none"}
                return
            collapse = False
            if nid not in self._sel:
                self.set_selection({nid})
            else:
                collapse = len(self._sel) > 1
            ids = self.selected_ids()
            self._drag = {
                "mode": "resize" if part == "edge" else "move",
                "press": (x, y),
                "tick": t_raw,
                "pitch": self._y_to_pitch(y),
                "anchor": n,
                "ids": ids,
                "orig": {i: self._by_id[i] for i in ids},
                "moved": False,
                "collapse": collapse,
                "nid": nid,
            }
            self._ring(n[_N_PITCH], n[_N_VEL])
            return
        # 空白處
        if self._tool == "draw":
            if not shift:
                self.set_selection(set())
            start = self._snap(t_raw, floor=True)
            pitch = self._y_to_pitch(y)
            self._drag = {"mode": "draw", "press": (x, y), "start": start, "pitch": pitch, "moved": False}
            self._new_rect = (start, start + self._len_ticks(), pitch)
            self._ring(pitch)
            self.update()
        else:
            base = set(self._sel) if shift else set()
            if not shift:
                self.set_selection(set())
            self._drag = {"mode": "rubber", "press": (x, y), "base": base, "moved": False}
            self._rubber = QRect(int(x), int(y), 0, 0)
            self.update()

    def _pick_to(self, tick: float) -> None:
        """從按下的地方到 tick，選起整個小節。"""
        a, b = sorted((self._drag["tick"], tick)) if self._drag else (tick, tick)
        if self._span is not None:
            a, b = (max(self._span[0], min(self._span[1] - 1, t)) for t in (a, b))
        i, j = (max(0, bisect_right(self._bar_ticks, max(0, t)) - 1) for t in (a, b))
        self.set_selection(set())
        self.pick_bars((self._bars[i][0], self._bars[j][0] + self._bars[j][2]))

    def _seek_to(self, x: float) -> None:
        t = max(0.0, self._x_to_tick(x))
        self._playhead_tick = t
        sec = self._tmap.tick_to_seconds(int(t)) if self._tmap is not None else t / (self._tpb * 2.0)
        self.seek_requested.emit(float(sec))
        self.update()

    def _update_vel_drag(self, y: float) -> None:
        d = self._drag
        if not d:
            return
        v = self._vel_from_y(y)
        d["value"] = v
        self._preview = {}
        for i in d["ids"]:
            n = self._by_id.get(i)
            if n:
                self._preview[i] = (n[_N_START], n[_N_END], n[_N_PITCH], v)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        x, y = event.position().x(), event.position().y()
        self._mouse_pos = (x, y)
        d = self._drag
        if d is None:
            hit = self._hit_note(x, y) if self._can_edit() else None
            if hit is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor if hit[1] == "edge" else Qt.CursorShape.SizeAllCursor)
            elif self._can_edit() and self._in_grid(x, y) and self._tool in ("draw", "chord"):
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()
            self._hover_info(x, y)
            return
        mode = d["mode"]
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        if mode == "key":
            if self.RULER_H <= y < self.height() - self.VEL_H:
                self._ring(self._y_to_pitch(y))
        elif mode == "seek":
            self._seek_to(max(self.KEY_W, x))
        elif mode == "bars":
            self._pick_to(self._x_to_tick(max(self.KEY_W, x)))
        elif mode == "vel":
            self._update_vel_drag(y)
        elif mode == "lane":
            t = self._x_to_tick(max(self.KEY_W, x))
            t = max(0, int(round(t)) if alt or not self._snap_on else self._snap(t))
            self._lane_line = (d["tick"], d["value"], t, self._lane_value(y))
            self.hover_text.emit(f"{self._fmt_pos(t)}  {self._lane_line[3]}")
            self.update()
            return
        elif mode in ("move", "resize"):
            px, py = d["press"]
            if not d["moved"] and abs(x - px) < 3 and abs(y - py) < 3:
                return
            d["moved"] = True
            orig = d["orig"]
            if mode == "move":
                anchor = d["anchor"]
                raw = self._x_to_tick(x) - d["tick"]
                if alt or not self._snap_on:
                    dt = int(round(raw))
                else:
                    dt = self._snap(anchor[_N_START] + raw) - anchor[_N_START]
                dt = max(dt, -min(n[_N_START] for n in orig.values()))
                ds = self._y_to_pitch(y) - d["pitch"]
                ds = max(-min(n[_N_PITCH] for n in orig.values()), min(127 - max(n[_N_PITCH] for n in orig.values()), ds))
                d["dt"], d["ds"] = dt, ds
                self._ring(anchor[_N_PITCH] + ds, anchor[_N_VEL])
                self._preview = {
                    i: (n[_N_START] + dt, n[_N_END] + dt, n[_N_PITCH] + ds, n[_N_VEL]) for i, n in orig.items()
                }
            else:
                anchor = d["anchor"]
                tgt = self._x_to_tick(x)
                end = int(round(tgt)) if (alt or not self._snap_on) else self._snap(tgt)
                dur = max(self._min_len(), end - anchor[_N_START])
                d["dur"] = dur
                self._preview = {i: (n[_N_START], n[_N_START] + dur, n[_N_PITCH], n[_N_VEL]) for i, n in orig.items()}
            self.update()
        elif mode == "draw":
            px, _py = d["press"]
            start = d["start"]
            if abs(x - px) >= 4:
                d["moved"] = True
                end = self._snap(self._x_to_tick(x)) if self._snap_on else int(round(self._x_to_tick(x)))
                self._new_rect = (start, start + max(self._min_len(), end - start), d["pitch"])
            else:
                self._new_rect = (start, start + self._len_ticks(), d["pitch"])
            self.update()
        elif mode == "rubber":
            px, py = d["press"]
            self._rubber = QRect(int(px), int(py), int(x - px), int(y - py))
            d["moved"] = d["moved"] or abs(x - px) > 3 or abs(y - py) > 3
            rb = self._rubber.normalized()
            self._sel = set(d["base"]) | self._ids_in_rect(rb)
            self.selection_changed.emit()
            self.update()
        self._hover_info(x, y)

    def _ids_in_rect(self, rb: QRect) -> set[int]:
        t0, t1 = self._x_to_tick(rb.left()), self._x_to_tick(rb.right())
        p_hi, p_lo = self._y_to_pitch(rb.top()), self._y_to_pitch(rb.bottom())
        lo = bisect_left(self._starts, t0 - self._max_dur)
        hi = bisect_right(self._starts, t1)
        out = set()
        for i in range(lo, hi):
            n = self._notes[i]
            if n[_N_END] >= t0 and p_lo <= n[_N_PITCH] <= p_hi and self._inside(n):
                out.add(n[_N_ID])
        return out

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        d = self._drag
        if d is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self._ring(None)
        self._drag = None
        preview, self._preview = self._preview, {}
        new_rect, self._new_rect = self._new_rect, None
        self._rubber = None
        line, self._lane_line = self._lane_line, None
        mode = d["mode"]
        if mode == "lane" and line is not None:
            self.cmd_lane_line(*line)
        elif mode == "move":
            if d.get("moved") and (d.get("dt") or d.get("ds")):
                self.cmd_move(d["ids"], int(d.get("dt", 0)), int(d.get("ds", 0)))
            elif not d.get("moved") and d.get("collapse"):
                self.set_selection({d["nid"]})
        elif mode == "resize":
            if d.get("moved") and "dur" in d:
                a = d["anchor"]
                if d["dur"] != a[_N_END] - a[_N_START] or any(
                    n[_N_END] - n[_N_START] != d["dur"] for n in d["orig"].values()
                ):
                    self.cmd_len(d["ids"], int(d["dur"]))
        elif mode == "draw":
            if new_rect is not None:
                s, e, pi = new_rect
                ids = self.cmd_add_note(s, pi, max(1, e - s))
                if ids:
                    self.set_selection(ids)
        elif mode == "vel":
            v = d.get("value")
            if v is not None:
                changed = [i for i in d["ids"] if i in self._by_id and self._by_id[i][_N_VEL] != v]
                if changed:
                    self.cmd_vel(changed, int(v))
        elif mode == "rubber":
            pass
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        k = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if self.step_mode and not ctrl and self._step_key(k):
            return
        if ctrl and (k == Qt.Key.Key_Y or (shift and k == Qt.Key.Key_Z)):
            self._run("redo")
        elif ctrl and k == Qt.Key.Key_A:
            self.select_all()
        elif ctrl and k == Qt.Key.Key_C:
            self.copy_selection()
        elif ctrl and k == Qt.Key.Key_V:
            self.paste_at(None)
        elif ctrl and k == Qt.Key.Key_Z:
            self._run("undo")
        elif k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selection()
        elif k == Qt.Key.Key_Escape:
            if self._drag is not None:
                self._drag = None
                self._preview = {}
                self._new_rect = None
                self._rubber = None
                self._lane_line = None
            else:
                self.set_selection(set())
                self.pick_bars(None)
            self.update()
        elif k in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.nudge_selection(0, (12 if shift else 1) * (1 if k == Qt.Key.Key_Up else -1))
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = int(round(self._grid_ticks())) if self._snap_on else max(1, self._tpb // 16)
            self.nudge_selection(step * (1 if k == Qt.Key.Key_Right else -1), 0)
        elif k == Qt.Key.Key_D:
            self.tool_wanted.emit("draw")
        elif k == Qt.Key.Key_S and not ctrl:
            self.tool_wanted.emit("select")
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        dy = event.angleDelta().y()
        dx = event.angleDelta().x()
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self._ppb * (1.12 ** (dy / 120.0)), event.position().x())
        elif mods & Qt.KeyboardModifier.AltModifier:
            self._row_h = max(6, min(28, self._row_h + (1 if dy > 0 else -1)))
            self._clamp_scroll()
            self.view_changed.emit()
            self.update()
        elif mods & Qt.KeyboardModifier.ShiftModifier or (dx and not dy):
            self.set_scroll(sx=self._sx - (dy or dx) * 0.5)
            self.view_changed.emit()
        else:
            self.set_scroll(sy=self._sy - dy * 0.4)
            self.view_changed.emit()
        event.accept()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._clamp_scroll()
        self.view_changed.emit()
        super().resizeEvent(event)


SCALE_NAMES = {**MODE_NAMES, "ionian": "伊奧尼安", "aeolian": "艾奧利安", "locrian": "洛克里安", "melodic_minor": "旋律小調",
               "blues": "藍調", "chromatic": "半音階"}


HINTS = {
    "draw": "在空白處點一下就加音符，按住往右拖可以拉長。拖音符是移動，拖右邊緣改長短，按右鍵刪除，Ctrl+Z 復原。",
    "select": "拖出一個框可以選很多音符，按住 Shift 可以加選。選好後一起拖動，按 Delete 刪除，Ctrl+C、Ctrl+V 複製貼上。在最上面的小節數字按住 Shift 拖，可以選幾小節。",
    "chord": "先在「和弦」選一種，再點空白處，就以那個音當根音放上整個和弦。",
    "step": "用電腦鍵盤的 Z 到 M、Q 到 U 輸入音符，每按一次往前一格。按 - 和 = 換八度，左右鍵移動位置。",
}


class PianoRollWidget(QFrame):
    """鋼琴捲簾編輯器：工具列＋畫布＋捲軸。有 session 時可編輯，否則唯讀。"""

    seek_requested = Signal(float)
    step_view_requested = Signal()
    heard = Signal(int, int)  # 點到的音，要不要彈出來由主視窗決定
    asked = Signal(str, str)  # 請 AI 改：指令、使用者說的話
    section_opened = Signal(int)  # 打開第幾段（0 起算），-1 是整首

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
        *,
        session: Any = None,
        executor: Callable[[str], list[Any]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PianoRoll")
        self._theme = theme_manager
        self._session: Any = None
        self._executor = executor
        self._track = ""
        self._cb: Callable[[str, str], None] | None = None
        self._syncing = False
        self._section = -1
        self._busy = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        # ── 工具列：放不下就換行 ──
        self.title_label = QLabel("鋼琴捲簾")
        self.title_label.setObjectName("SectionTitle")
        self.meta_label = QLabel("0 音符")
        self.meta_label.setObjectName("SectionHint")
        self.seq_btn = QPushButton("鼓格")
        self.seq_btn.setObjectName("PianoRollSeqBtn")
        self.seq_btn.setProperty("role", "compact")
        self.seq_btn.setToolTip("換成一格一格的鼓格")
        self.seq_btn.clicked.connect(lambda _=False: self.step_view_requested.emit())
        self.seq_btn.setVisible(False)

        self.where_combo = QComboBox()
        self.where_combo.setObjectName("PianoRollWhereCombo")
        self.where_combo.setToolTip("選一段就只看、只改那一段，其他段落會變淡，也不會被動到")
        self.where_combo.activated.connect(lambda i: self.open_section(i - 1))
        self.loop_check = QCheckBox("只循環這一段")
        self.loop_check.setObjectName("PianoRollLoopCheck")
        self.loop_check.clicked.connect(self._on_loop)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self.tool_draw_btn = self._tool_btn("繪製", "draw", "點空白處新增音符（拖曳設定長度）· D")
        self.tool_select_btn = self._tool_btn("選取", "select", "點選／Shift 加選／框選 · S")
        self.tool_chord_btn = self._tool_btn("和弦", "chord", "點擊位置的音高當根音，一次放上和弦")
        self.tool_draw_btn.setChecked(True)

        self.snap_check = QCheckBox("吸附")
        self.snap_check.setObjectName("PianoRollSnapCheck")
        self.snap_check.setChecked(True)
        self.grid_combo = QComboBox()
        self.grid_combo.setObjectName("PianoRollGridCombo")
        self.grid_combo.addItems(GRID_CHOICES)
        self.grid_combo.setCurrentText("1/16")
        self.len_combo = QComboBox()
        self.len_combo.setObjectName("PianoRollLenCombo")
        self.len_combo.addItems(LENGTH_CHOICES)
        self.len_combo.setCurrentText("1/8")
        self.chord_combo = QComboBox()
        self.chord_combo.setObjectName("PianoRollChordCombo")
        self.chord_combo.addItems(list(CHORD_TYPES))
        self.tools_btn = QPushButton("音符工具")
        self.tools_btn.setObjectName("PianoRollToolsBtn")
        self.tools_btn.setProperty("role", "compact")
        self.tools_btn.setToolTip("連奏、搖擺、漸強、琶音等等。有選取音符就只動選取的，否則整軌")
        self.tools_btn.clicked.connect(lambda: self.build_tools_menu().exec(self.tools_btn.mapToGlobal(self.tools_btn.rect().bottomLeft())))
        self.lane_combo = QComboBox()
        self.lane_combo.setObjectName("PianoRollLaneCombo")
        self.lane_combo.setToolTip("下方那一條要編輯什麼。控制器用拖的畫線，按右鍵整條清掉")
        self.lane_combo.addItem("力度", "")
        for name, label in controls.LABELS.items():
            self.lane_combo.addItem(label, name)
        self.lane_combo.currentIndexChanged.connect(lambda _i: self._sync_lane())
        self.ghost_check = QCheckBox("淡淡顯示其他軌")
        self.ghost_check.setObjectName("PianoRollGhostCheck")
        self.sound_check = QCheckBox("點音符時出聲")
        self.sound_check.setObjectName("PianoRollSoundCheck")
        self.sound_check.setChecked(True)
        self.vel_spin = QSpinBox()
        self.vel_spin.setObjectName("PianoRollVelSpin")
        self.vel_spin.setRange(1, 127)
        self.vel_spin.setValue(80)
        self.zoom_out_btn = QPushButton("－")
        self.zoom_out_btn.setObjectName("PianoRollZoomOutBtn")
        self.zoom_out_btn.setProperty("role", "compact")
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setObjectName("PianoRollZoomSlider")
        self.zoom_slider.setRange(12, 260)
        self.zoom_slider.setValue(80)
        self.zoom_slider.setFixedWidth(96)
        self.zoom_in_btn = QPushButton("＋")
        self.zoom_in_btn.setObjectName("PianoRollZoomInBtn")
        self.zoom_in_btn.setProperty("role", "compact")
        self.quant_btn = QPushButton("量化")
        self.quant_btn.setObjectName("PianoRollQuantizeBtn")
        self.quant_btn.setProperty("role", "compact")
        self.quant_btn.setToolTip("依「格線」量化：有選取音符就只量化選取，否則整軌")
        self.quant_strength = QSpinBox()
        self.quant_strength.setObjectName("PianoRollQuantStrength")
        self.quant_strength.setRange(1, 100)
        self.quant_strength.setValue(100)
        self.quant_strength.setSuffix(" %")
        self.scale_root_combo = QComboBox()
        self.scale_root_combo.setObjectName("PianoRollScaleRoot")
        self.scale_root_combo.addItems(NOTE_NAMES)
        self.scale_mode_combo = QComboBox()
        self.scale_mode_combo.setObjectName("PianoRollScaleMode")
        self.scale_mode_combo.addItem("不限", "off")
        for m in SCALES:
            self.scale_mode_combo.addItem(SCALE_NAMES.get(m, m), m)
        self.info_label = QLabel("")
        self.info_label.setObjectName("SectionHint")
        f = self.info_label.font()
        if theme_manager is not None:
            f.setFamily(theme_manager.font_family("mono").split(",")[0].strip().strip('"'))
        self.info_label.setFont(f)
        self.step_btn = QPushButton("步進輸入")
        self.step_btn.setObjectName("PianoRollStepBtn")
        self.step_btn.setProperty("role", "compact")
        self.step_btn.setCheckable(True)
        self.step_btn.setToolTip("電腦鍵盤 Z–M／Q–U 輸入音符；- = 換八度；←→ 移游標；點畫面定位")
        self.midi_btn = QPushButton("MIDI 鍵盤")
        self.midi_btn.setObjectName("PianoRollMidiBtn")
        self.midi_btn.setProperty("role", "compact")
        self.midi_btn.setCheckable(True)
        names, why = midi_input_names()
        self.midi_btn.setEnabled(bool(names))
        self.midi_btn.setToolTip(why or f"用 {names[0]} 步進輸入")
        self._midi_port: Any = None
        self._midi_q: deque[midi_in.Event] = deque()
        self._midi_timer = QTimer(self)
        self._midi_timer.setInterval(15)
        self._midi_timer.timeout.connect(self._poll_midi)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.title_label)
        head.addWidget(self.where_combo)
        head.addWidget(self.loop_check)
        head.addWidget(self.meta_label)
        head.addWidget(self.seq_btn)
        head.addStretch(1)
        head.addWidget(self.info_label)
        head.addWidget(cluster(self.zoom_out_btn, self.zoom_slider, self.zoom_in_btn))
        lay.addLayout(head)
        self.tools = QWidget()
        tools = FlowLayout(self.tools)
        for box in (
            cluster(self.tool_draw_btn, self.tool_select_btn, self.tool_chord_btn, gap=4),
            cluster(self.snap_check, self.grid_combo),
            cluster("長度", self.len_combo),
            cluster("力度", self.vel_spin),
            cluster("和弦", self.chord_combo),
            cluster("音階", self.scale_root_combo, self.scale_mode_combo),
            cluster(self.quant_btn, self.quant_strength),
            self.tools_btn,
            cluster("下方", self.lane_combo),
            cluster(self.step_btn, self.midi_btn, gap=4),
            self.ghost_check,
            self.sound_check,
        ):
            tools.addWidget(box)
        lay.addWidget(self.tools)
        self.hint_label = QLabel(HINTS["draw"])
        self.hint_label.setObjectName("SectionHint")
        self.hint_label.setWordWrap(True)
        lay.addWidget(self.hint_label)
        self.ask_box = self._ask_row()
        lay.addWidget(self.ask_box)

        # ── 畫布＋捲軸 ──
        self.canvas = _PianoRollCanvas(theme_manager=self._theme)
        self.vbar = QScrollBar(Qt.Orientation.Vertical)
        self.vbar.setObjectName("PianoRollVBar")
        self.hbar = QScrollBar(Qt.Orientation.Horizontal)
        self.hbar.setObjectName("PianoRollHBar")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(self.canvas, 0, 0)
        grid.addWidget(self.vbar, 0, 1)
        grid.addWidget(self.hbar, 1, 0)
        lay.addLayout(grid, 1)

        self.canvas.seek_requested.connect(self.seek_requested.emit)
        self.canvas.view_changed.connect(self._sync_bars)
        self.canvas.selection_changed.connect(self._update_meta)
        self.canvas.selection_changed.connect(self._sync_ask)
        self.canvas.bars_picked.connect(self._sync_ask)
        self.canvas.hover_text.connect(self.info_label.setText)
        self.canvas.heard.connect(lambda p, v: self.heard.emit(p, v) if self.sound_check.isChecked() or not v else None)
        self.canvas.zoom_changed.connect(self._on_canvas_zoom)
        self.hbar.valueChanged.connect(lambda v: self._on_bar(v, None))
        self.vbar.valueChanged.connect(lambda v: self._on_bar(None, v))
        self.zoom_slider.valueChanged.connect(lambda v: self.canvas.set_zoom(float(v)))
        self.zoom_out_btn.clicked.connect(lambda: self.zoom_slider.setValue(max(12, self.zoom_slider.value() - 20)))
        self.zoom_in_btn.clicked.connect(lambda: self.zoom_slider.setValue(min(260, self.zoom_slider.value() + 20)))
        self._tool_group.buttonClicked.connect(lambda b: (self.canvas.set_tool(str(b.property("tool"))), self._sync_hint()))
        self.canvas.tool_wanted.connect(lambda t: (self.tool_draw_btn if t == "draw" else self.tool_select_btn).click())
        self.snap_check.toggled.connect(self.canvas.set_snap)
        self.grid_combo.currentTextChanged.connect(self.canvas.set_grid)
        self.len_combo.currentTextChanged.connect(self.canvas.set_note_length)
        self.vel_spin.valueChanged.connect(self.canvas.set_default_velocity)
        self.chord_combo.currentTextChanged.connect(self.canvas.set_chord_type)
        self.ghost_check.toggled.connect(self._on_ghost_toggled)
        self.quant_btn.clicked.connect(self._on_quantize)
        self.step_btn.toggled.connect(self._on_step_toggled)
        self.midi_btn.toggled.connect(self._on_midi_toggled)
        self.scale_root_combo.currentTextChanged.connect(self._on_scale_changed)
        self.scale_mode_combo.currentTextChanged.connect(self._on_scale_changed)
        self.canvas.set_grid("1/16")
        self.canvas.set_note_length("1/8")
        self.canvas.run_command = self._exec

        if session is not None:
            self.bind_session(session)

    # ── 請 AI 改選到的地方 ──
    def _ask_row(self) -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.scope_label = QLabel("")
        self.scope_label.setObjectName("SectionHint")
        self.ask_edit = QLineEdit()
        self.ask_edit.setObjectName("PianoRollAskEdit")
        self.ask_edit.setPlaceholderText("請 Eunomos 改這裡，例如：往上走、簡單一點、最後輕下來")
        self.ask_edit.setMaxLength(200)
        self.ask_edit.returnPressed.connect(self._ask)

        def button(text: str, tip: str, fn: Callable[[], None]) -> QPushButton:
            b = QPushButton(text)
            b.setProperty("role", "compact")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False: fn())
            return b

        self.ask_btn = button("照這句話改", "只改選到的地方，前後的音都不動", self._ask)
        self.redo_btn = button("重寫這裡", "選到的地方換一批新的音，接著前後的音樂寫", self._redo)
        self.swap_btn = button("換一個版本", "剛才重寫的地方，換成同時寫好的另一個版本", lambda: self.asked.emit("song swap\nrun", ""))
        self.band_check = QCheckBox("每一軌一起")
        self.band_check.setToolTip("同樣的小節，每一件樂器都改")
        self.band_check.toggled.connect(lambda _on: self._sync_ask())
        self.lock_btn = button("鎖住", "鎖住的音，AI 重寫時不會動。親手改過的音會自動鎖住，左邊有一條亮線", self._lock)
        row.addWidget(self.scope_label)
        row.addWidget(self.ask_edit, 1)
        for w in (self.ask_btn, self.redo_btn, self.swap_btn, self.band_check, self.lock_btn):
            row.addWidget(w)
        return box

    def scope(self) -> str:
        """現在選到哪裡，寫成指令用的樣子；沒有選就是空的。"""
        c = self.canvas
        ids = c.selected_ids()
        if ids and not self.band_check.isChecked():
            return f"ids {','.join(map(str, ids))}"
        if ids:
            here = [c._by_id[i] for i in ids]
            a, b = min(n[_N_START] for n in here), max(n[_N_END] for n in here)
            i, j = (max(0, bisect_right(c._bar_ticks, t) - 1) for t in (a, max(a, b - 1)))
            return f"{c._bars[i][1]}-{c._bars[j][1]}"
        span = c.picked_bars() or c._span
        if span is None:
            return ""
        i, j = (max(0, bisect_right(c._bar_ticks, t) - 1) for t in (span[0], span[1] - 1))
        return f"{c._bars[i][1]}-{c._bars[j][1]}"

    def _sync_ask(self) -> None:
        where, ids = self.scope(), self.canvas.selected_ids()
        if where.startswith("ids"):
            text = f"選了 {len(ids)} 個音"
        elif where:
            a, b = where.split("-")
            text = f"第 {a} 小節" if a == b else f"第 {a}～{b} 小節"
        else:
            text = "先選幾個音，或選一段"
        self.scope_label.setText(text)
        ready = bool(where) and not self._busy and self._session is not None
        for w in (self.ask_btn, self.redo_btn):
            w.setEnabled(ready)
        self.lock_btn.setEnabled(ready and not self.band_check.isChecked())
        own = self.canvas._own
        self.lock_btn.setText("解開" if ids and set(ids) <= own else "鎖住")
        many = self._session.redo_versions if self._session is not None else (0, 0)
        self.swap_btn.setVisible(many[1] > 1)
        self.swap_btn.setText(f"換一個版本（{many[0]}/{many[1]}）")
        self.swap_btn.setEnabled(not self._busy)

    def _who(self) -> str:
        return "all" if self.band_check.isChecked() else _q(self._track)

    def _ask(self) -> None:
        said = self.ask_edit.text().replace('"', "").strip()
        if not said:
            self.ask_edit.setFocus()
        elif self.ask_btn.isEnabled():
            self.ask_edit.clear()
            self.asked.emit(f'song ask {self._who()} {self.scope()} "{said}"\nrun', said)

    def _redo(self) -> None:
        self.asked.emit(f"song redo {self._who()} {self.scope()}\nrun", "")

    def _lock(self) -> None:
        ids = self.canvas.selected_ids()
        verb = "unlock" if ids and set(ids) <= self.canvas._own else "lock"
        span = self.canvas.picked_bars() or self.canvas._span
        where = f"ids {','.join(map(str, ids))}" if ids else f"range {self.canvas._fmt_pos(span[0])}-{self.canvas._fmt_pos(span[1])}"  # type: ignore[index]
        self._exec(f"note {verb} {_q(self._track)} {where}")

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.ask_edit.setEnabled(not busy)
        self._sync_ask()

    # ── 單獨打開一段 ──
    def open_section(self, index: int) -> None:
        """只看、只改第幾段（0 起算）；-1 是整首。"""
        spans = section_spans(self._session) if self._session is not None else []
        self._section = index if 0 <= index < len(spans) else -1
        self._sync_sections()
        m = self._session.edit_model if self._session is not None else None
        if self._section < 0 or m is None:
            self.canvas.set_span(None)
        else:
            _, a, b = spans[self._section]
            self.canvas.set_span((m.bar_to_tick(a), m.bar_to_tick(b + 1)))
        self.section_opened.emit(self._section)

    def _sync_sections(self) -> None:
        s = self._session
        spans = section_spans(s) if s is not None else []
        self._section = min(self._section, len(spans) - 1)
        self.where_combo.blockSignals(True)
        self.where_combo.clear()
        self.where_combo.addItem("整首")
        for name, a, b in spans:
            self.where_combo.addItem(f"{name}（第 {a}～{b} 小節）")
        self.where_combo.setCurrentIndex(self._section + 1)
        self.where_combo.blockSignals(False)
        self.where_combo.setVisible(bool(spans))
        self.loop_check.setVisible(self._section >= 0)
        self.loop_check.setChecked(self._section >= 0 and s.loop_range == spans[self._section][1:])

    def _on_loop(self, on: bool) -> None:
        _, a, b = section_spans(self._session)[self._section]
        self._exec(f"loop {a}-{b}" if on else "loop off")

    # ── 小工具 ──
    def _tool_btn(self, text: str, tool: str, tip: str) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName(f"PianoRollTool_{tool}")
        b.setProperty("role", "tool")
        b.setProperty("tool", tool)
        b.setCheckable(True)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tool_group.addButton(b)
        return b

    def _exec(self, text: str) -> list[Any]:
        done: list[Any] = []
        try:
            if self._executor is not None:
                done = self._executor(text) or []
            elif self._session is not None:
                done = self._session.execute_script(text)
            bad = next((r.message for r in done if not getattr(r, "ok", True)), "")
        except Exception as exc:  # 指令錯誤不應讓介面當掉
            bad = str(exc)
        self._sync_hint(bad)
        return done

    def _sync_hint(self, bad: str = "") -> None:
        """畫布上面那一行：平常寫怎麼操作，改不動的時候寫為什麼。"""
        tool = "step" if self.canvas.step_mode else self.canvas._tool
        self.hint_label.setText(f"沒有改到：{bad}" if bad else HINTS[tool])

    def _sync_bars(self) -> None:
        c = self.canvas
        sx, sy = c.scroll_pos()
        self.hbar.blockSignals(True)
        self.vbar.blockSignals(True)
        low, high = c.scroll_limits()
        self.hbar.setRange(int(low), int(high))
        self.hbar.setPageStep(c._grid_w())
        self.hbar.setValue(int(sx))
        self.vbar.setRange(0, max(0, int(c.content_height() - c._grid_h())))
        self.vbar.setPageStep(c._grid_h())
        self.vbar.setValue(int(sy))
        self.hbar.blockSignals(False)
        self.vbar.blockSignals(False)

    def _on_bar(self, sx: int | None, sy: int | None) -> None:
        self.canvas.set_scroll(sx, sy)

    def _on_canvas_zoom(self, ppb: float) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(max(12, min(260, ppb))))
        self.zoom_slider.blockSignals(False)

    def _update_meta(self) -> None:
        n, s = self.canvas.note_count(), len(self.canvas.selected_ids())
        grp = self.canvas._group_name.split("/")[0]
        self.meta_label.setText(f"{n} 音符" + (f" · 已選 {s}" if s else "") + f" · {GROUP_NAMES.get(grp, grp)}")

    def _on_ghost_toggled(self, on: bool) -> None:
        self.canvas.set_ghost_visible(on)
        if on:
            self.refresh()

    def _sync_lane(self) -> None:
        name = self.lane_combo.currentData() or ""
        pts: list[tuple[int, int]] = []
        if name and self._session is not None:
            try:
                pts = self._session.control_points(self._track, name)
            except Exception:  # 這一軌還沒有音符
                pts = []
        self.canvas.set_lane(name, pts)

    def build_tools_menu(self) -> QMenu:
        c = self.canvas
        menu = QMenu(self)

        def group(title: str, *items: tuple[str, str, str]) -> None:
            sub = menu.addMenu(title)
            for label, tool, tail in items:
                sub.addAction(label, lambda t=tool, a=tail: c.cmd_tool(t, a))

        menu.addAction("連奏：每個音接到下一個音", lambda: c.cmd_tool("legato"))
        g = c._grid_txt
        group(f"搖擺（{g}）", ("輕輕的", "swing", f"{g} 56"), ("中等", "swing", f"{g} 62"), ("像三連音", "swing", f"{g} 66.7"))
        group("力度", ("漸強", "ramp", "45 100"), ("漸弱", "ramp", "100 45"))
        sub = menu.actions()[-1].menu()
        sub.addAction("自訂…", self._ask_ramp)
        menu.addAction("擬人：時間和力度稍微不整齊", lambda: c.cmd_tool("humanize"))
        group("刷弦", ("由低到高", "strum", "25"), ("由高到低", "strum", "-25"))
        group(f"拆成琶音（{g}）", ("往上", "arp", f"{g} up"), ("往下", "arp", f"{g} down"), ("上下來回", "arp", f"{g} updown"), ("照輸入順序", "arp", f"{g} played"))
        menu.addSeparator()
        menu.addAction("倒著彈", lambda: c.cmd_tool("reverse"))
        menu.addAction("上下顛倒", lambda: c.cmd_tool("invert"))
        group("伸縮", ("慢一倍", "stretch", "2"), ("快一倍", "stretch", "0.5"), ("一倍半", "stretch", "1.5"))
        menu.addAction("移到音階裡", lambda: c.cmd_tool("snap")).setEnabled(self._session is not None and self._session.scale is not None)
        menu.addSeparator()
        menu.addAction("在播放位置切開", lambda: c.cmd_tool("split", c._fmt_pos(int(c._playhead_tick))))
        menu.addAction("把同一個音接起來", lambda: c.cmd_tool("join"))
        return menu

    def _ask_ramp(self) -> None:
        text, ok = QInputDialog.getText(self, "力度漸變", "從多少到多少（1～127）", text="60 100")
        if ok and len(text.split()) == 2:
            self.canvas.cmd_tool("ramp", text.strip())

    def _on_quantize(self) -> None:
        sel = bool(self.canvas.selected_ids())
        self.canvas.cmd_quantize(self.quant_strength.value(), selection_only=sel)

    def _on_scale_changed(self, *_a: Any) -> None:
        if self._syncing or self._session is None:
            return
        mode = self.scale_mode_combo.currentData()
        if mode == "off":
            if self._session.scale is not None:
                self._exec("scale off")
        else:
            self._exec(f"scale {self.scale_root_combo.currentText()} {mode}")

    # ── session 綁定 ──
    def bind_session(self, session: Any, track_id: str | None = None, group_name: str | None = None) -> None:
        self.detach()
        self._session = session
        if track_id is not None:
            self._track = track_id
        if group_name is not None:
            self.canvas._group_name = group_name
        self.canvas.track_key = self._track
        self.ask_box.setVisible(True)
        self.canvas.model_fn = lambda: session.edit_model
        self.canvas.playhead_tick_fn = None
        self.canvas.set_readonly(False)
        ref = weakref.ref(self)

        def cb(kind: str, raw: str) -> None:
            w = ref()
            if w is None:
                try:
                    session.on_edit_changed.remove(cb)
                except ValueError:
                    pass
                return
            try:
                w._on_edit_changed(kind, raw)
            except RuntimeError:  # 視窗已被 Qt 回收
                try:
                    session.on_edit_changed.remove(cb)
                except ValueError:
                    pass

        self._cb = cb
        session.on_edit_changed.append(cb)
        self.refresh()
        self.canvas.center_on_notes()

    def _on_step_toggled(self, on: bool) -> None:
        if not on:
            self.midi_btn.setChecked(False)
        self.canvas.set_step_mode(on)
        self._sync_hint()

    def _on_midi_toggled(self, on: bool) -> None:
        self._midi_timer.stop()
        if self._midi_port is not None:
            self._midi_port.close()
            self._midi_port = None
        if on:
            try:
                self._midi_q.clear()
                self._midi_port = midi_in.MidiInput(0, self._midi_q.append)
            except Exception as exc:
                self.info_label.setText(f"無法打開 MIDI 鍵盤：{exc}")
                self.midi_btn.setChecked(False)
                return
            self.step_btn.setChecked(True)
            self._midi_timer.start()

    def _poll_midi(self) -> None:
        while self._midi_q:
            _, st, pitch, vel = self._midi_q.popleft()
            if st & 0xF0 == 0x90 and vel > 0:
                self.canvas.step_input(pitch, vel)

    def detach(self) -> None:
        self.midi_btn.setChecked(False)
        if self._session is not None and self._cb is not None:
            try:
                self._session.on_edit_changed.remove(self._cb)
            except ValueError:
                pass
        self._cb = None

    def _on_edit_changed(self, kind: str, raw: str) -> None:
        self.refresh()

    def refresh(self) -> None:
        """從 session 的編輯模型重新讀取（編輯後、undo 後都會呼叫）。"""
        s = self._session
        if s is None:
            return
        m = s.edit_model
        c = self.canvas
        if m is None:
            c.set_content([], tpb=480, bars=[], tmap=None, end_tick=0)
            return
        try:
            en = m.notes(self._track)
        except Exception:
            en = []
        notes = [(n.start, n.start + n.dur, n.pitch, n.vel, n.id) for n in en]
        tpb = m.tpb
        end = max([m.end_tick()] + [n[1] for n in notes] + [0])
        sigs = m.timesig_events()
        bars: list[tuple[int, int, int, int]] = []
        b = 1
        while True:
            t = m.bar_to_tick(b)
            blen = m.bar_length_ticks(b)
            den = 4
            for st, _nn, dd in sigs:
                if st <= t:
                    den = dd
            bars.append((t, b, blen, max(1, tpb * 4 // den)))
            if t >= end + blen or b >= 3000:
                break
            b += 1
        c.set_content(notes, tpb=tpb, bars=bars, tmap=m.tempo_map(), end_tick=end + bars[-1][2])
        c.set_scale_pcs(s.scale_pitch_classes())
        c.set_own(frozenset(n.id for n in en if n.own))
        self._sync_sections()
        spans = section_spans(s)
        c.move_span((m.bar_to_tick(spans[self._section][1]), m.bar_to_tick(spans[self._section][2] + 1)) if self._section >= 0 else None)
        self._sync_lane()
        self._sync_ask()
        lp = s.loop_range
        c.set_loop_ticks((m.bar_to_tick(lp[0]), m.bar_to_tick(lp[1] + 1)) if lp else None)
        self._sync_scale_ui()
        if self.ghost_check.isChecked():
            groups = {t["id"]: f"{t.get('group', 'other')}/{t['id']}" for t in (s.recipe or {}).get("tracks", [])}
            ghosts = []
            for key in m.keys():
                if key == self._track:
                    continue
                gn = [(n.start, n.start + n.dur, n.pitch) for n in m.notes(key)]
                if gn:
                    ghosts.append((groups.get(key, f"other/{key}"), gn))
            c.set_ghosts(ghosts)
        self.title_label.setText(self._shown_name())
        self._update_meta()

    def _shown_name(self) -> str:
        rec = (self._session.recipe or {}) if self._session is not None else {}
        tr = next((t for t in rec.get("tracks", []) if str(t["id"]) == self._track), None)
        return track_title(tr) if tr else display_track_name(self._track)

    def _sync_scale_ui(self) -> None:
        sc = self._session.scale if self._session is not None else None
        self._syncing = True
        try:
            if sc:
                self.scale_root_combo.setCurrentText(sc[0])
                self.scale_mode_combo.setCurrentIndex(self.scale_mode_combo.findData(sc[1]))
            else:
                self.scale_mode_combo.setCurrentIndex(0)
        finally:
            self._syncing = False

    # ── 舊式唯讀載入（無 session）──
    def load_track(
        self,
        track_id: str,
        notes: list[tuple[Any, ...]],
        *,
        length_s: float,
        tempo_map: TempoMap | None = None,
        beats_per_bar: int = 4,
        group_name: str = "other",
    ) -> None:
        self._track = track_id
        tpb = tempo_map.ticks_per_beat if tempo_map is not None else 480
        recs = []
        for i, n in enumerate(notes):
            s = int(round(seconds_to_tick(tempo_map, float(n[0]), tpb)))
            e = int(round(seconds_to_tick(tempo_map, max(float(n[1]), float(n[0]) + 0.02), tpb)))
            recs.append((s, max(s + 1, e), int(n[2]), max(1, min(127, int(n[3]))), i + 1))
        bar_len = tpb * max(1, beats_per_bar)
        end = max([int(seconds_to_tick(tempo_map, length_s, tpb))] + [r[1] for r in recs])
        bars = []
        b = 0
        while b * bar_len <= end + bar_len and b < 3000:
            bars.append((b * bar_len, b + 1, bar_len, tpb))
            b += 1
        self.canvas.set_readonly(True)
        self.ask_box.setVisible(False)
        self.where_combo.setVisible(False)
        self.loop_check.setVisible(False)
        self.canvas.set_content(recs, tpb=tpb, bars=bars, tmap=tempo_map, end_tick=end + bar_len, group_name=group_name)
        self.canvas.center_on_notes()
        self.title_label.setText(display_track_name(track_id))
        self._update_meta()

    def set_playhead_s(self, sec: float) -> None:
        self.canvas.set_playhead_s(sec)


class PianoRollDialog(QDialog):
    """捲簾與鼓格的編輯區，由主視窗放在畫面中間（有 session 時可編輯，指令經 executor 以滑鼠來源執行）。"""

    seek_requested = Signal(float)

    def __init__(
        self,
        track_id: str,
        notes: list[tuple[Any, ...]],
        *,
        length_s: float,
        tempo_map: TempoMap | None = None,
        beats_per_bar: int = 4,
        group_name: str = "other",
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
        session: Any = None,
        executor: Callable[[str], list[Any]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PianoRollDialog")
        self.track_id = track_id
        self.setWindowTitle(f"鋼琴捲簾 — {track_id}")
        self.resize(1160, 680)
        if theme_manager is not None:
            theme_manager.apply_to(self)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.piano_roll = PianoRollWidget(theme_manager=theme_manager, parent=self, executor=executor)
        if session is not None and session.edit_model is not None:
            self.piano_roll.bind_session(session, track_id, group_name)
        else:
            self.piano_roll.load_track(
                track_id,
                notes,
                length_s=length_s,
                tempo_map=tempo_map,
                beats_per_bar=beats_per_bar,
                group_name=group_name,
            )
        self.piano_roll.seek_requested.connect(self.seek_requested.emit)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.piano_roll)
        lay.addWidget(self.stack, 1)
        self.step_seq: Any = None
        self._step_args = (session, track_id, theme_manager, executor)
        if session is not None and session.edit_model is not None:
            self.piano_roll.seq_btn.setVisible(True)
            self.piano_roll.step_view_requested.connect(self.show_step_view)
            tr = next((t for t in session.recipe.get("tracks", []) if t["id"] == track_id), {})
            if tr.get("instrument_type") == "sampler":
                self.show_step_view()

    def show_step_view(self) -> None:
        if self.step_seq is None:
            from eunomos.gui.widgets.step_seq import StepSeqWidget

            session, track_id, theme, executor = self._step_args
            self.step_seq = StepSeqWidget(session, track_id, theme, self, executor=executor)
            self.step_seq.roll_view_requested.connect(self.show_roll_view)
            self.stack.addWidget(self.step_seq)
        self.stack.setCurrentWidget(self.step_seq)

    def show_roll_view(self) -> None:
        self.stack.setCurrentWidget(self.piano_roll)

    def _detach(self) -> None:
        self.piano_roll.detach()
        if self.step_seq is not None:
            self.step_seq.detach()

    def set_playhead_s(self, sec: float) -> None:
        self.piano_roll.set_playhead_s(sec)
        if self.step_seq is not None:
            self.step_seq.set_playhead_s(sec)

    def done(self, r: int) -> None:  # type: ignore[override]
        self._detach()
        super().done(r)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._detach()
        super().closeEvent(event)
