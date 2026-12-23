"""編曲軌道視圖元件（ArrangementViewWidget）。

版面（第 4.4 節與設計稿）：
- 左側固定 168px 軌道標頭：群組色條、軌名、音源標籤；橫向捲動時標頭不動。
- 上方尺標：段落帶（名稱＋等寬「BAR a–b」），播放頭以 accent 色線＋尺標上的小三角表示。
- 音符顏色與軌頭色條皆取自 `ThemeManager.group_color()`（全介面共用同一份群組色）。
- 橫軸依 `TempoMap` 繪製小節／拍線；視窗裁剪確保數千音符皆流暢。
- 點擊定位播放頭；雙擊任一軌道打開唯讀鋼琴捲簾（`track_double_clicked(track_id)`）。
"""

from __future__ import annotations

import weakref
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import soundfile as sf
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from eunomos.console.parser import quote as _q
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.assets.config import resolve_vst3_plugin
from eunomos.engine.audio_clips import FADE_KEY, waveform_peaks
from eunomos.engine.fxchain import FX_DEFAULTS
from eunomos.engine.midi_edit import pitch_name
from eunomos.engine.midi_io import TempoMap, load_midi
from eunomos.engine.plugin_scan import INSTRUMENT
from eunomos.engine.synth import PRESET_NAMES
from eunomos.gui.widgets.fx_dialogs import InstrumentWindow, SynthDialog, ask_db, param_range, pick_plugin
from eunomos.gui.theme import ThemeManager
from eunomos.speak import english
from eunomos.gui.widgets.piano_roll import _build_bar_beat_times
from eunomos.gui.widgets.track_style import draw_nine, source_tag, track_color, track_title


def _ask_text(parent: QWidget | None, title: str, label: str, text: str = "") -> str | None:
    """小輸入框（測試可 monkeypatch 此函式）。取消或空白回傳 None。"""
    val, ok = QInputDialog.getText(parent, title, label, text=text)
    val = val.strip()
    return val if ok and val else None


#: 軌道顏色（水彩的淡色）
TRACK_COLORS = (("陶土", "c98a6e"), ("玫瑰", "b06b70"), ("芥末", "c2a14d"), ("苔綠", "7a9e6c"), ("青瓷", "6fa39b"), ("雨藍", "6f8fb0"),
                ("鳶尾", "8a7fb0"), ("灰褐", "8d8073"))
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff")
AUDIO_FILTER = "音訊 (" + " ".join(f"*{x}" for x in AUDIO_EXTS) + ")"
PEAK_BIN = 512
FI, FO = FADE_KEY["in"], FADE_KEY["out"]


def _ask_tune(parent: QWidget | None, strength: float, scale: str) -> tuple[float, str] | None:
    """修音對話框：回傳 (強度 0–100, 音階)；取消回傳 None（測試可 monkeypatch）。"""
    dlg = QDialog(parent)
    dlg.setWindowTitle("修音")
    form = QFormLayout(dlg)
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(int(round(strength)))
    edit = QLineEdit(scale)
    edit.setPlaceholderText("例 A:minor；空白＝半音階")
    form.addRow("強度（0＝關）", spin)
    form.addRow("音階", edit)
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    form.addRow(box)
    return (float(spin.value()), edit.text().strip()) if dlg.exec() else None


def _ask_semitones(parent: QWidget | None, cur: float) -> float | None:
    val, ok = QInputDialog.getDouble(parent, "移調", "半音（-24～24）", cur, -24.0, 24.0, 2)
    return float(val) if ok else None


class _NotesDialog(QDialog):
    """片段偵測到的音：勾選＝不修。"""

    def __init__(self, notes: list[dict[str, Any]], tuned: bool, toggle: Callable[[int, bool], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("檢視音高")
        self.resize(360, 380)
        lay = QVBoxLayout(self)
        tip = QLabel("勾選＝不修（時間為原檔秒數）" if tuned else "先打開修音，才能勾選不修的音。")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        self.list = QListWidget()
        for n in notes:
            near = int(round(n["pitch"]))
            it = QListWidgetItem(f"不修　#{n['n']}　{pitch_name(near)}　{(n['pitch'] - near) * 100:+.0f} 音分　{n['t0']:.2f}–{n['t1']:.2f} 秒")
            it.setData(Qt.ItemDataRole.UserRole, int(n["n"]))
            if not tuned:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            it.setCheckState(Qt.CheckState.Checked if n.get("skip") else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        self.list.itemChanged.connect(lambda it: toggle(it.data(Qt.ItemDataRole.UserRole), it.checkState() == Qt.CheckState.Checked))
        lay.addWidget(self.list, 1)


def _pick_audio_file(parent: QWidget | None) -> str | None:
    """選音訊檔（測試可 monkeypatch 此函式）。取消回傳 None。"""
    path, _ = QFileDialog.getOpenFileName(parent, "匯入音訊", "", AUDIO_FILTER)
    return path or None


def _pick_midi_file(parent: QWidget | None) -> str | None:
    """選 MIDI 檔（測試可 monkeypatch 此函式）。取消回傳 None。"""
    path, _ = QFileDialog.getOpenFileName(parent, "匯入 MIDI 檔", "", "MIDI (*.mid *.midi)")
    return path or None


def _pos(t: float) -> str:
    """指令位置（秒，毫秒以下四捨五入到 1e-6，去掉多餘的 0）。"""
    return f"{t:.6f}".rstrip("0").rstrip(".") + "s"


@dataclass
class ArrangementTrackLane:
    track_id: str
    group_name: str
    instrument_type: str
    notes: list[tuple[float, float, int, int]]
    note_t0s: list[float]
    max_note_dur: float
    min_pitch: int
    max_pitch: int
    source: str = ""
    title: str = ""  # 給人看的名字
    mute: bool = False
    solo: bool = False
    kind: str = "midi"
    clips: list[dict[str, Any]] = field(default_factory=list)
    clip_dir: Path | None = None
    takes: list[dict[str, Any]] = field(default_factory=list)
    color: str = ""  # 使用者自己選的顏色


def _take_no(take: dict[str, Any]) -> str:
    """指令裡指錄音用的編號（t3 → 3）。"""
    return str(take["id"]).lstrip("t")


class _ArrangementCanvas(QWidget):
    """編曲主畫布：固定軌頭欄＋段落尺標＋多軌音符區（軌頭與尺標跟著捲動軸黏住視窗邊緣）。"""

    seek_requested = Signal(float)
    track_double_clicked = Signal(str)
    part_double_clicked = Signal(str, int)  # 軌道、第幾段（0 起算）
    edit_command = Signal(str)  # 滑鼠放開時送出的「一條」編輯指令
    ruler_double_clicked = Signal(int)  # 小節號
    context_requested = Signal(object, object)  # (畫布座標 QPointF, 全域座標 QPoint)
    auto_command = Signal(str)  # 自動化車道的編輯指令（一次滑鼠動作一個 script）

    HEADER_W = 168
    RULER_H = 34
    LANE_H = 72
    AUTO_H = 56  # 自動化車道高度（顯示時接在該軌下方）
    TAKE_H = 24  # 錄音層每一列的高度（展開時接在該軌下方、自動化車道之上）

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ArrangementCanvas")
        self._theme = theme_manager
        self._lanes: list[ArrangementTrackLane] = []
        self._sections: list[dict[str, Any]] = []
        self._length_s: float = 10.0
        self._bars: list[tuple[int, float]] = [(1, 0.0)]
        self._bar_ts: list[float] = [0.0]
        self._beats: list[float] = []
        self._px_per_sec: float = 28.0
        self._playhead_s: float = 0.0
        self._selected_lane_idx: int = -1
        self._scroll_x = 0
        self._scroll_y = 0
        self._loop: tuple[int, int] | None = None  # (起始小節, 結束小節)，含
        self._drag: dict[str, Any] | None = None  # 進行中的拖曳預覽
        self._auto: dict[str, dict[str, Any]] = {}  # 軌 id → {"target","pts","range"}（每軌最多一條可見車道）
        self._ys: list[int] = []
        self._open_takes: set[str] = set()  # 已展開錄音層的軌（純檢視狀態）
        self._grid: list[float] = [0.0]  # 拍／小節線（片段吸附用）
        self._src_info: dict[str, tuple[int, float]] = {}  # 音檔路徑 → (取樣率, 秒數)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        if self._theme is not None:
            self._theme.theme_reloaded.connect(lambda _t: self.update())
        self._recalc_size()

    # ── 資料 ───────────────────────────────────────────────────────────
    def set_arrangement_data(
        self,
        lanes: list[ArrangementTrackLane],
        *,
        length_s: float,
        tempo_map: TempoMap | None,
        beats_per_bar: int = 4,
        sections: list[dict[str, Any]] | None = None,
        loop: tuple[int, int] | None = None,
        bars: list[tuple[int, float]] | None = None,
    ) -> None:
        self._lanes = lanes
        self._sections = list(sections or [])
        self._loop = loop
        self._length_s = max(1.0, float(length_s))
        self._bars, self._beats = _build_bar_beat_times(tempo_map, self._length_s, beats_per_bar)
        if bars:  # 拍號有變化時由編輯模型提供精確小節時間
            self._bars = bars
        self._bar_ts = [t for _n, t in self._bars]
        self._grid = sorted({0.0, *self._bar_ts, *self._beats})
        self._selected_lane_idx = -1
        self._recalc_size()
        self.update()

    # ── 自動化車道 ──
    def set_auto(self, auto: dict[str, dict[str, Any]]) -> None:
        self._auto = dict(auto)
        self._recalc_size()
        self.update()

    def _takes_h(self, i: int) -> int:
        lane = self._lanes[i]
        return self.TAKE_H * len(lane.takes) if lane.track_id in self._open_takes else 0

    def _auto_top(self, i: int) -> int:
        return self._ys[i] + self.LANE_H + self._takes_h(i)

    def _row_h(self, i: int) -> int:
        return self.LANE_H + self._takes_h(i) + (self.AUTO_H if self._lanes[i].track_id in self._auto else 0)

    # ── 錄音層 ──
    def take_toggle_rect(self, i: int) -> QRectF:
        return QRectF(self._scroll_x + self.HEADER_W - 76, self._ys[i] + self.LANE_H - 25, 66, 18)

    def mix_button_rect(self, i: int, which: str) -> QRectF:
        """軌頭上的靜音（mute）與獨奏（solo）。"""
        x = self._scroll_x + self.HEADER_W - (66 if which == "mute" else 38)
        return QRectF(x, self._ys[i] + 14, 24, 24)

    def _mix_button_at(self, x: float, y: float) -> tuple[int, str] | None:
        i = self._y_to_lane_idx(y)
        if i < 0 or x >= self._scroll_x + self.HEADER_W:
            return None
        return next(((i, w) for w in ("mute", "solo") if self.mix_button_rect(i, w).contains(x, y)), None)

    def _toggle_mix(self, i: int, which: str) -> None:
        lane = self._lanes[i]
        self.edit_command.emit(f"{which} {_q(lane.track_id)} {'off' if getattr(lane, which) else 'on'}")

    def toggle_takes(self, tid: str) -> None:
        self._open_takes ^= {tid}
        self._recalc_size()
        self.update()

    def take_row_rect(self, i: int, k: int) -> QRectF:
        """第 i 軌第 k 次錄音的波形範圍。"""
        t = self._lanes[i].takes[k]
        x0 = self._time_to_x(float(t["start"]))
        x1 = self._time_to_x(float(t["start"]) + float(t["length_s"]))
        return QRectF(x0, self._ys[i] + self.LANE_H + k * self.TAKE_H + 2, max(2.0, x1 - x0), self.TAKE_H - 4)

    def take_at(self, y: float) -> tuple[int, int] | None:
        """y 落在哪一軌的哪一列錄音。"""
        if y < self._scroll_y + self.RULER_H:
            return None
        for i, top in enumerate(self._ys):
            if top + self.LANE_H <= y < top + self.LANE_H + self._takes_h(i):
                return i, int((y - top - self.LANE_H) // self.TAKE_H)
        return None

    def _take_span(self, d: dict[str, Any]) -> tuple[float, float]:
        t = self._lanes[d["i"]].takes[d["k"]]
        s0, e0 = float(t["start"]), float(t["start"]) + float(t["length_s"])
        sn = (lambda v: v) if d["alt"] else self.snap
        a, b = sorted((sn(d["t0"]), sn(d["t"])))
        return max(s0, min(a, e0)), max(s0, min(b, e0))

    def _paint_takes(self, p: QPainter, rect, i: int, lane: ArrangementTrackLane, col: QColor) -> None:
        c_acc, c_line2 = self._c("accent"), self._c("line2")
        time_x0 = self._scroll_x + self.HEADER_W
        for k, t in enumerate(lane.takes):
            r = self.take_row_rect(i, k)
            p.setPen(QPen(c_line2, 1))
            p.drawLine(int(time_x0), int(r.bottom()) + 2, self.width(), int(r.bottom()) + 2)
            body = QColor(col)
            body.setAlpha(24)
            p.fillRect(r, body)
            used = [
                (self._time_to_x(float(c["start"])), self._time_to_x(float(c["start"]) + float(c["length_s"])))
                for c in lane.clips if c.get("take") == t["id"]
            ]
            hl = QColor(c_acc)
            hl.setAlpha(60)
            for a, b in used:
                p.fillRect(QRectF(a, r.top(), b - a, r.height()), hl)
                p.fillRect(QRectF(a, r.bottom() - 2, b - a, 2), c_acc)
            sr, _dur = self._info(lane, t)
            pk = None
            if sr:
                try:
                    pk = waveform_peaks(Path(lane.clip_dir or ".") / t["file"], PEAK_BIN)
                except Exception:
                    pk = None
            if pk is not None and len(pk):
                ymid, amp = r.center().y(), r.height() / 2 - 2
                bins = sr / PEAK_BIN / self._px_per_sec
                b0 = float(t["src_offset_s"]) * sr / PEAK_BIN
                xa, xb = int(max(r.left(), rect.left() - 1, time_x0)), int(min(r.right(), rect.right() + 1))
                for x in range(xa, xb):
                    i0 = int(b0 + (x - r.left()) * bins)
                    if i0 >= len(pk):
                        break
                    seg = pk[max(0, i0) : max(i0 + 1, int(b0 + (x + 1 - r.left()) * bins))]
                    lo, hi = float(seg[:, 0].min()), float(seg[:, 1].max())
                    p.setPen(QPen(c_acc if any(a <= x < b for a, b in used) else col, 1))
                    p.drawLine(x, int(ymid - min(1.0, hi) * amp), x, int(ymid - max(-1.0, lo) * amp) + 1)
            d = self._drag
            if d is not None and d["kind"] == "take" and d["i"] == i and d["k"] == k:
                a, b = self._take_span(d)
                p.setPen(QPen(c_acc, 1))
                p.setBrush(hl)
                p.drawRect(QRectF(self._time_to_x(a), r.top(), max(1.0, (b - a) * self._px_per_sec), r.height() - 1))
                p.setBrush(Qt.BrushStyle.NoBrush)

    def _rows(self) -> None:
        y = self.RULER_H
        self._ys = []
        for i in range(len(self._lanes)):
            self._ys.append(y)
            y += self._row_h(i)
        self._bottom = y

    def auto_hit(self, y: float) -> int:
        """y 落在某軌自動化車道內 → 該軌索引，否則 -1。"""
        for i, top in enumerate(self._ys):
            if self._lanes[i].track_id in self._auto and self._auto_top(i) <= y < self._auto_top(i) + self.AUTO_H:
                return i
        return -1

    def _auto_y(self, i: int, v: float) -> float:
        lo, hi = self._auto[self._lanes[i].track_id]["range"]
        y0 = self._auto_top(i) + 5
        y1 = self._auto_top(i) + self.AUTO_H - 5
        return y1 - (max(lo, min(hi, v)) - lo) / (hi - lo) * (y1 - y0)

    def _auto_value(self, i: int, y: float) -> float:
        lo, hi = self._auto[self._lanes[i].track_id]["range"]
        y0 = self._auto_top(i) + 5
        y1 = self._auto_top(i) + self.AUTO_H - 5
        return lo + max(0.0, min(1.0, (y1 - y) / (y1 - y0))) * (hi - lo)

    def auto_point_at(self, i: int, x: float, y: float) -> int:
        """離 (x, y) 6px 內最近的點索引，沒有回傳 -1。"""
        best, best_d = -1, 7.0
        for k, pt in enumerate(self._auto[self._lanes[i].track_id]["pts"]):
            d = max(abs(self._time_to_x(float(pt["t"])) - x), abs(self._auto_y(i, float(pt["v"])) - y))
            if d < best_d:
                best, best_d = k, d
        return best

    def _auto_press(self, i: int, x: float, y: float) -> None:
        tid = self._lanes[i].track_id
        a = self._auto[tid]
        k = self.auto_point_at(i, x, y)
        if k >= 0:
            pt = a["pts"][k]
            self._drag = {"kind": "auto", "i": i, "k": k, "t0": float(pt["t"]), "t": float(pt["t"]), "v": float(pt["v"]), "curve": pt.get("curve", "linear")}
        else:
            t = round(min(self._length_s, self._x_to_t(x)), 3)
            self.auto_command.emit(f"auto pt {_q(tid)} {a['target']} {t:g} {self._auto_value(i, y):.3g}")

    def _auto_drag_to(self, x: float, y: float) -> None:
        d = self._drag
        d["t"] = round(min(self._length_s, self._x_to_t(x)), 3)
        d["v"] = self._auto_value(d["i"], y)

    def _auto_release(self) -> None:
        d = self._drag
        tid = self._lanes[d["i"]].track_id
        tgt = self._auto[tid]["target"]
        cv = "" if d["curve"] == "linear" else f" {d['curve']}"
        moved_t = abs(d["t"] - d["t0"]) > 1e-3
        old_v = float(self._auto[tid]["pts"][d["k"]]["v"])
        if not moved_t and abs(d["v"] - old_v) < 1e-9:
            return
        pt = f"auto pt {_q(tid)} {tgt} {d['t']:g} {d['v']:.3g}{cv}"
        self.auto_command.emit(f"auto ptdel {_q(tid)} {tgt} {d['t0']:g}\n{pt}" if moved_t else pt)

    def _paint_auto(self, p: QPainter, rect, time_x0: float, vis_t0: float, vis_t1: float) -> None:
        from eunomos.engine.fxchain import lane_values
        import numpy as np

        c_line2, c_acc, c_txt = self._c("line2"), self._c("accent"), self._c("text")
        for i, lane in enumerate(self._lanes):
            a = self._auto.get(lane.track_id)
            if a is None:
                continue
            top = self._auto_top(i)
            if top + self.AUTO_H < rect.top() or top > rect.bottom():
                continue
            p.fillRect(QRectF(time_x0, top, max(0, self.width() - time_x0), self.AUTO_H - 1), self._c("well"))
            p.setPen(QPen(c_line2, 1))
            p.drawLine(int(time_x0), top + self.AUTO_H - 1, self.width(), top + self.AUTO_H - 1)
            pts = [dict(q) for q in a["pts"]]
            d = self._drag
            if d is not None and d["kind"] == "auto" and d["i"] == i:
                pts[d["k"]] = {**pts[d["k"]], "t": d["t"], "v": d["v"]}
                pts.sort(key=lambda q: float(q["t"]))
            if not pts:
                continue
            xs = np.arange(max(time_x0, rect.left()), rect.right() + 3, 2.0)
            ts = np.maximum(0.0, (xs - self.HEADER_W) / self._px_per_sec)
            vs = lane_values(pts, ts)
            p.setPen(QPen(c_acc, 1))
            lo, hi = a["range"]
            yy = [self._auto_y(i, float(v)) for v in vs]
            for j in range(1, len(xs)):
                p.drawLine(int(xs[j - 1]), int(yy[j - 1]), int(xs[j]), int(yy[j]))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c_txt)
            for q in pts:
                px, py = self._time_to_x(float(q["t"])), self._auto_y(i, float(q["v"]))
                p.drawRect(QRectF(px - 3, py - 3, 6, 6))
                if q.get("curve") == "scurve":
                    p.setBrush(c_acc)
                    p.drawRect(QRectF(px - 1, py - 1, 2, 2))
                    p.setBrush(c_txt)

    def set_zoom(self, px_per_sec: float) -> None:
        self._px_per_sec = max(6.0, min(200.0, float(px_per_sec)))
        self._recalc_size()
        self.update()

    def set_playhead_s(self, sec: float) -> None:
        self._playhead_s = max(0.0, float(sec))
        self.update()

    def set_scroll(self, x: int, y: int) -> None:
        self._scroll_x, self._scroll_y = int(x), int(y)
        self.update()

    def _recalc_size(self) -> None:
        w = int(self.HEADER_W + max(640.0, (self._length_s + 2.0) * self._px_per_sec))
        self._rows()
        h = max(self._bottom, self.RULER_H + self.LANE_H)
        self.setMinimumSize(w, h)
        self.resize(max(w, self.width()), max(h, self.height()))

    def _time_to_x(self, t_s: float) -> float:
        return self.HEADER_W + t_s * self._px_per_sec

    def bar_at(self, t_s: float) -> int:
        """秒數 → 1-based 小節號。"""
        i = bisect_right(self._bar_ts, t_s + 1e-6) - 1
        return self._bars[max(0, min(i, len(self._bars) - 1))][0]

    def section_bar_ranges(self) -> list[tuple[str, float, int, int]]:
        """每個段落 (名稱, 起點秒, 起始小節, 結束小節)。"""
        out: list[tuple[str, float, int, int]] = []
        secs = sorted(self._sections, key=lambda s: float(s.get("start_s", 0.0)))
        last_bar = self.bar_at(self._length_s - 1e-3)
        for i, sec in enumerate(secs):
            start_s = float(sec.get("start_s", 0.0))
            a = int(sec["bar_start"]) if "bar_start" in sec else self.bar_at(start_s)
            if "bar_end" in sec:
                b = int(sec["bar_end"])
            elif i + 1 < len(secs):
                nxt = secs[i + 1]
                nb = int(nxt["bar_start"]) if "bar_start" in nxt else self.bar_at(float(nxt.get("start_s", 0.0)))
                b = max(a, nb - 1)
            else:
                b = max(a, last_bar)
            out.append((str(sec.get("name", "")), start_s, a, b))
        return out

    # ── 音訊片段 ──
    def snap(self, t: float) -> float:
        """吸附到最近的拍線（超出已知拍線時依最後一拍的間距延伸）。"""
        g = self._grid
        if len(g) < 2:
            return t
        k = bisect_left(g, t)
        if k >= len(g):
            step = g[-1] - g[-2]
            return g[-1] + round((t - g[-1]) / step) * step
        return min(g[max(0, k - 1) : k + 1], key=lambda v: abs(v - t))

    def _info(self, lane: ArrangementTrackLane, c: dict[str, Any]) -> tuple[int, float]:
        path = str(Path(lane.clip_dir or ".") / c["file"])
        if path not in self._src_info:
            try:
                i = sf.info(path)
                self._src_info[path] = (int(i.samplerate), i.frames / float(i.samplerate))
            except Exception:
                self._src_info[path] = (0, 1e9)
        return self._src_info[path]

    def _clip_rect(self, i: int, c: dict[str, Any]) -> QRectF:
        x0 = self._time_to_x(float(c["start"]))
        x1 = self._time_to_x(float(c["start"]) + float(c["length_s"]))
        return QRectF(x0, self._ys[i] + 7, max(2.0, x1 - x0), self.LANE_H - 14)

    def clip_hit(self, x: float, y: float) -> tuple[int, dict[str, Any], str] | None:
        """(x, y) 落在哪個片段與哪個區域：move／trim_l／trim_r／fade_l／fade_r。"""
        i = self._y_to_lane_idx(y)
        if i < 0 or x < self._scroll_x + self.HEADER_W:
            return None
        for c in reversed(self._lanes[i].clips):
            r = self._clip_rect(i, c)
            if not (r.left() - 1 <= x <= r.right() + 1 and r.top() <= y <= r.bottom()):
                continue
            top = y < r.top() + 9
            if top and abs(x - (r.left() + float(c[FI]) * self._px_per_sec)) <= 5:
                return i, c, "fade_l"
            if top and abs(x - (r.right() - float(c[FO]) * self._px_per_sec)) <= 5:
                return i, c, "fade_r"
            if x - r.left() <= 4:
                return i, c, "trim_l"
            if r.right() - x <= 4:
                return i, c, "trim_r"
            return i, c, "move"
        return None

    def _clip_preview(self, d: dict[str, Any]) -> dict[str, Any]:
        c = dict(d["c"])
        dt, m = d["t"] - d["t0"], d["mode"]
        st = float(c.get("stretch", 1.0))  # src_offset_s／src_len 是原檔秒數，時間軸上要乘倍率
        margin = 0.0 if st == 1.0 else 1e-6  # 指令位置只到 1e-6 秒，避免除以倍率後超出原檔
        sn = (lambda v: v) if d["alt"] else self.snap
        start, end = float(c["start"]), float(c["start"]) + float(c["length_s"])
        if m == "move":
            c["start"] = max(0.0, sn(start + dt))
        elif m == "trim_l":
            ns = min(max(sn(start + dt), start - float(c["src_offset_s"]) * st + margin, 0.0), end - 0.01)
            c["src_offset_s"], c["start"], c["length_s"] = float(c["src_offset_s"]) + (ns - start) / st, ns, end - ns
        elif m == "trim_r":
            ne = max(min(sn(end + dt), start + (d["src_len"] - float(c["src_offset_s"])) * st - margin), start + 0.01)
            c["length_s"] = ne - start
        elif m == "fade_l":
            c[FI] = max(0.0, min(d["t"] - start, float(c["length_s"]) - float(c[FO])))
        elif m == "fade_r":
            c[FO] = max(0.0, min(end - d["t"], float(c["length_s"]) - float(c[FI])))
        return c

    def _drag_lane(self, d: dict[str, Any], y: float) -> None:
        """整段拖曳時，游標停在另一條音訊軌上就以它為目標。"""
        j = self._y_to_lane_idx(y)
        d["ti"] = j if d["mode"] == "move" and j >= 0 and self._lanes[j].kind == "audio" else d["i"]

    def _clip_release(self, d: dict[str, Any]) -> None:
        old, new, m = d["c"], self._clip_preview(d), d["mode"]
        tid, cid = self._lanes[d["i"]].track_id, old["id"]
        end = lambda c: float(c["start"]) + float(c["length_s"])  # noqa: E731
        ti = d.get("ti", d["i"])
        if m == "move" and ti != d["i"]:
            self.edit_command.emit(f"clip move {_q(tid)} {cid} {_pos(new['start'])} to {_q(self._lanes[ti].track_id)}")
        elif m == "move" and abs(new["start"] - old["start"]) > 1e-6:
            self.edit_command.emit(f"clip move {_q(tid)} {cid} {_pos(new['start'])}")
        elif m == "trim_l" and abs(new["start"] - old["start"]) > 1e-6:
            self.edit_command.emit(f"clip trim {_q(tid)} {cid} start {_pos(new['start'])}")
        elif m == "trim_r" and abs(end(new) - end(old)) > 1e-6:
            self.edit_command.emit(f"clip trim {_q(tid)} {cid} end {_pos(end(new))}")
        elif m in ("fade_l", "fade_r"):
            key = FI if m == "fade_l" else FO
            v = int(float(new[key]) * 1000) / 1000.0  # 無條件捨去到毫秒，確保不超過片段長度
            if abs(v - float(old[key])) > 1e-6:
                self.edit_command.emit(f"clip fade {_q(tid)} {cid} {'in' if m == 'fade_l' else 'out'} {v:g}")

    def _paint_clips(self, p: QPainter, rect, i: int, lane: ArrangementTrackLane, col: QColor, vis_t0: float, vis_t1: float) -> None:
        d = self._drag if self._drag is not None and self._drag["kind"] == "clip" else None
        c_txt = self._c("text")
        ti = d.get("ti", d["i"]) if d is not None else -1
        shown = []
        for c0 in lane.clips:
            if d is not None and d["i"] == i and d["c"]["id"] == c0["id"]:
                if ti == i:
                    shown.append(self._clip_preview(d))
            else:
                shown.append(c0)
        if d is not None and ti == i and ti != d["i"]:
            shown.append(self._clip_preview(d))  # 跨軌拖曳中的預覽
        for c in shown:
            r = self._clip_rect(i, c)
            if r.right() < rect.left() or r.left() > rect.right():
                continue
            body = QColor(col)
            body.setAlpha(46)
            p.fillRect(r, body)
            sr, _dur = self._info(lane, c)
            if sr:
                try:
                    pk = waveform_peaks(Path(lane.clip_dir or ".") / c["file"], PEAK_BIN)
                except Exception:
                    pk = None
                if pk is not None and len(pk):
                    ymid, amp = r.center().y(), r.height() / 2 - 3
                    gain = 10.0 ** (float(c["gain_db"]) / 20.0)
                    bins_per_px = sr / PEAK_BIN / self._px_per_sec / float(c.get("stretch", 1.0))
                    b0 = float(c["src_offset_s"]) * sr / PEAK_BIN
                    xa, xb = int(max(r.left(), rect.left() - 1, self._scroll_x + self.HEADER_W)), int(min(r.right(), rect.right() + 1))
                    p.setPen(QPen(col, 1))
                    for x in range(xa, xb):
                        i0 = int(b0 + (x - r.left()) * bins_per_px)
                        if i0 >= len(pk):
                            break
                        seg = pk[max(0, i0) : max(i0 + 1, int(b0 + (x + 1 - r.left()) * bins_per_px))]
                        lo, hi = float(seg[:, 0].min()) * gain, float(seg[:, 1].max()) * gain
                        p.drawLine(x, int(ymid - min(1.0, hi) * amp), x, int(ymid - max(-1.0, lo) * amp) + 1)
            p.setPen(QPen(col, 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r.adjusted(0, 0, -1, -1))
            fi, fo = float(c[FI]) * self._px_per_sec, float(c[FO]) * self._px_per_sec
            p.setPen(QPen(c_txt, 1))
            if fi > 0:
                p.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.left() + fi, r.top()))
            if fo > 0:
                p.drawLine(QPointF(r.right() - fo, r.top()), QPointF(r.right(), r.bottom()))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c_txt)  # 淡入／淡出把手
            p.drawRect(QRectF(r.left() + fi - 2, r.top(), 4, 4))
            p.drawRect(QRectF(r.right() - fo - 2, r.top(), 4, 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            tag = self.clip_tag(c)
            if tag:
                p.setFont(self._font("mono", 11))
                p.setPen(QPen(c_txt, 1))
                p.drawText(r.adjusted(4, 0, -4, -2), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, tag)

    @staticmethod
    def clip_tag(c: dict[str, Any]) -> str:
        """片段角落小字：修音強度、移調半音、伸縮倍率。"""
        parts = []
        if c.get("tune"):
            parts.append(f"修音 {float(c['tune']['strength']):g}")
        if c.get("semitones"):
            parts.append(f"{float(c['semitones']):+g}")
        if c.get("stretch"):
            parts.append(f"×{float(c['stretch']):.3g}")
        return " ".join(parts)

    def _audio_url_at(self, event) -> str | None:
        if not event.mimeData().hasUrls() or self._lanes_audio_at(event.position().y()) is None:
            return None
        return next((u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and u.toLocalFile().lower().endswith(AUDIO_EXTS)), None)

    def _lanes_audio_at(self, y: float) -> int | None:
        i = self._y_to_lane_idx(y)
        return i if i >= 0 and self._lanes[i].kind == "audio" else None

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if self._audio_url_at(event):
            event.acceptProposedAction()
        elif self.window() is not self:
            self.window().dragEnterEvent(event)  # 其他位置沿用主視窗的 .wav 拖放

    def dropEvent(self, event) -> None:  # type: ignore[override]
        path = self._audio_url_at(event)
        if path is None:
            if self.window() is not self:
                self.window().dropEvent(event)
            return
        i = self._lanes_audio_at(event.position().y())
        t = self.snap(self._x_to_t(event.position().x()))
        self.edit_command.emit(f'clip import {self._lanes[i].track_id} "{path}" at {_pos(t)}')
        event.acceptProposedAction()

    # ── 滑鼠 ───────────────────────────────────────────────────────────
    def _y_to_lane_idx(self, y: float) -> int:
        if y < self._scroll_y + self.RULER_H:
            return -1
        idx = bisect_right(self._ys, y) - 1
        if 0 <= idx < len(self._lanes) and y < self._ys[idx] + self.LANE_H:
            return idx
        return -1

    def _in_ruler(self, y: float) -> bool:
        return self._scroll_y <= y < self._scroll_y + self.RULER_H

    def _x_to_t(self, x: float) -> float:
        return max(0.0, (x - self.HEADER_W) / self._px_per_sec)

    def _section_index(self, bar: int) -> int:
        """這一小節在第幾段（0 起算）；不在任何一段是 -1。"""
        return next((i for i, (_, _, a, b) in enumerate(self.section_bar_ranges()) if a <= bar <= b), -1)

    def _section_at_bar(self, bar: int) -> tuple[str, int, int] | None:
        for name, _s, a, b in self.section_bar_ranges():
            if a <= bar <= b:
                return name, a, b
        return None

    def bar_start_s(self, bar: int) -> float:
        i = max(0, min(bar - 1, len(self._bar_ts) - 1))
        return self._bar_ts[i]

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            x = event.position().x()
            y = event.position().y()
            ai = self.auto_hit(y) if x >= self._scroll_x + self.HEADER_W else -1
            if ai >= 0:
                self._auto_press(ai, x, y)
                self.update()
                return
            hit_btn = self._mix_button_at(x, y)
            if hit_btn is not None:
                self._toggle_mix(*hit_btn)
                return
            for i, lane in enumerate(self._lanes):
                if lane.takes and self.take_toggle_rect(i).contains(x, y) and y >= self._scroll_y + self.RULER_H:
                    self.toggle_takes(lane.track_id)
                    return
            row = self.take_at(y)
            if row is not None and x >= self._scroll_x + self.HEADER_W:
                t = self._x_to_t(x)
                alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                self._drag = {"kind": "take", "i": row[0], "k": row[1], "t0": t, "t": t, "x0": x, "alt": alt}
                self.update()
                return
            hit = self.clip_hit(x, y)
            if hit is not None:
                i, c, mode = hit
                t = self._x_to_t(x)
                alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                self._drag = {"kind": "clip", "mode": mode, "i": i, "c": dict(c), "t0": t, "t": t, "alt": alt, "src_len": self._info(self._lanes[i], c)[1]}
                self._selected_lane_idx = i
                self.update()
                return
            lane_idx = self._y_to_lane_idx(y)
            if lane_idx >= 0:
                self._selected_lane_idx = lane_idx
            if x >= self._scroll_x + self.HEADER_W:
                t_s = max(0.0, min(self._length_s, (x - self.HEADER_W) / self._px_per_sec))
                self._playhead_s = t_s
                self.seek_requested.emit(t_s)
                if self._in_ruler(y):
                    bar = self.bar_at(self._x_to_t(x))
                    upper = y < self._scroll_y + self.RULER_H // 2
                    shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    sec = self._section_at_bar(bar)
                    if upper and not shift and sec is not None:
                        self._drag = {"kind": "section", "name": sec[0], "a": sec[1], "bar0": bar, "bar": bar}
                    else:  # 下排（小節號列）或 Shift：拉循環區段
                        self._drag = {"kind": "loop", "bar0": bar, "bar": bar}
            self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        d = self._drag
        if d is not None and d["kind"] == "auto":
            self._auto_drag_to(event.position().x(), event.position().y())
            self.update()
            return
        if d is not None and d["kind"] == "clip":
            d["t"] = self._x_to_t(event.position().x())
            d["alt"] = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._drag_lane(d, event.position().y())
            self.update()
            return
        if d is not None and d["kind"] == "take":
            d["t"] = self._x_to_t(event.position().x())
            self.update()
            return
        if d is not None:
            d["bar"] = self.bar_at(self._x_to_t(event.position().x()))
            self.update()
        elif any(ln.clips for ln in self._lanes):
            hit = self.clip_hit(event.position().x(), event.position().y())
            self.setCursor({"trim_l": Qt.CursorShape.SizeHorCursor, "trim_r": Qt.CursorShape.SizeHorCursor, "fade_l": Qt.CursorShape.PointingHandCursor,
                            "fade_r": Qt.CursorShape.PointingHandCursor, "move": Qt.CursorShape.OpenHandCursor}.get(hit[2] if hit else "", Qt.CursorShape.ArrowCursor))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        d, self._drag = self._drag, None
        if d is not None and d["kind"] == "auto":
            self._drag = d
            self._auto_drag_to(event.position().x(), event.position().y())
            try:
                self._auto_release()
            finally:
                self._drag = None
            self.update()
            return
        if d is not None and d["kind"] == "take":
            d["t"] = self._x_to_t(event.position().x())
            a, b = self._take_span(d)
            if abs(event.position().x() - d["x0"]) >= 4 and b - a > 0.01:  # 只點一下不算選取
                lane = self._lanes[d["i"]]
                self.edit_command.emit(f"take use {_q(lane.track_id)} {_take_no(lane.takes[d['k']])} {_pos(a)} {_pos(b)}")
            self.update()
            return
        if d is not None and d["kind"] == "clip":
            d["t"] = self._x_to_t(event.position().x())
            d["alt"] = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._drag_lane(d, event.position().y())
            self._clip_release(d)
            self.update()
            return
        if d is not None and event.button() == Qt.MouseButton.LeftButton:
            d["bar"] = self.bar_at(self._x_to_t(event.position().x()))
            if d["kind"] == "section":
                new_a = max(1, d["a"] + d["bar"] - d["bar0"])
                if new_a != d["a"]:
                    self.edit_command.emit(f"section move {_q(d['name'])} {new_a}")
            elif d["bar"] != d["bar0"]:
                lo, hi = sorted((d["bar0"], d["bar"]))
                self.edit_command.emit(f"loop {lo}-{hi}")
            self.update()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            x, y = event.position().x(), event.position().y()
            hit_btn = self._mix_button_at(x, y)
            if hit_btn is not None:  # 連按兩下＝切換兩次
                self._toggle_mix(*hit_btn)
                return
            if self._in_ruler(y) and x >= self._scroll_x + self.HEADER_W:
                self.ruler_double_clicked.emit(self.bar_at(self._x_to_t(x)))
                return
            row = self.take_at(y)
            if row is not None and x >= self._scroll_x + self.HEADER_W:
                self._drag = None
                lane = self._lanes[row[0]]
                self.edit_command.emit(f"take use {_q(lane.track_id)} {_take_no(lane.takes[row[1]])}")
                return
            lane_idx = self._y_to_lane_idx(y)
            if 0 <= lane_idx < len(self._lanes):
                self._selected_lane_idx = lane_idx
                part = self._section_index(self.bar_at(self._x_to_t(x))) if x >= self._scroll_x + self.HEADER_W else -1
                if part >= 0:  # 點在哪一段，就單獨打開那一段
                    self.part_double_clicked.emit(self._lanes[lane_idx].track_id, part)
                else:
                    self.track_double_clicked.emit(self._lanes[lane_idx].track_id)
                self.update()
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:  # type: ignore[override]
        self.context_requested.emit(QPointF(event.pos()), event.globalPos())
        event.accept()

    # ── 繪製 ───────────────────────────────────────────────────────────
    def _c(self, key: str, fallback: str = "#888888") -> QColor:
        return self._theme.color(key, fallback) if self._theme else QColor(fallback)

    def _font(self, key: str, px: int, weight: int = 400) -> QFont:
        if self._theme is not None:
            return self._theme.font(key, px, weight)
        f = QFont()
        f.setPixelSize(px)
        return f

    def _paper(self, p: QPainter, r: QRectF, name: str, fallback: str) -> None:
        """鋪紙。紙紋的位置跟著視窗，捲動時不會跟著跑。"""
        pm = self._theme.skin(name) if self._theme is not None else None
        if pm is None or pm.isNull():
            p.fillRect(r, self._c(fallback))
        else:
            p.drawTiledPixmap(r, pm, QPointF(r.x() - self._scroll_x, r.y() - self._scroll_y))

    def _blocks(self, lane: ArrangementTrackLane) -> list[tuple[float, float, str]]:
        """這一軌有音符的段落：（起秒, 迄秒, 名稱）。沒有段落的專案整條算一塊。"""
        if not lane.notes:
            return []
        ranges = self.section_bar_ranges()
        if not ranges:
            first, last = lane.notes[0][0], max(n[1] for n in lane.notes)
            return [(self.bar_start_s(self.bar_at(first)), last, "")]
        out = []
        for k, (name, a, _b0, _b1) in enumerate(ranges):
            b = ranges[k + 1][1] if k + 1 < len(ranges) else self._length_s
            i = bisect_left(lane.note_t0s, a - 1e-3)
            if i < len(lane.notes) and lane.note_t0s[i] < b - 1e-3:
                out.append((a, b, name))
        first = ranges[0][1]
        if lane.note_t0s[0] < first - 1e-3:
            out.insert(0, (0.0, first, ""))
        return out

    def _paint_blocks(self, p: QPainter, i: int, lane: ArrangementTrackLane, col: QColor, vis_t0: float, vis_t1: float) -> None:
        body, edge, ink = QColor(col), QColor(col), self._c("text2")
        body.setAlphaF(0.15)
        edge.setAlphaF(0.42)
        font = self._font("ui", 11)
        p.setFont(font)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for a, b, name in self._blocks(lane):
            if b < vis_t0 or a > vis_t1:
                continue
            r = QRectF(self._time_to_x(a) + 0.5, self._ys[i] + 7.5, max(3.0, (b - a) * self._px_per_sec - 3), self.LANE_H - 16)
            p.setPen(QPen(edge, 1))
            p.setBrush(body)
            p.drawRoundedRect(r, 6, 6)
            x = max(r.left(), self._scroll_x + self.HEADER_W) + 8
            room = r.right() - x - 4
            if name and room > 24:
                p.setPen(ink)
                p.drawText(QRectF(x, r.top() + 3, room, 16), Qt.AlignmentFlag.AlignVCenter,
                           QFontMetrics(font).elidedText(name, Qt.TextElideMode.ElideRight, int(room)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def _paint_mix_button(self, p: QPainter, i: int, which: str, on: bool) -> None:
        r = self.mix_button_rect(i, which)
        pm = self._theme.skin("down" if on else "up") if self._theme is not None else None
        if pm is not None and not pm.isNull():
            draw_nine(p, pm, r.adjusted(-6, -6, 6, 6))
        p.setFont(self._font("mono", 11))
        p.setPen(self._c("accent" if on else "muted"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, "靜" if which == "mute" else "獨")

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = event.rect()
        sx, sy = self._scroll_x, self._scroll_y
        time_x0 = sx + self.HEADER_W  # 時間區左緣（其左為固定軌頭）
        vis_x0 = max(time_x0, rect.left())
        vis_x1 = rect.right()
        vis_t0 = max(0.0, (vis_x0 - self.HEADER_W) / self._px_per_sec)
        vis_t1 = max(vis_t0, (vis_x1 - self.HEADER_W) / self._px_per_sec)

        c_line = self._c("line")
        c_line2 = self._c("rule2")
        c_sel = self._c("sel")
        c_txt = self._c("text")
        c_muted = self._c("muted")
        c_accent = self._c("key")
        c_ink = self._c("accent")  # 玫瑰色的字要深一點才看得清楚
        n_lanes = len(self._lanes)
        content_bottom = self._bottom

        self._paper(p, QRectF(rect), "paper_desk", "desk")

        # 1. 軌道底色（選取列）與分隔線
        for i in range(n_lanes):
            y = self._ys[i]
            if y + self._row_h(i) < rect.top() or y > rect.bottom():
                continue
            if i == self._selected_lane_idx:
                c_row = QColor(c_sel)
                c_row.setAlpha(110)
                p.fillRect(rect.left(), y, rect.width(), self.LANE_H, c_row)
            p.setPen(QPen(c_line, 1))
            p.drawLine(rect.left(), y + self.LANE_H - 1, rect.right(), y + self.LANE_H - 1)

        # 1b. 循環區段（淡色底，含拖曳預覽）
        loop = self._loop
        d = self._drag
        if d is not None and d["kind"] == "loop":
            loop = tuple(sorted((d["bar0"], d["bar"])))
        if loop is not None and self._bars:
            lx0 = int(self._time_to_x(self.bar_start_s(loop[0])))
            lx1 = int(self._time_to_x(self.bar_start_s(loop[1] + 1) if loop[1] < len(self._bar_ts) else self._length_s))
            c_loop = QColor(c_accent)
            c_loop.setAlpha(34)
            p.fillRect(max(lx0, int(time_x0)), self.RULER_H, max(0, lx1 - max(lx0, int(time_x0))),
                       max(content_bottom, self.height()) - self.RULER_H, c_loop)

        # 2. 拍線與小節線
        p.setClipRect(QRectF(time_x0, 0, max(0, self.width() - time_x0), self.height()))
        if self._px_per_sec >= 24.0:
            p.setPen(QPen(c_line, 1))
            for bt in self._beats:
                if bt < vis_t0:
                    continue
                if bt > vis_t1:
                    break
                x = int(self._time_to_x(bt))
                p.drawLine(x, self.RULER_H, x, content_bottom)
        bar_px = (self._bar_ts[1] - self._bar_ts[0]) * self._px_per_sec if len(self._bar_ts) > 1 else 99.0
        every = next((k for k in (1, 2, 4, 8, 16) if bar_px * k >= 48), 32)  # 太擠就隔幾小節畫一條
        p.setPen(QPen(c_line2 if self._px_per_sec >= 24.0 else c_line, 1))
        for bar_no, bt in self._bars:
            if bt < vis_t0 - 1.0 or (bar_no - 1) % every:
                continue
            if bt > vis_t1 + 1.0:
                break
            x = int(self._time_to_x(bt))
            p.drawLine(x, self.RULER_H, x, content_bottom)

        # 3. 音符（群組色）
        font_sm = self._font("ui", 11)
        for i, lane in enumerate(self._lanes):
            y = self._ys[i]
            if y + self._row_h(i) < rect.top() or y > rect.bottom():
                continue
            note_col = track_color(self._theme, f"{lane.group_name}/{lane.track_id}", lane.color) if self._theme else c_txt
            if self._takes_h(i):
                self._paint_takes(p, rect, i, lane, QColor(note_col))
            if lane.clips or (self._drag is not None and self._drag.get("ti") == i):
                self._paint_clips(p, rect, i, lane, QColor(note_col), vis_t0, vis_t1)
            if lane.notes:
                self._paint_blocks(p, i, lane, QColor(note_col), vis_t0, vis_t1)
                pitch_span = max(1, lane.max_pitch - lane.min_pitch)
                lo_idx = bisect_left(lane.note_t0s, max(0.0, vis_t0 - lane.max_note_dur))
                hi_idx = bisect_right(lane.note_t0s, vis_t1)
                inner_h = self.LANE_H - 41
                for idx in range(lo_idx, hi_idx):
                    t0, t1, pitch, vel = lane.notes[idx]
                    if t1 < vis_t0 or t0 > vis_t1:
                        continue
                    x0 = self._time_to_x(t0)
                    x1 = max(x0 + 2.0, self._time_to_x(t1))
                    py_norm = (lane.max_pitch - pitch) / pitch_span
                    ny = y + 27 + py_norm * inner_h
                    col = QColor(note_col)
                    col.setAlpha(int(150 + 105 * (vel / 127.0)))
                    p.fillRect(QRectF(x0, ny, max(2.0, x1 - x0 - 1), 2.6), col)
            elif not lane.clips:
                p.setPen(c_muted)
                p.setFont(font_sm)
                lbl = "音訊軌（右鍵 › 匯入音訊…）" if lane.kind == "audio" else "WAV 實錄音軌（無 MIDI 音符）" if lane.instrument_type == "audio_wav" else "（無音符）"
                p.drawText(QRectF(time_x0 + 10, y, 240, self.LANE_H), Qt.AlignmentFlag.AlignVCenter, lbl)
        self._paint_auto(p, rect, time_x0, vis_t0, vis_t1)
        p.setClipping(False)

        # 4. 左側軌道標頭（黏在視窗左緣）
        if rect.left() < time_x0 and sx <= rect.right():
            font_name, font_tag = self._font("ui", 13, 500), self._font("ui", 11)
            self._paper(p, QRectF(sx, self.RULER_H, self.HEADER_W - 1, self.height() - self.RULER_H), "paper_desk", "desk")
            for i, lane in enumerate(self._lanes):
                y = self._ys[i]
                if y + self._row_h(i) < rect.top() or y > rect.bottom():
                    continue
                if i == self._selected_lane_idx:
                    p.fillRect(sx, y, self.HEADER_W - 1, self.LANE_H - 1, c_row)
                stripe = track_color(self._theme, f"{lane.group_name}/{lane.track_id}", lane.color) if self._theme else c_txt
                p.fillRect(sx, y + 14, 3, self.LANE_H - 28, stripe)
                p.setPen(QPen(c_line, 1))
                p.drawLine(sx, y + self.LANE_H - 1, sx + self.HEADER_W - 1, y + self.LANE_H - 1)
                name_w = self.HEADER_W - 14 - 72
                p.setFont(font_name)
                p.setPen(c_txt)
                p.drawText(QRectF(sx + 14, y + 14, name_w, 20), Qt.AlignmentFlag.AlignVCenter,
                           QFontMetrics(font_name).elidedText(lane.title or lane.track_id, Qt.TextElideMode.ElideRight, name_w))
                sub = lane.track_id if lane.title not in ("", lane.track_id) else lane.source
                sub_w = self.HEADER_W - 24 - (72 if lane.takes else 0)
                p.setFont(font_tag)
                p.setPen(c_muted)
                p.drawText(QRectF(sx + 14, y + 37, sub_w, 18), Qt.AlignmentFlag.AlignVCenter,
                           QFontMetrics(font_tag).elidedText(sub, Qt.TextElideMode.ElideRight, sub_w))
                self._paint_mix_button(p, i, "mute", lane.mute)
                self._paint_mix_button(p, i, "solo", lane.solo)
                if lane.takes:
                    opened = lane.track_id in self._open_takes
                    btn = self.take_toggle_rect(i)
                    p.setPen(QPen(c_accent if opened else c_line2, 1))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRoundedRect(btn, 5, 5)
                    p.setFont(font_sm)
                    p.setPen(c_ink if opened else c_txt)
                    p.drawText(btn, Qt.AlignmentFlag.AlignCenter, f"錄音 {len(lane.takes)} {'▾' if opened else '▸'}")
                    if opened:
                        for k, t in enumerate(lane.takes):
                            ty = y + self.LANE_H + k * self.TAKE_H
                            p.fillRect(sx, ty, 3, self.TAKE_H, stripe)
                            p.setPen(c_muted)
                            p.drawText(QRectF(sx + 26, ty, self.HEADER_W - 32, self.TAKE_H - 1), Qt.AlignmentFlag.AlignVCenter, f"第 {_take_no(t)} 次錄音")
            for i, lane in enumerate(self._lanes):  # 自動化車道的左側標籤
                a = self._auto.get(lane.track_id)
                if a is None:
                    continue
                y = self._auto_top(i)
                p.setFont(font_tag)
                p.setPen(c_ink)
                p.drawText(
                    QRectF(sx + 14, y, self.HEADER_W - 20, self.AUTO_H - 1),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    QFontMetrics(font_tag).elidedText(f"自動化 {a['target']}", Qt.TextElideMode.ElideRight, self.HEADER_W - 24),
                )
            p.setPen(QPen(c_line, 1))
            p.drawLine(sx + self.HEADER_W - 1, sy, sx + self.HEADER_W - 1, self.height())

        # 5. 尺標（黏在視窗上緣）：段落帶＋小節刻度
        ruler_y = sy
        self._paper(p, QRectF(rect.left(), ruler_y, rect.width(), self.RULER_H), "paper_desk", "desk")
        p.setPen(QPen(c_line, 1))
        p.drawLine(rect.left(), ruler_y + self.RULER_H - 1, rect.right(), ruler_y + self.RULER_H - 1)
        p.setClipRect(QRectF(time_x0, ruler_y, max(0, self.width() - time_x0), self.RULER_H))
        ranges = self.section_bar_ranges()
        font_sec, font_bar = self._font("ui", 12, 500), self._font("ui", 11)
        if ranges:
            for k, (name, start_s, a, b) in enumerate(ranges):
                x = int(self._time_to_x(start_s))
                end_s = ranges[k + 1][1] if k + 1 < len(ranges) else self._length_s
                x_end = int(self._time_to_x(end_s))
                if x_end < vis_x0 or x > vis_x1:
                    continue
                p.setPen(QPen(c_line, 1))
                p.drawLine(x, ruler_y, x, ruler_y + self.RULER_H - 1)
                tx = max(x, time_x0) + 8
                avail = max(0, x_end - tx - 4)
                if avail < 12:
                    continue
                p.setFont(font_sec)
                p.setPen(c_txt)
                fm = QFontMetrics(font_sec)
                name = fm.elidedText(name, Qt.TextElideMode.ElideRight, avail)
                p.drawText(QRectF(tx, ruler_y + 1, avail, 18), Qt.AlignmentFlag.AlignVCenter, name)
                p.setFont(font_bar)
                p.setPen(c_muted)
                p.drawText(QRectF(tx, ruler_y + 17, avail, 14), Qt.AlignmentFlag.AlignVCenter,
                           QFontMetrics(font_bar).elidedText(f"{a} 到 {b} 小節" if b > a else f"第 {a} 小節", Qt.TextElideMode.ElideRight, avail))
        else:
            last_label_x = -999
            p.setFont(font_bar)
            for bar_no, bt in self._bars:
                if bt < vis_t0 - 1.0:
                    continue
                if bt > vis_t1 + 1.0:
                    break
                x = int(self._time_to_x(bt))
                p.setPen(QPen(c_line, 1))
                p.drawLine(x, ruler_y + self.RULER_H // 2, x, ruler_y + self.RULER_H - 1)
                if x - last_label_x >= 34:
                    p.setPen(c_muted)
                    p.drawText(QRectF(x + 3, ruler_y + 16, 36, 14), Qt.AlignmentFlag.AlignVCenter, f"{bar_no}")
                    last_label_x = x

        if loop is not None and self._bars:
            c_loop = QColor(c_accent)
            c_loop.setAlpha(110)
            p.fillRect(max(lx0, int(time_x0)), ruler_y + self.RULER_H - 5, max(0, lx1 - max(lx0, int(time_x0))), 4, c_loop)
        if d is not None and d["kind"] == "section" and d["bar"] != d["bar0"]:
            new_a = max(1, d["a"] + d["bar"] - d["bar0"])
            cur = next((r for r in ranges if r[0] == d["name"]), None)
            if cur is not None:
                n_bars = cur[3] - cur[2] + 1
                px0 = int(self._time_to_x(self.bar_start_s(new_a)))
                px1 = int(self._time_to_x(self.bar_start_s(new_a + n_bars)))
                p.setPen(QPen(c_accent, 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(px0, ruler_y + 1, max(2, px1 - px0), self.RULER_H - 3)

        # 6. 播放頭
        px = int(self._time_to_x(self._playhead_s))
        if vis_x0 - 2 <= px <= vis_x1 + 2:
            p.setClipRect(QRectF(time_x0, 0, max(0, self.width() - time_x0), self.height()))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c_accent)
            p.drawRoundedRect(QRectF(px - 1.75, sy + self.RULER_H - 6, 3.5, max(content_bottom, self.height()) - sy), 1.75, 1.75)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setClipping(False)

        # 7. 左上角：軌數
        if rect.left() < time_x0:
            self._paper(p, QRectF(sx, ruler_y, self.HEADER_W - 1, self.RULER_H - 1), "paper_desk", "desk")
            p.setFont(self._font("ui", 11))
            p.setPen(c_muted)
            p.drawText(QRectF(sx + 14, ruler_y, 60, self.RULER_H - 1), Qt.AlignmentFlag.AlignVCenter, f"{n_lanes} 軌")
            p.setPen(QPen(c_line, 1))
            p.drawLine(sx, ruler_y + self.RULER_H - 1, sx + self.HEADER_W - 1, ruler_y + self.RULER_H - 1)
            p.drawLine(sx + self.HEADER_W - 1, ruler_y, sx + self.HEADER_W - 1, ruler_y + self.RULER_H - 1)
        p.end()


class ArrangementViewWidget(QFrame):
    """編曲軌道視圖獨立面板（縮放、捲動、點擊定位、雙擊開鋼琴捲簾；綁定 session 後可編輯）。

    編輯（皆經 `executor`，source="mouse"，放開滑鼠才送出一條指令）：
    尺標上排拖曳＝移動段落（`section move`）；尺標下排或 Shift＋拖曳＝循環區段（`loop a-b`）；
    尺標雙擊＝速度／拍號（`tempo set`／`timesig set`）；右鍵選單＝段落、軌道的新增／刪除／改名／群組。
    """

    seek_requested = Signal(float)
    track_double_clicked = Signal(str)
    part_double_clicked = Signal(str, int)  # 軌道、第幾段（0 起算）
    notice = Signal(str)  # 要讓使用者看到的一句話

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ArrangementView")
        self._theme = theme_manager
        self._lanes_by_id: dict[str, ArrangementTrackLane] = {}
        self._tempo_map: TempoMap | None = None
        self._length_s: float = 10.0
        self._beats_per_bar: int = 4
        self._time_signature: str = "4/4"
        self._auto_fit = True
        self._session: Any = None
        self._executor: Callable[[str], Any] | None = None
        self._cb: Callable[[str, str], None] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.hint_label = QLabel("點擊時間軸定位播放頭；雙擊任一軌道打開鋼琴捲簾")
        self.hint_label.setObjectName("SectionHint")
        self.hint_label.setVisible(False)

        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("ArrangementScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.canvas = _ArrangementCanvas(theme_manager=self._theme)
        self.canvas.seek_requested.connect(self.seek_requested.emit)
        self.canvas.track_double_clicked.connect(self.track_double_clicked.emit)
        self.canvas.part_double_clicked.connect(self.part_double_clicked.emit)
        self.canvas.edit_command.connect(self._exec)
        self.canvas.auto_command.connect(self._exec)
        self._auto_targets: dict[str, str] = {}  # 每軌一條可見車道（純檢視狀態，不進專案）
        self.canvas.ruler_double_clicked.connect(self._on_ruler_double_clicked)
        self.canvas.context_requested.connect(self._on_context_requested)
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.horizontalScrollBar().valueChanged.connect(self._on_scroll)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._on_scroll)
        lay.addWidget(self.scroll_area, 1)

        # 縮放控制：浮在左上角軌頭欄的空位（軌數旁），不佔額外一列高度
        self.zoom_bar = QWidget(self)
        self.zoom_bar.setObjectName("ArrZoomBar")
        zl = QHBoxLayout(self.zoom_bar)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.setSpacing(2)

        self.zoom_out_btn = QPushButton("－")
        self.zoom_out_btn.setObjectName("ArrZoomOutBtn")
        self.zoom_out_btn.setProperty("role", "compact")
        self.zoom_out_btn.setFixedSize(20, 20)
        self.zoom_out_btn.clicked.connect(lambda: self._user_zoom(max(6, self.zoom_slider.value() - 10)))

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.zoom_slider.setObjectName("ArrZoomSlider")
        self.zoom_slider.setRange(6, 200)
        self.zoom_slider.setValue(28)
        self.zoom_slider.setFixedWidth(120)
        self.zoom_slider.valueChanged.connect(lambda v: self.canvas.set_zoom(float(v)))
        self.zoom_slider.setVisible(False)  # 以 －／＋／全曲 與 Ctrl+滾輪操作；保留控制元件供程式與測試使用

        self.zoom_in_btn = QPushButton("＋")
        self.zoom_in_btn.setObjectName("ArrZoomInBtn")
        self.zoom_in_btn.setProperty("role", "compact")
        self.zoom_in_btn.setFixedSize(20, 20)
        self.zoom_in_btn.clicked.connect(lambda: self._user_zoom(min(200, self.zoom_slider.value() + 10)))

        self.fit_btn = QPushButton("全曲")
        self.fit_btn.setObjectName("ArrFitBtn")
        self.fit_btn.setProperty("role", "compact")
        fit = max(38, self.fit_btn.fontMetrics().horizontalAdvance(self.fit_btn.text()) + 8) if english() else 38
        self.fit_btn.setFixedSize(fit, 20)
        self.fit_btn.clicked.connect(self._on_fit_clicked)

        zl.addWidget(self.zoom_out_btn)
        zl.addWidget(self.zoom_in_btn)
        zl.addWidget(self.fit_btn)
        self.zoom_bar.setFixedSize(20 + 20 + fit + 4, 20)
        self.zoom_bar.raise_()
        self._place_zoom_bar()

    # ── session 綁定與編輯 ──
    def sync_mix(self, tracks: list[dict[str, Any]]) -> None:
        """靜音與獨奏的狀態（混音指令不會重新讀取編曲）。"""
        for t in tracks:
            lane = self._lanes_by_id.get(str(t["id"]))
            if lane is not None:
                mx = t.get("mix") or {}
                lane.mute, lane.solo = bool(mx.get("mute")), bool(mx.get("solo"))
        self.canvas.update()

    def bind_session(self, session: Any, executor: Callable[[str], Any] | None = None) -> None:
        """綁定 session：之後由 `session.on_edit_changed` 刷新（含 undo）；`executor(text)` 以滑鼠來源執行指令。"""
        self._session = session
        self._executor = executor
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
                w.refresh()
            except RuntimeError:  # 視窗已被 Qt 回收
                try:
                    session.on_edit_changed.remove(cb)
                except ValueError:
                    pass

        self._cb = cb
        session.on_edit_changed.append(cb)

    def refresh(self) -> None:
        s = self._session
        if s is not None and s.recipe is not None:
            fit, zoom = self._auto_fit, self.zoom_slider.value()
            self.load_project(s.recipe, s.midi_path)
            if not fit:  # 保留使用者的縮放
                self._auto_fit = False
                self.zoom_slider.setValue(zoom)

    def _exec(self, text: str) -> list[Any]:
        try:
            if self._executor is not None:
                return self._executor(text) or []
            if self._session is not None:
                return self._session.execute_script(text)
        except Exception as exc:  # 指令錯誤不應讓介面當掉
            self.hint_label.setText(str(exc))
        return []

    def _on_ruler_double_clicked(self, bar: int) -> None:
        if self._session is None:
            return
        txt = _ask_text(self, "速度／拍號", f"第 {bar} 小節起：輸入 BPM（例 96）或拍號（例 3/4）")
        if not txt:
            return
        if "/" in txt:
            self._exec(f"timesig set {bar} {txt.replace(' ', '')}")
        else:
            self._exec(f"tempo set {bar}.1 {txt}")

    def _on_context_requested(self, pos: Any, global_pos: Any) -> None:
        menu = self.build_context_menu(pos)
        if menu is not None:
            menu.exec(global_pos)

    def build_context_menu(self, pos: Any) -> QMenu | None:
        """依點擊位置組右鍵選單（測試可直接取得後 trigger 動作）。"""
        if self._session is None or self._session.recipe is None:
            return None
        c = self.canvas
        menu = QMenu(self)
        x, y = pos.x(), pos.y()
        if c._in_ruler(y):
            bar = c.bar_at(c._x_to_t(x))
            sec = c._section_at_bar(bar)
            menu.addAction(f"新增段落於第 {bar} 小節…", lambda: self._ask_exec("新增段落", "段落名稱", "", lambda n: f"section add {_q(n)} {bar}"))
            if sec is not None:
                name = sec[0]
                menu.addAction(f"重新命名段落「{name}」…", lambda: self._ask_exec("重新命名段落", "新名稱", name, lambda n: f"section rename {_q(name)} {_q(n)}"))
                menu.addAction(f"刪除段落「{name}」", lambda: self._exec(f"section del {_q(name)}"))
            menu.addSeparator()
            loop = self._session.loop_range
            a, b = loop if loop is not None and loop[0] <= bar <= loop[1] else (bar, bar)  # 點在循環範圍裡就整段一起處理
            what = f"第 {a} 小節" if a == b else f"第 {a}～{b} 小節"
            sub = menu.addMenu(f"整段處理（{what}）")
            sub.addAction("在前面插入空白小節…", lambda: self._ask_exec("插入空白小節", "幾小節", "", lambda n: f"bars insert {a} {n}"))
            sub.addAction("往後重複一次", lambda: self._exec(f"bars repeat {a}-{b}"))
            sub.addAction("複製到…", lambda: self._ask_exec("複製小節", "插入到第幾小節前面", "", lambda n: f"bars copy {a}-{b} to {n}"))
            sub.addAction("拿掉，後面往前補上", lambda: self._exec(f"bars del {a}-{b}"))
            menu.addAction("從這裡改速度或拍號…", lambda: self._on_ruler_double_clicked(bar))
            menu.addAction("漸快或漸慢…", lambda: self._ask_tempo_ramp(a, b + 1 if b > a else a + 4))
            menu.addSeparator()
            if self._session.loop_range is not None:
                menu.addAction("清除循環區段", lambda: self._exec("loop off"))
            return menu
        row = c.take_at(y)
        if row is not None:
            lane = c._lanes[row[0]]
            tid, n = _q(lane.track_id), _take_no(lane.takes[row[1]])
            menu.addAction(f"整段改用第 {n} 次錄音", lambda: self._exec(f"take use {_q(tid)} {n}"))
            menu.addAction(f"刪除第 {n} 次錄音", lambda: self._exec(f"take del {_q(tid)} {n}"))
            return menu
        idx = c._y_to_lane_idx(y)
        ai = c.auto_hit(y)
        if ai >= 0:
            tid = c._lanes[ai].track_id
            tgt = c._auto[tid]["target"]
            k = c.auto_point_at(ai, x, y)
            if k >= 0:
                pt = c._auto[tid]["pts"][k]
                t = float(pt["t"])
                menu.addAction("刪除此點", lambda: self._exec(f"auto ptdel {_q(tid)} {tgt} {t:g}"))
                other = "linear" if pt.get("curve") == "scurve" else "scurve"
                menu.addAction("改為線性" if other == "linear" else "改為 S 曲線", lambda: self._exec(f"auto pt {_q(tid)} {tgt} {t:g} {float(pt['v']):.6g} {other}"))
                menu.addSeparator()
            menu.addAction("清除此車道的點", lambda: self._exec(f"auto lane {_q(tid)} {tgt} clear"))
            menu.addAction("隱藏自動化車道", lambda: self.hide_auto(tid))
            return menu
        if idx >= 0:
            lane = c._lanes[idx]
            tid = lane.track_id
            if lane.kind != "audio":
                part = c._section_index(c.bar_at(c._x_to_t(x))) if x >= c._scroll_x + c.HEADER_W else -1
                if part >= 0:
                    name = c.section_bar_ranges()[part][0]
                    menu.addAction(f"單獨編輯「{name}」", lambda: self.part_double_clicked.emit(tid, part))
                menu.addAction("編輯整軌", lambda: self.track_double_clicked.emit(tid))
                menu.addSeparator()
            sub = menu.addMenu("自動化…")
            for tgt in self._auto_targets_for(tid):
                sub.addAction(tgt, lambda t=tgt, i=tid: self.show_auto(i, t))
            if tid in self._auto_targets:
                menu.addAction("隱藏自動化車道", lambda: self.hide_auto(tid))
            if lane.kind == "audio":
                t = c.snap(c._x_to_t(x))
                hit = c.clip_hit(x, y)
                if hit is not None:
                    cid, cur = hit[1]["id"], float(hit[1]["gain_db"])
                    menu.addAction(f"在此切割片段 {cid}", lambda: self._exec(f"clip split {_q(tid)} {cid} {_pos(t)}"))
                    menu.addAction(f"片段 {cid} 增益…", lambda: self._ask_gain(tid, cid, cur))
                    more = menu.addMenu(f"片段 {cid} 處理")
                    more.addAction("複製一份接在後面", lambda: self._exec(f"clip dup {_q(tid)} {cid}"))
                    more.addAction("重複…", lambda: self._ask_exec("重複片段", "再播幾次", "", lambda n: f"clip loop {_q(tid)} {cid} {n}"))
                    more.addAction("倒著播", lambda: self._exec(f"clip reverse {_q(tid)} {cid}"))
                    more.addAction("音量拉到最滿", lambda: self._exec(f"clip normalize {_q(tid)} {cid}"))
                    more.addAction("和下一個片段交叉淡化", lambda: self._exec(f"clip xfade {_q(tid)} {cid}"))
                    self._add_tune_actions(menu, tid, dict(hit[1]))
                    menu.addAction(f"刪除片段 {cid}", lambda: self._exec(f"clip del {_q(tid)} {cid}"))
                menu.addAction("匯入音訊…", lambda: self._import_audio(tid, t))
                loop = self._session.loop_range
                label = f"設定插入錄音範圍（第 {loop[0]}–{loop[1]} 小節）" if loop else "設定插入錄音範圍…"
                menu.addAction(label, self._set_punch)
                menu.addAction("清除插入錄音範圍", lambda: self._exec("rec punch off")).setEnabled(bool(self._session.rec_state["punch"]))
                menu.addSeparator()
            else:
                if lane.instrument_type == "synth":
                    menu.addAction("調整合成器…", lambda: self.open_synth(tid))
                else:
                    tone = menu.addMenu("改用合成器")
                    for key, name in PRESET_NAMES.items():
                        tone.addAction(name, lambda k=key: self._exec(f"synth {_q(tid)} {k}"))
                if lane.instrument_type == "vst3":
                    menu.addAction("打開插件視窗，選音色…", lambda: self.open_instrument(tid))
                own = menu.addMenu("改用內附樂器")
                for inst in INSTRUMENTS.values():
                    own.addAction(inst.name, lambda k=inst.key: self._exec(f"track sound {_q(tid)} {k}"))
                menu.addAction("改用電腦上的插件…", lambda: self._pick_instrument(tid))
                menu.addAction("匯入 MIDI 檔…", lambda: self._import_midi(tid))
                menu.addAction("把這一軌做成聲音檔", lambda: self._exec(f"track bounce {_q(tid)}"))
                menu.addSeparator()
            menu.addAction(f"重新命名軌道「{_q(tid)}」…", lambda: self._ask_exec("重新命名軌道", "新軌名", tid, lambda n: f"track rename {_q(tid)} {_q(n)}"))
            menu.addAction(f"設定群組（目前 {lane.group_name}）…", lambda: self._ask_exec("設定群組", "群組名稱", lane.group_name, lambda n: f"track group {_q(tid)} {_q(n)}"))
            menu.addAction("複製這一軌", lambda: self._exec(f"track dup {_q(tid)}"))
            menu.addAction("往上移", lambda: self._exec(f"track up {_q(tid)}")).setEnabled(idx > 0)
            menu.addAction("往下移", lambda: self._exec(f"track down {_q(tid)}")).setEnabled(idx < len(c._lanes) - 1)
            hue = menu.addMenu("顏色")
            for name, code in TRACK_COLORS:
                pm = QPixmap(14, 14)
                pm.fill(QColor(f"#{code}"))
                hue.addAction(QIcon(pm), name, lambda k=code: self._exec(f"track color {_q(tid)} {k}"))
            hue.addAction("跟著群組", lambda: self._exec(f"track color {_q(tid)} off"))
            menu.addAction(f"刪除軌道「{_q(tid)}」", lambda: self._exec(f"track del {_q(tid)}"))
            menu.addSeparator()
        menu.addAction("新增音訊軌…", lambda: self._ask_exec("新增音訊軌", "軌名（不含空白）", "", lambda n: f"audio add {_q(n)}"))
        menu.addAction("新增鼓軌（取樣器）…", lambda: self._ask_exec("新增鼓軌", "軌名（不含空白）", "Drums", lambda n: f"sampler add {_q(n)} kit"))
        menu.addAction("新增軌道…", lambda: self._ask_exec("新增軌道", "id 群組 樂器（例：Harp 弦樂 harp；或 vst3 插件名）", "", lambda t: f"track add {t}"))
        return menu

    def _pick_instrument(self, tid: str) -> None:
        name = pick_plugin(self, INSTRUMENT)
        if name:
            self._exec(f"track sound {_q(tid)} vst3 {_q(name)}")

    def open_instrument(self, tid: str) -> None:
        tr = next(t for t in self._session.recipe["tracks"] if t["id"] == tid)
        ref = tr["vst3"]["plugin"]
        path = resolve_vst3_plugin(ref, getattr(self._session, "vst3_instruments", None))
        if path is None:
            self.notice.emit(f"找不到插件 {ref}。它可能被移走了，請到設定重新掃描")
            return
        self._plugin_window = InstrumentWindow(tid, path, ref, Path(self._session.midi_path).parent, tr["vst3"].get("state_file"), self._exec,
                                               self.notice.emit, self)

    def open_synth(self, tid: str) -> SynthDialog:
        cfg = next(t.get("synth") or {} for t in self._session.recipe["tracks"] if t["id"] == tid)
        self._synth_dlg = SynthDialog(tid, cfg, self._exec, self)
        self._synth_dlg.show()
        return self._synth_dlg

    def _ask_tempo_ramp(self, a: int, b: int) -> None:
        txt = _ask_text(self, "漸快或漸慢", "起點小節　速度　終點小節　速度", f"{a} 90 {b} 70")
        p = (txt or "").split()
        if len(p) == 4:
            self._exec(f"tempo ramp {p[0]}.1 {p[1]} {p[2]}.1 {p[3]}")

    # ── 自動化車道（檢視狀態；編輯一律走 `auto pt|ptdel|lane` 指令）──
    def _auto_targets_for(self, tid: str) -> list[str]:
        out = ["volume", "pan"]
        if self._session is None:
            return out
        try:
            out += [f"send.{s['bus']}" for s in self._session.sends(tid)]
            for sl in self._session.fx_slots(tid):
                params = FX_DEFAULTS[sl["kind"]] if sl["kind"] in FX_DEFAULTS else (sl.get("params") or {})
                out += [f"fx.{sl['id']}.{k}" for k in params]
        except Exception:
            pass
        return out

    def _auto_range(self, tid: str, target: str) -> tuple[float, float]:
        if target == "volume":
            return (-24.0, 12.0)
        if target == "pan":
            return (-1.0, 1.0)
        if target.startswith("send."):
            return (-60.0, 6.0)
        _, sid, param = target.split(".", 2)
        kind = next((sl["kind"] for sl in self._session.fx_slots(tid) if sl["id"] == sid), "vst3")
        lo, hi, _st, _dc = param_range(kind, param)
        return (lo, hi)

    def show_auto(self, tid: str, target: str) -> None:
        self._auto_targets[tid] = target
        self.refresh()

    def hide_auto(self, tid: str) -> None:
        self._auto_targets.pop(tid, None)
        self.refresh()

    def _sync_auto(self) -> None:
        auto: dict[str, dict[str, Any]] = {}
        for tid, target in list(self._auto_targets.items()):
            if tid not in self._lanes_by_id or self._session is None:
                self._auto_targets.pop(tid, None)
                continue
            try:
                auto[tid] = {"target": target, "pts": self._session.lanes(tid).get(target, []), "range": self._auto_range(tid, target)}
            except Exception:
                self._auto_targets.pop(tid, None)
        self.canvas.set_auto(auto)

    def _import_audio(self, tid: str, t: float) -> None:
        path = _pick_audio_file(self)
        if path:
            self._exec(f'clip import {_q(tid)} "{path}" at {_pos(t)}')

    def _import_midi(self, tid: str) -> None:
        path = _pick_midi_file(self)
        if path:
            self._exec(f'note import {_q(tid)} "{path}"')

    def _set_punch(self) -> None:
        """插入錄音範圍：有循環範圍就沿用，沒有才問。"""
        loop = self._session.loop_range
        if loop:
            self._exec(f"rec punch {loop[0]}.1 {loop[1] + 1}.1")
            return
        txt = _ask_text(self, "插入錄音範圍", "起點與終點（例 5.1 9.1 或 12s 16s）")
        if txt:
            self._exec(f"rec punch {txt}")

    def _ask_gain(self, tid: str, cid: str, cur: float) -> None:
        db = ask_db(self, "片段增益", cur)
        if db is not None and abs(db - cur) > 1e-9:
            self._exec(f"clip gain {_q(tid)} {cid} {db:g}")

    def _add_tune_actions(self, menu: QMenu, tid: str, clip: dict[str, Any]) -> None:
        cid = clip["id"]
        menu.addAction("修音…", lambda: self._tune_clip(tid, clip))
        menu.addAction("關閉修音", lambda: self._exec(f"clip tune {_q(tid)} {cid} off")).setEnabled(bool(clip.get("tune")))
        menu.addAction("移調…", lambda: self._pitch_clip(tid, clip))
        menu.addAction("伸縮…", lambda: self._stretch_clip(tid, clip))
        menu.addAction("檢視音高…", lambda: self._show_notes(tid, clip))

    def _tune_clip(self, tid: str, clip: dict[str, Any]) -> None:
        tune = clip.get("tune") or {}
        sc = ((self._session.recipe or {}).get("ui") or {}).get("scale")
        scale = tune.get("scale") or (f"{sc['root']}:{sc['mode']}" if sc else "")
        got = _ask_tune(self, float(tune.get("strength", 100)), "" if scale == "chromatic" else scale)
        if got is None:
            return
        strength, scale = got
        if strength <= 0:
            if tune:
                self._exec(f"clip tune {_q(tid)} {clip['id']} off")
            return
        # 音階一定寫出來：省略的話指令會沿用舊音階
        self._exec(f"clip tune {_q(tid)} {clip['id']} {strength:g} {_q(scale or 'chromatic')}")

    def _pitch_clip(self, tid: str, clip: dict[str, Any]) -> None:
        cur = float(clip.get("semitones", 0.0))
        v = _ask_semitones(self, cur)
        if v is not None and abs(v - cur) > 1e-9:
            self._exec(f"clip pitch {_q(tid)} {clip['id']} {v:g}")

    def _stretch_clip(self, tid: str, clip: dict[str, Any]) -> None:
        txt = _ask_text(self, "伸縮", "倍率（例 1.25）或目標長度（例 3.5s、3.5秒）", f"{float(clip.get('stretch', 1.0)):g}")
        if not txt:
            return
        v = txt.strip().lower().replace(" ", "").lstrip("×x")
        if v.endswith(("s", "秒")):
            self._exec(f"clip stretch {_q(tid)} {clip['id']} to {v[:-1]}s")
        else:
            self._exec(f"clip stretch {_q(tid)} {clip['id']} {v}")

    def _show_notes(self, tid: str, clip: dict[str, Any]) -> None:
        res = self._exec(f"clip notes {_q(tid)} {clip['id']}")
        if not res or not res[-1].ok:
            return
        self._notes_dlg = _NotesDialog(
            res[-1].data["notes"], bool(clip.get("tune")),
            lambda n, on: self._exec(f"clip tuneskip {_q(tid)} {clip['id']} {n} {'on' if on else 'off'}"), self)
        self._notes_dlg.show()

    def _ask_exec(self, title: str, label: str, default: str, make_cmd: Callable[[str], str]) -> None:
        txt = _ask_text(self, title, label, default)
        if txt and txt != default:
            self._exec(make_cmd(txt))

    def _user_zoom(self, value: int) -> None:
        self._auto_fit = False
        self.zoom_slider.setValue(value)

    def _on_fit_clicked(self) -> None:
        self._auto_fit = True
        self.fit_to_width()

    def _place_zoom_bar(self) -> None:
        x = _ArrangementCanvas.HEADER_W - self.zoom_bar.width() - 6
        y = (_ArrangementCanvas.RULER_H - self.zoom_bar.height()) // 2
        self.zoom_bar.move(x, y)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._place_zoom_bar()
        if self._auto_fit and self._lanes_by_id:
            self.fit_to_width()

    def _on_scroll(self, _v: int) -> None:
        self.canvas.set_scroll(
            self.scroll_area.horizontalScrollBar().value(), self.scroll_area.verticalScrollBar().value()
        )

    @property
    def tempo_map(self) -> TempoMap | None:
        return self._tempo_map

    @property
    def length_s(self) -> float:
        return self._length_s

    @property
    def beats_per_bar(self) -> int:
        return self._beats_per_bar

    @property
    def time_signature(self) -> str:
        return self._time_signature

    @property
    def lane_ids(self) -> list[str]:
        return list(self._lanes_by_id.keys())

    @property
    def selected_track(self) -> str | None:
        i = self.canvas._selected_lane_idx
        return self.canvas._lanes[i].track_id if 0 <= i < len(self.canvas._lanes) else None

    def get_lane(self, track_id: str) -> ArrangementTrackLane | None:
        return self._lanes_by_id.get(track_id)

    def position_info(self, sec: float) -> tuple[int, int, int, float]:
        """播放位置 → (小節, 拍, 格, BPM)，全部依速度地圖計算。"""
        bars = self.canvas._bars
        times = self.canvas._bar_ts
        i = max(0, min(bisect_right(times, sec + 1e-9) - 1, len(bars) - 1))
        bar_no, t0 = bars[i]
        t1 = times[i + 1] if i + 1 < len(times) else t0 + self._beats_per_bar * 0.5
        bar_len = max(1e-9, t1 - t0)
        frac = max(0.0, min(0.999999, (sec - t0) / bar_len))
        beat_f = frac * self._beats_per_bar
        beat = int(beat_f)
        tmap = self._tempo_map
        tpb = tmap.ticks_per_beat if tmap is not None and tmap.ticks_per_beat > 0 else 480
        tick = int((beat_f - beat) * tpb)
        bpm = 120.0
        if tmap is not None and tmap.events:
            abs_tick = (bar_no - 1 + frac) * self._beats_per_bar * tpb
            idx = max(0, bisect_right([e[0] for e in tmap.events], abs_tick) - 1)
            bpm = 60_000_000.0 / max(1, tmap.events[idx][1])
        return bar_no, beat + 1, tick, bpm

    def fit_to_width(self) -> None:
        avail = max(320, self.scroll_area.viewport().width() - _ArrangementCanvas.HEADER_W - 4)
        target = max(6.0, min(200.0, avail / max(1.0, self._length_s + 2.0)))
        self.zoom_slider.setValue(int(round(target)))
        self.canvas.set_zoom(target)  # 滑桿只有整數，這裡要剛好放滿

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 6 if event.angleDelta().y() > 0 else -6
            self._user_zoom(max(6, min(200, self.zoom_slider.value() + step)))
            event.accept()
            return
        super().wheelEvent(event)

    def load_project(self, recipe: dict[str, Any] | None, midi_path: Path | None) -> None:
        self._lanes_by_id.clear()
        if recipe is None:
            self._tempo_map = None
            self._length_s = 10.0
            self.canvas.set_arrangement_data([], length_s=10.0, tempo_map=None)
            return

        ts_str = str((recipe.get("midi") or {}).get("time_signature", "4/4"))
        self._time_signature = ts_str
        try:
            self._beats_per_bar = max(1, int(ts_str.split("/")[0]))
        except (ValueError, IndexError):
            self._beats_per_bar = 4

        midi_tracks: dict[str, dict[str, Any]] = {}
        length_s = float((recipe.get("midi") or {}).get("length_s") or 10.0)
        tmap: TempoMap | None = None
        model = None
        if self._session is not None:
            try:
                model = self._session.edit_model  # 綁定 session 時以編輯中的模型為準（含未存檔編輯）
            except Exception:
                model = None
        bars_override: list[tuple[int, float]] | None = None
        if model is not None:
            tmap = model.tempo_map()
            length_s = max(length_s, model.tick_to_seconds(model.end_tick()))
            sigs = model.timesig_events()
            if len({(n, d) for _t, n, d in sigs}) > 1:  # 拍號有變化：小節線改由模型計算
                bars_override = []
                b = 1
                while b < 3000:
                    t = model.tick_to_seconds(model.bar_to_tick(b))
                    bars_override.append((b, t))
                    if t > length_s + 2.0:
                        break
                    b += 1
        elif midi_path is not None and Path(midi_path).is_file():
            try:
                midi_tracks, m_len, tmap = load_midi(midi_path)
                length_s = max(length_s, m_len)
            except Exception:
                midi_tracks = {}
                tmap = None

        lanes: list[ArrangementTrackLane] = []
        clip_dir = self._session._project_dir() if self._session is not None else (Path(midi_path).parent if midi_path else None)
        for tr in recipe.get("tracks", []):
            tid = str(tr["id"])
            grp = str(tr.get("group", "other")).lower()
            inst_type = str(tr.get("instrument_type", ""))
            raw_notes: list[tuple[float, float, int, int]] = []
            max_dur = 0.0
            pitches: list[int] = []
            src_notes: list[Any] = []
            if model is not None:
                try:
                    src_notes = [
                        (tmap.tick_to_seconds(n.start), tmap.tick_to_seconds(n.start + n.dur), n.pitch, n.vel)
                        for n in model.notes(tid)
                    ]
                except Exception:
                    src_notes = []
            else:
                for src in tr.get("source_tracks") or []:
                    tdata = midi_tracks.get(src)
                    if tdata:
                        src_notes.extend(tdata.get("notes", []))
            for n in src_notes:
                t0 = float(n[0])
                t1 = max(t0 + 0.02, float(n[1]))
                pitch = int(n[2])
                vel = max(1, min(127, int(n[3])))
                raw_notes.append((t0, t1, pitch, vel))
                pitches.append(pitch)
                if (t1 - t0) > max_dur:
                    max_dur = t1 - t0
            raw_notes.sort(key=lambda x: x[0])
            lane = ArrangementTrackLane(
                track_id=tid,
                group_name=grp,
                instrument_type=inst_type,
                notes=raw_notes,
                note_t0s=[x[0] for x in raw_notes],
                max_note_dur=max_dur,
                min_pitch=min(pitches) if pitches else 48,
                max_pitch=max(pitches) if pitches else 72,
                source=source_tag(tr),
                title=track_title(tr),
                kind=str(tr.get("kind", "midi")),
                clips=[dict(c) for c in tr.get("clips") or []],
                clip_dir=clip_dir,
                takes=[dict(t) for t in tr.get("takes") or []],
                color=str(tr.get("color") or ""),
            )
            length_s = max([length_s] + [float(c["start"]) + float(c["length_s"]) for c in [*lane.clips, *lane.takes]])
            lanes.append(lane)
            self._lanes_by_id[tid] = lane

        self._tempo_map = tmap
        self._length_s = max(1.0, length_s)
        self.canvas.set_arrangement_data(
            lanes,
            length_s=self._length_s,
            tempo_map=tmap,
            beats_per_bar=self._beats_per_bar,
            sections=[
                {
                    **sec,
                    "start_s": (
                        float(sec["start_s"])
                        if "start_s" in sec
                        else model.tick_to_seconds(model.bar_to_tick(max(1, int(sec.get("bar_start", 1)))))
                        if model is not None
                        else (
                            tmap.tick_to_seconds(
                                max(0, int(sec.get("bar_start", 1)) - 1)
                                * tmap.ticks_per_beat
                                * self._beats_per_bar
                            )
                            if tmap is not None
                            else max(0.0, float(int(sec.get("bar_start", 1)) - 1) * self._beats_per_bar * 0.5)
                        )
                    ),
                }
                for sec in recipe.get("sections", [])
            ],
            loop=self._loop_from(recipe),
            bars=bars_override,
        )
        self._sync_auto()
        total_notes = sum(len(ln.notes) for ln in lanes)
        self.hint_label.setText(
            f"共 {len(lanes)} 軌 · {total_notes} 音符（點擊時間軸定位；雙擊軌道開鋼琴捲簾）"
        )
        self._auto_fit = True
        self.fit_to_width()
        self.canvas.setToolTip("點擊時間軸定位播放頭；雙擊任一軌道打開鋼琴捲簾；Ctrl＋滾輪縮放")

    @staticmethod
    def _loop_from(recipe: dict[str, Any]) -> tuple[int, int] | None:
        lp = (recipe.get("ui") or {}).get("loop")
        return (int(lp["start_bar"]), int(lp["end_bar"])) if lp else None

    def set_playhead_s(self, sec: float) -> None:
        self.canvas.set_playhead_s(sec)
