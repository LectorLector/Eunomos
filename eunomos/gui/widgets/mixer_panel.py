"""多軌混音台獨立元件（雙聲道電平表、推桿條 TrackStripWidget、固定母帶條、MixerPanelWidget）。

版面（第 4.4 節）：每軌一張 122px 的卡片：軌名（底下一條群組色）、效果槽、雙聲道電平表＋推桿、
增益與聲像、R／M／S。軌數多時橫向捲動；最右的母帶條固定不捲。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen, QValidator
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from eunomos.engine.fxchain import MAX_FX_SLOTS
from eunomos.engine.tone import TONES
from eunomos.engine.vocalfx import CHAINS
from eunomos.gui.theme import ThemeManager, repolish
from eunomos.gui.widgets import fx_dialogs as _fd
from eunomos.gui.widgets.track_style import group_source_text, mark_cells, theme_metrics, track_title

STRIP_WIDTH = 122
MASTER_STRIP_WIDTH = 128
FLOOR_DB = -120.0
SLOT_H = 30
CLIP_HOLD_S = 2.0
PEAK_HOLD_S = 1.5
FX_LABELS = {"eq": "EQ", "comp": "COMP", "delay": "DELAY", "reverb": "REVERB",
             **_fd.KIND_TITLES}
FX_GROUPS = (("等化與濾波", ("eq", "peq", "filter", "ladder")), ("壓縮與限制", ("comp", "limit", "gate", "deess", "duck")),
             ("空間", ("reverb", "delay", "width", "autopan")), ("調變", ("chorus", "flanger", "phaser", "tremolo")),
             ("破壞與變音", ("sat", "drive", "crush", "shift")))
CHAIN_LABELS = {"vocal": "人聲", "return": "殘響回送", "drums": "鼓"}
#: 電平表刻度：每個刻度在表上等距（0／-6／-12／-24／-48 dB）
SCALE_TICKS = (0.0, -6.0, -12.0, -24.0, -48.0)


def configure_compact_spin(
    sp: QDoubleSpinBox,
    min_v: float,
    max_v: float,
    step: float,
    decimals: int,
    suffix: str = "",
) -> QDoubleSpinBox:
    sp.setRange(min_v, max_v)
    sp.setSingleStep(step)
    sp.setDecimals(decimals)
    if suffix:
        sp.setSuffix(suffix)
    sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    sp.setAlignment(Qt.AlignmentFlag.AlignRight)
    return sp


def short_term_lufs(x: np.ndarray, sr: int) -> float | None:
    """短期（約 3 秒窗）響度 LUFS：x 形狀 (2, N)；不足 0.4 秒或靜音回傳 None。用專案已依賴的 pyloudnorm。"""
    if x.ndim != 2 or x.shape[1] < int(0.4 * sr):
        return None
    import pyloudnorm as pyln

    v = pyln.Meter(int(sr)).integrated_loudness(np.ascontiguousarray(x.T, dtype=np.float64))
    return float(v) if np.isfinite(v) else None


def db_to_fill(db: float) -> float:
    """dBFS → 電平表填滿比例 0..1（分段線性，刻度等距）。"""
    if db >= SCALE_TICKS[0]:
        return 1.0
    if db <= SCALE_TICKS[-1]:
        return 0.0
    n = len(SCALE_TICKS) - 1
    for i in range(n):
        hi, lo = SCALE_TICKS[i], SCALE_TICKS[i + 1]
        if lo <= db <= hi:
            frac_in = (db - lo) / (hi - lo)
            return (n - i - 1 + frac_in) / n
    return 0.0


class StereoMeterWidget(QWidget):
    """雙聲道垂直電平表（兩條細條，綠→黃→削峰紅），削峰時頂端 clip 色保持 2 秒。"""

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
        *,
        bar_w: int = 4,
        gap: int = 2,
        show_scale: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("StereoMeter")
        self._theme = theme_manager
        self._bar_w = bar_w
        self._gap = gap
        self._show_scale = show_scale
        self._base = "ok"
        self._l = FLOOR_DB
        self._r = FLOOR_DB
        self._clip_until = 0.0
        self._rms = (FLOOR_DB, FLOOR_DB)
        self._hold = [FLOOR_DB, FLOOR_DB]
        self._hold_t = [0.0, 0.0]
        self.fall_db = 2.0  # 每次更新的最大下降量（~30 fps → 約 60 dB/s）
        scale_w = 30 if show_scale else 0
        self.setFixedWidth(scale_w + bar_w * 2 + gap)
        self.setMinimumHeight(60)
        if self._theme is not None:
            self._theme.theme_reloaded.connect(lambda _t: self.update())

    # ── 資料 ───────────────────────────────────────────────────────────
    @property
    def levels_db(self) -> tuple[float, float]:
        return (self._l, self._r)

    @property
    def clip_active(self) -> bool:
        return time.monotonic() < self._clip_until

    @property
    def peak_hold_db(self) -> tuple[float, float]:
        return (self._hold[0], self._hold[1])

    @property
    def rms_db(self) -> tuple[float, float]:
        return self._rms

    def _now(self) -> float:
        return time.monotonic()

    def set_levels(self, left_db: float, right_db: float, rms: tuple[float, float] | None = None) -> None:
        left_db, right_db = float(left_db), float(right_db)
        now = self._now()
        for i, db in enumerate((left_db, right_db)):  # 峰值保持：超過就更新，1.5 秒沒被超過就回到目前電平
            if db >= self._hold[i] or now - self._hold_t[i] > PEAK_HOLD_S:
                self._hold[i], self._hold_t[i] = db, now
        self._rms = (float(rms[0]), float(rms[1])) if rms is not None else (FLOOR_DB, FLOOR_DB)
        self._l = left_db if left_db >= self._l else max(left_db, self._l - self.fall_db)
        self._r = right_db if right_db >= self._r else max(right_db, self._r - self.fall_db)
        if max(left_db, right_db) >= -0.1:
            self._clip_until = time.monotonic() + CLIP_HOLD_S
        self.update()

    def set_db(self, db: float) -> None:
        self.set_levels(db, db)

    def reset(self) -> None:
        self._l = self._r = FLOOR_DB
        self._clip_until = 0.0
        self._rms = (FLOOR_DB, FLOOR_DB)
        self._hold = [FLOOR_DB, FLOOR_DB]
        self.update()

    def set_color(self, key: str) -> None:
        """正常音量那一段的顏色；接近削峰仍然是警告色。"""
        self._base = key
        self.update()

    # ── 繪製 ───────────────────────────────────────────────────────────
    def _col(self, key: str, fallback: str) -> QColor:
        return self._theme.color(key) if self._theme else QColor(fallback)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        x0 = w - (self._bar_w * 2 + self._gap)
        well = self._col("well", "#262320")
        c_ok, c_warn, c_clip = self._col(self._base, "#5fbf7a"), self._col("warn", "#e0b44a"), self._col("clip", "#e5484d")
        top_pad = 4  # 頂端留給削峰燈
        bar_h = max(1, h - top_pad)

        if self._show_scale:
            if self._theme is not None:
                p.setFont(self._theme.font("mono", 10))
            muted = self._col("muted", "#958c80")
            line = self._col("line", "#2c2925")
            n = len(SCALE_TICKS) - 1
            for i, tick in enumerate(SCALE_TICKS):
                y = min(top_pad + int(round(bar_h * i / n)), h - 1)
                p.setPen(QPen(line, 1))
                p.drawLine(x0 - 4, y, x0 - 1, y)
                p.setPen(muted)
                ty = max(0, min(h - 12, y - 6))
                p.drawText(
                    QRectF(0, ty, x0 - 6, 12),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{int(tick)}",
                )

        p.setPen(Qt.PenStyle.NoPen)
        for idx, db in enumerate((self._l, self._r)):
            bx = x0 + idx * (self._bar_w + self._gap)
            p.fillRect(bx, top_pad, self._bar_w, bar_h, well)
            fill = int(round(bar_h * db_to_fill(db)))
            if fill <= 0:
                continue
            warn_y = int(round(bar_h * db_to_fill(-9.0)))
            clip_y = int(round(bar_h * db_to_fill(-1.0)))
            segs = ((0, min(fill, warn_y), c_ok), (warn_y, min(fill, clip_y), c_warn), (clip_y, fill, c_clip))
            for lo, hi, col in segs:
                if hi > lo:
                    p.fillRect(bx, top_pad + bar_h - hi, self._bar_w, hi - lo, col)
        c_core = QColor(self._col("text", "#ffffff"))
        c_core.setAlpha(90)
        for idx in range(2):  # RMS：亮色細芯；峰值保持：1px 橫線
            bx = x0 + idx * (self._bar_w + self._gap)
            rf = int(round(bar_h * db_to_fill(self._rms[idx])))
            if rf > 0:
                p.fillRect(bx + self._bar_w // 4, top_pad + bar_h - rf, max(1, self._bar_w // 2), rf, c_core)
            if self._hold[idx] > SCALE_TICKS[-1]:
                hy = top_pad + bar_h - int(round(bar_h * db_to_fill(self._hold[idx])))
                p.fillRect(bx, min(max(top_pad, hy), h - 1), self._bar_w, 1, self._col("text", "#ffffff"))
        if self.clip_active:
            p.fillRect(x0, 0, self._bar_w * 2 + self._gap, 3, c_clip)
        p.end()


class PeakBarWidget(StereoMeterWidget):
    """相容舊名稱：單軌峰值條（現在即雙聲道電平表）。"""

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(theme_manager, parent)
        self.setObjectName("PeakBar")


class PanSpin(QDoubleSpinBox):
    """聲像數值框：-1..1，顯示成 L12 / C / R18（×50）。"""

    def textFromValue(self, value: float) -> str:  # type: ignore[override]
        n = int(round(abs(value) * 50))
        if n == 0:
            return "C"
        return f"L{n}" if value < 0 else f"R{n}"

    def valueFromText(self, text: str) -> float:  # type: ignore[override]
        t = text.strip().upper()
        if t in ("", "C"):
            return 0.0
        try:
            if t[0] == "L":
                return -float(t[1:]) / 50.0
            if t[0] == "R":
                return float(t[1:]) / 50.0
            return float(t)
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):  # type: ignore[override]
        return (QValidator.State.Acceptable, text, pos)


def _eq_freq_text(freq: float) -> str:
    if freq >= 1000.0:
        k = freq / 1000.0
        return f"{k:.0f}k" if abs(k - round(k)) < 0.05 else f"{k:.1f}k"
    return f"{freq:.0f}"


class _TrackParamsPopup(QFrame):
    """點擊 EQ 槽時彈出的參數面板：單頻段 EQ 與殘響送出。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("TrackParamsPopup")
        self.setFrameShape(QFrame.Shape.NoFrame)


class TrackStripWidget(QFrame):
    """單軌的卡片。"""

    command_requested = Signal(str, str)  # (command_line, recompute_track_id)

    def __init__(
        self,
        track: dict[str, Any],
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
        *,
        bus: bool = False,
    ) -> None:
        super().__init__(parent)
        self.is_bus = bus
        self.project_dir: Path | None = None
        self.own_chains: Callable[[], Any] = dict  # 使用者自己存的效果鏈
        self._buses: list[str] = []
        self._tracks: list[str] = []
        self._out: str | None = None
        self._fx_sig: tuple | None = None
        self._slots: list[dict[str, Any]] = []
        self._sends: list[dict[str, Any]] = []
        self._solo_safe = False
        self._dlg: Any = None
        self.track_id = str(track["id"])
        self.owner = f"bus:{self.track_id}" if bus else self.track_id
        self.group_name = str(track.get("group", "other")).lower()
        self.group_key = theme_manager.group_key(f"{self.group_name}/{self.track_id}") if theme_manager is not None else self.group_name
        self._theme = theme_manager
        self._suppress = False
        self.setObjectName("TrackStrip")
        self.setProperty("group", self.group_name)
        self.setFixedWidth(STRIP_WIDTH)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # 1. 軌名，底下一條群組色
        head = QWidget()
        head.setObjectName("TrackHead")
        head_l = QVBoxLayout(head)
        head_l.setContentsMargins(12, 10, 10, 6)
        head_l.setSpacing(3)
        self.name_label = QLabel()
        self.name_label.setObjectName("TrackNameLabel")
        self.name_label.setToolTip(f"{self.track_id}（{group_source_text(track, 99)}）")
        title = track_title(track)
        self.name_label.setText(theme_metrics(theme_manager, 13, 500).elidedText(title, Qt.TextElideMode.ElideRight, STRIP_WIDTH - 26))
        self.name_label.setAccessibleName(title)
        self.name_label.setFixedHeight(20)
        head_l.addWidget(self.name_label)
        self.stripe = QFrame()
        self.stripe.setObjectName("TrackGroupStripe")
        self.stripe.setProperty("role", "group_stripe")
        self.stripe.setProperty("group", self.group_key)
        self.stripe.setFixedHeight(2)
        self.stripe.setFixedWidth(min(STRIP_WIDTH - 26, max(16, theme_metrics(theme_manager, 13, 500).horizontalAdvance(title))))
        head_l.addWidget(self.stripe)
        lay.addWidget(head)

        # 3. 效果槽列表
        fx = QWidget()
        fx.setObjectName("FxSlots")
        fx_l = QVBoxLayout(fx)
        fx_l.setContentsMargins(6, 0, 6, 0)
        fx_l.setSpacing(-3)
        self.eq_container = QWidget()  # EQ 槽那一列（「隱藏等化器」切換的對象）
        self.eq_container.setObjectName("EqContainer")
        eq_row = QVBoxLayout(self.eq_container)
        eq_row.setContentsMargins(0, 0, 0, 0)
        eq_row.setSpacing(0)
        self.eq_slot_btn = QPushButton("EQ")
        self.eq_slot_btn.setObjectName("EqSlotBtn")
        self.eq_slot_btn.setProperty("role", "fx_slot")
        self.eq_slot_btn.setToolTip("單頻段 EQ — 點擊編輯等化器與殘響送出")
        self.eq_slot_btn.clicked.connect(self._show_params_popup)
        eq_row.addWidget(self.eq_slot_btn)
        fx_l.addWidget(self.eq_container)
        self.slot_scroll = QScrollArea()  # 效果槽列（最多 8 槽＋一個空槽）；最多顯示 3 列，其餘捲動，避免撐高整條推桿
        self.slot_scroll.setObjectName("FxSlotScroll")
        self.slot_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.slot_scroll.setWidgetResizable(True)
        self.slot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.slot_scroll.viewport().setAutoFillBackground(False)
        slot_host = QWidget()
        slot_host.setObjectName("FxSlotHost")
        self.slot_box = QVBoxLayout(slot_host)
        self.slot_box.setContentsMargins(0, 0, 0, 0)
        self.slot_box.setSpacing(-3)
        self.slot_box.addStretch(1)
        self.slot_scroll.setWidget(slot_host)
        fx_l.addWidget(self.slot_scroll)
        self.slot_buttons: list[QPushButton] = []
        self.plugin_slot_btn: QPushButton | None = None
        self.send_btn = QPushButton("送出 —")
        self.send_btn.setObjectName("SendBtn")
        self.send_btn.setProperty("role", "fx_slot")
        self.send_btn.clicked.connect(self._show_send_menu)
        fx_l.addWidget(self.send_btn)
        lay.addWidget(fx)

        # 4. 雙聲道電平表＋推桿
        mid = QWidget()
        mid.setObjectName("FaderArea")
        mid_l = QHBoxLayout(mid)
        mid_l.setContentsMargins(8, 6, 8, 2)
        mid_l.setSpacing(2)
        self.peak_bar = StereoMeterWidget(theme_manager=theme_manager, bar_w=6, gap=2)
        if theme_manager is not None:
            self.peak_bar.set_color(f"group_{self.group_key}")
        self.meter = self.peak_bar
        self.gain_slider = QSlider(Qt.Orientation.Vertical)
        self.gain_slider.setObjectName("TrackGainSlider")
        self.gain_slider.setRange(-300, 300)
        self.gain_slider.setMinimumHeight(32)
        self.gain_slider.setFixedWidth(42)
        self.gain_slider.valueChanged.connect(self._on_gain_slider)
        mid_l.addStretch(1)
        mid_l.addWidget(self.peak_bar)
        mid_l.addWidget(self.gain_slider)
        mid_l.addStretch(1)
        lay.addWidget(mid, 1)

        # 5. 增益數值（等寬）
        self.gain_spin = configure_compact_spin(QDoubleSpinBox(), -30.0, 30.0, 0.5, 1, " dB")
        self.gain_spin.setObjectName("TrackGainSpin")
        self.gain_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gain_spin.setFixedHeight(20)
        self.gain_spin.valueChanged.connect(self._on_gain_spin)
        lay.addWidget(self.gain_spin)

        # 6. 底列：M / S / 聲像
        bottom = QWidget()
        bottom.setObjectName("StripBottom")
        bot_l = QHBoxLayout(bottom)
        bot_l.setContentsMargins(0, 0, 0, 4)
        bot_l.setSpacing(-6)
        bot_l.addStretch(1)
        self.mute_btn = QPushButton("靜")
        self.mute_btn.setObjectName("TrackMuteBtn")
        self.solo_btn = QPushButton("獨")
        self.solo_btn.setObjectName("TrackSoloBtn")
        for b, tip, verb in ((self.mute_btn, "靜音：這一軌不出聲", "mute"), (self.solo_btn, "獨奏：只聽這一軌", "solo")):
            b.setProperty("role", "strip_toggle")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda checked, v=verb: self.command_requested.emit(f"{v} {_fd.q(self.track_id)} {'on' if checked else 'off'}", ""))
        self.rec_btn = QPushButton("錄")
        self.rec_btn.setObjectName("TrackRecBtn")
        self.rec_btn.setProperty("role", "strip_toggle")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip("備錄：按下錄音鍵時，錄到這一軌（一次一軌）")
        self.rec_btn.clicked.connect(lambda on: self.command_requested.emit(f"rec arm {_fd.q(self.track_id) if on else 'off'}", ""))
        for b in (self.rec_btn, self.mute_btn, self.solo_btn):
            b.setFixedSize(34, 34)
            bot_l.addWidget(b)
        bot_l.addStretch(1)
        self.name_label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.name_label.customContextMenuRequested.connect(lambda pos: self.build_name_menu().exec(self.name_label.mapToGlobal(pos)))
        self.pan_spin = configure_compact_spin(PanSpin(), -1.0, 1.0, 0.05, 2)
        self.pan_spin.setObjectName("TrackPanSpin")
        self.pan_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pan_spin.setFixedHeight(18)
        self.pan_spin.setToolTip("聲像（L50 最左 … R50 最右）")
        self.pan_spin.valueChanged.connect(self._on_pan_spin)
        lay.addWidget(self.pan_spin)
        lay.addWidget(bottom)
        self.bottom_row = bottom
        if bus:  # 匯流排條：只有名稱、效果槽、推桿
            for w in (self.eq_container, bottom, self.pan_spin, self.peak_bar):
                w.setVisible(False)
            self.name_label.setToolTip(f"匯流排 {self.track_id}")

        # 彈出參數面板（EQ／殘響）：控制項仍是本條的屬性，行為與舊版相同
        self._popup = _TrackParamsPopup(self)
        pl = QVBoxLayout(self._popup)
        pl.setContentsMargins(10, 8, 10, 8)
        pl.setSpacing(5)
        ttl = QLabel(title)
        ttl.setObjectName("PopupTitle")
        pl.addWidget(ttl)

        wet_row = QHBoxLayout()
        wet_row.setSpacing(4)
        wet_lbl = QLabel("殘響")
        wet_lbl.setObjectName("TrackFieldLabel")
        self.wet_spin = configure_compact_spin(QDoubleSpinBox(), 0.0, 1.0, 0.05, 2)
        self.wet_spin.setObjectName("TrackWetSpin")
        self.wet_spin.valueChanged.connect(self._on_wet_spin)
        wet_row.addWidget(wet_lbl)
        wet_row.addWidget(self.wet_spin, 1)
        pl.addLayout(wet_row)
        self.wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.wet_slider.setObjectName("TrackWetSlider")
        self.wet_slider.setRange(0, 100)
        self.wet_slider.valueChanged.connect(self._on_wet_slider)
        pl.addWidget(self.wet_slider)

        eq_hdr = QLabel("EQ（頻率 Hz／增益 dB／Q）")
        eq_hdr.setObjectName("TrackFieldLabel")
        pl.addWidget(eq_hdr)
        self.eq_freq_spin = configure_compact_spin(QDoubleSpinBox(), 40.0, 18000.0, 50.0, 0, "Hz")
        self.eq_freq_spin.setObjectName("TrackEqFreqSpin")
        self.eq_freq_spin.setValue(1000.0)
        pl.addWidget(self.eq_freq_spin)
        eq_gq = QHBoxLayout()
        eq_gq.setSpacing(4)
        self.eq_gain_spin = configure_compact_spin(QDoubleSpinBox(), -18.0, 18.0, 0.5, 1)
        self.eq_gain_spin.setObjectName("TrackEqGainSpin")
        self.eq_gain_spin.setProperty("role", "compact_spin")
        self.eq_gain_spin.setValue(0.0)
        self.eq_gain_spin.setToolTip("EQ 增益 (dB)")
        self.eq_q_spin = configure_compact_spin(QDoubleSpinBox(), 0.3, 8.0, 0.1, 1)
        self.eq_q_spin.setObjectName("TrackEqQSpin")
        self.eq_q_spin.setProperty("role", "compact_spin")
        self.eq_q_spin.setValue(1.0)
        self.eq_q_spin.setToolTip("EQ 品質因數 (Q)")
        eq_gq.addWidget(self.eq_gain_spin, 1)
        eq_gq.addWidget(self.eq_q_spin, 1)
        pl.addLayout(eq_gq)
        eq_btn_row = QHBoxLayout()
        eq_btn_row.setSpacing(4)
        self.eq_apply_btn = QPushButton("套用")
        self.eq_apply_btn.setObjectName("TrackEqApplyBtn")
        self.eq_apply_btn.setProperty("role", "compact")
        self.eq_apply_btn.clicked.connect(self._on_eq_apply)
        self.eq_clear_btn = QPushButton("清除")
        self.eq_clear_btn.setObjectName("TrackEqClearBtn")
        self.eq_clear_btn.setProperty("role", "compact")
        self.eq_clear_btn.clicked.connect(self._on_eq_clear)
        eq_btn_row.addWidget(self.eq_apply_btn, 1)
        eq_btn_row.addWidget(self.eq_clear_btn, 1)
        pl.addLayout(eq_btn_row)
        self._popup.setFixedWidth(176)

        self.sync_from_track(track)
        repolish(self.stripe)
        mark_cells(self)

    # ── 顯示 ───────────────────────────────────────────────────────────
    def _show_params_popup(self) -> None:
        self._popup.adjustSize()
        pos = self.eq_slot_btn.mapToGlobal(self.eq_slot_btn.rect().bottomLeft())
        self._popup.move(pos.x(), pos.y() + 2)
        self._popup.show()

    def set_eq_visible(self, visible: bool) -> None:
        self.eq_container.setVisible(visible)

    def _refresh_eq_slot_text(self) -> None:
        g = self.eq_gain_spin.value()
        self.eq_slot_btn.setText(f"EQ {_eq_freq_text(self.eq_freq_spin.value())} {g:+.1f}" if g else "EQ")

    def sync_from_track(self, track: dict[str, Any]) -> None:
        self._suppress = True
        try:
            mx = track.get("mix") or {}
            g = float(mx.get("extra_db", track.get("gain_db", 0.0)))
            raw_pan = mx.get("pan", track.get("pan", 0.0))
            p = 0.0 if isinstance(raw_pan, str) and raw_pan.lower() in ("center", "c", "") else float(raw_pan)
            w = float(mx.get("wet", track.get("reverb_send", 0.0)))
            self.gain_spin.setValue(g)
            self.gain_slider.setValue(int(round(g * 10)))
            self.pan_spin.setValue(p)
            self.wet_spin.setValue(w)
            self.wet_slider.setValue(int(round(w * 100)))
            bands = mx.get("eq") or track.get("eq_bands") or []
            if bands:
                b0 = bands[0]
                self.eq_freq_spin.setValue(float(b0.get("freq", b0.get("freq_hz", 1000.0))))
                self.eq_gain_spin.setValue(float(b0.get("gain_db", 0.0)))
                self.eq_q_spin.setValue(float(b0.get("q", 1.0)))
            self._refresh_eq_slot_text()
            self.mute_btn.setChecked(bool(mx.get("mute")))
            self.solo_btn.setChecked(bool(mx.get("solo")))
            self._solo_safe = bool(mx.get("solo_safe"))
            self._sends = list(track.get("sends") or [])
            self._out = track.get("out")
            self.stripe.setStyleSheet(f"background: {track['color']};" if track.get("color") else "")
            self._refresh_sends()
            self._refresh_fx(list(track.get("fx") or []))
        finally:
            self._suppress = False

    def set_peak_db(self, db: float) -> None:
        self.peak_bar.set_db(db)

    def set_levels(self, left_db: float, right_db: float, rms: tuple[float, float] | None = None) -> None:
        self.peak_bar.set_levels(left_db, right_db, rms)

    # ── 效果槽 ─────────────────────────────────────────────────────────
    def _fx_cmd(self, cmd: str) -> None:
        self.command_requested.emit(cmd, "" if self.is_bus else self.track_id)

    @staticmethod
    def slot_label(slot: dict[str, Any]) -> str:
        return str(slot.get("plugin") or FX_LABELS.get(slot["kind"], slot["kind"]))

    def _refresh_fx(self, slots: list[dict[str, Any]]) -> None:
        sig = tuple((s["id"], self.slot_label(s), bool(s.get("bypass"))) for s in slots)
        self._slots = slots
        if sig == self._fx_sig:
            return
        self._fx_sig = sig
        for b in self.slot_buttons:
            self.slot_box.removeWidget(b)
            b.deleteLater()
        self.slot_buttons = []
        self.plugin_slot_btn = None
        fm = QFontMetrics(self.font())
        for i in range(min(len(slots), MAX_FX_SLOTS) + (1 if len(slots) < MAX_FX_SLOTS else 0)):
            b = QPushButton()
            if i < len(slots):
                sl = slots[i]
                b.setObjectName("FxSlotBtn")
                b.setProperty("role", "fx_slot")
                b.setProperty("bypassed", bool(sl.get("bypass")))
                b.setText(fm.elidedText(f"{i + 1} {self.slot_label(sl)}", Qt.TextElideMode.ElideRight, STRIP_WIDTH - 42))
                b.setToolTip(f"{self.slot_label(sl)}{'（旁通）' if sl.get('bypass') else ''} — 點擊編輯參數，右鍵更多")
                b.clicked.connect(lambda _c=False, k=i: self.edit_slot(k))
                b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda pos, k=i, w=b: self.build_slot_menu(k).exec(w.mapToGlobal(pos)))
            else:
                b.setObjectName("PluginSlotBtn")
                b.setProperty("role", "fx_empty")
                b.setText("+ 插件")
                b.setToolTip("點擊加入內建效果或 VST3")
                b.clicked.connect(lambda _c=False, k=i, w=b: self.build_add_menu(k).exec(w.mapToGlobal(QPoint(0, w.height()))))
                self.plugin_slot_btn = b
            b.setFixedHeight(SLOT_H)
            self.slot_box.insertWidget(len(self.slot_buttons), b)
            self.slot_buttons.append(b)
            repolish(b)
        self.slot_scroll.setFixedHeight(min(len(self.slot_buttons), 3) * (SLOT_H - 3) + 3)

    def build_add_menu(self, index: int) -> QMenu:
        """空槽選單：全部內建效果（側鏈要選觸發軌）＋效果鏈＋VST3…（開插件瀏覽器）。"""
        menu = QMenu(self)
        feel = menu.addMenu("調音色")
        for key, name in TONES.items():
            feel.addAction(f"{name}一點", lambda k=key: self._fx_cmd(f"tone {_fd.q(self.owner)} {k} 2"))
        feel.addSeparator()
        feel.addAction("回到原來的聲音", lambda: self._fx_cmd(f"tone {_fd.q(self.owner)} off"))
        menu.addSeparator()
        for title, kinds in FX_GROUPS:
            sub = menu.addMenu(title)
            for kind in kinds:
                if kind != "duck":
                    sub.addAction(FX_LABELS.get(kind, kind), lambda k=kind: self._fx_cmd(f"fx add {_fd.q(self.owner)} {k}"))
                    continue
                duck = sub.addMenu(FX_LABELS["duck"])
                keys = self.key_tracks()
                if not keys:
                    duck.addAction("（沒有可當觸發的軌）").setEnabled(False)
                for t in keys:
                    duck.addAction(t, lambda tt=t: self._fx_cmd(f"fx add {_fd.q(self.owner)} duck key={_fd.q(tt)}"))
        chains = menu.addMenu("效果鏈")
        for name in CHAINS:
            chains.addAction(CHAIN_LABELS.get(name, name), lambda n=name: self._fx_cmd(f"fx chain {_fd.q(self.owner)} {n}"))
        own = self.own_chains()
        if own:
            chains.addSeparator()
            for name in own:
                chains.addAction(name, lambda n=name: self._fx_cmd(f"fx chain {_fd.q(self.owner)} {_fd.q(n)}"))
            drop = chains.addMenu("刪除存過的")
            for name in own:
                drop.addAction(name, lambda n=name: self._fx_cmd(f"fx forget {_fd.q(n)}"))
        if self._slots:
            menu.addAction("把這一軌的效果存成效果鏈…", self.store_chain)
        menu.addSeparator()
        menu.addAction("VST3…", self.add_vst3)
        return menu

    def store_chain(self) -> None:
        name = _fd.ask_text(self, "存成效果鏈", "名稱")
        if name:
            self._fx_cmd(f"fx store {_fd.q(self.owner)} {_fd.q(name)}")

    def add_vst3(self) -> None:
        name = _fd.pick_plugin(self)
        if name:
            self._fx_cmd(f"fx add {_fd.q(self.owner)} vst3 {_fd.q(name)}")

    def build_slot_menu(self, i: int) -> QMenu:
        sl = self._slots[i]
        sid = sl["id"]
        menu = QMenu(self)
        menu.addAction("取消旁通" if sl.get("bypass") else "旁通", lambda: self._fx_cmd(f"fx bypass {_fd.q(self.owner)} {sid}"))
        menu.addAction("編輯參數…", lambda: self.edit_slot(i))
        up = menu.addAction("上移", lambda: self._fx_cmd(f"fx move {_fd.q(self.owner)} {sid} {i}"))
        up.setEnabled(i > 0)
        dn = menu.addAction("下移", lambda: self._fx_cmd(f"fx move {_fd.q(self.owner)} {sid} {i + 2}"))
        dn.setEnabled(i < len(self._slots) - 1)
        menu.addSeparator()
        menu.addAction("移除", lambda: self._fx_cmd(f"fx del {_fd.q(self.owner)} {sid}"))
        return menu

    def edit_slot(self, i: int) -> None:
        sl = self._slots[i]
        plug = None
        if sl["kind"] == "vst3":
            try:
                from eunomos.assets.config import resolve_vst3_plugin

                plug = resolve_vst3_plugin(str(sl.get("plugin", "")))
            except Exception:
                plug = None
        self._dlg = _fd.FxParamDialog(self.owner, sl, self._fx_cmd, self.project_dir, plug, self, key_tracks=self.key_tracks())
        self._dlg.show()

    # ── 靜音／獨奏安全 ───────────────────────────────────────────────────
    def build_name_menu(self) -> QMenu:
        menu = QMenu(self)
        act = menu.addAction("獨奏安全")
        act.setCheckable(True)
        act.setChecked(self._solo_safe)
        act.triggered.connect(lambda checked: self.command_requested.emit(f"solosafe {_fd.q(self.track_id)} {'on' if checked else 'off'}", ""))
        act.setEnabled(not self.is_bus)
        return menu

    # ── 送出 ───────────────────────────────────────────────────────────
    def set_buses(self, bus_ids: list[str]) -> None:
        self._buses = list(bus_ids)
        self.send_btn.setVisible(bool(self._buses or self._sends or self._out))  # 沒有匯流排就沒有地方可以送

    def set_tracks(self, track_ids: list[str]) -> None:
        self._tracks = list(track_ids)

    def key_tracks(self) -> list[str]:
        """可當側鏈觸發的軌（排除自己）。"""
        return [t for t in self._tracks if self.is_bus or t != self.track_id]

    def _refresh_sends(self) -> None:
        if not self._sends:
            txt = "送出 —"
        elif len(self._sends) == 1:
            txt = f"→ {self._sends[0]['bus']} {float(self._sends[0]['db']):g}"
        else:
            txt = f"→ {len(self._sends)} 個送出"
        if self._out:  # 輸出不是主混音：按鈕直接寫出去向
            txt = f"⇒ {self._out}" + (f" ＋送{len(self._sends)}" if self._sends else "")
        fm = QFontMetrics(self.font())
        self.send_btn.setText(fm.elidedText(txt, Qt.TextElideMode.ElideRight, STRIP_WIDTH - 42))
        tips = [f"輸出到 {self._out or '主混音'}"]
        tips += [f"送出 {s['bus']}  {float(s['db']):+.1f} dB（{s.get('pos', 'post')}）" for s in self._sends]
        self.send_btn.setToolTip("\n".join(tips))

    def _route_cmd(self, cmd: str) -> None:
        self.command_requested.emit(cmd, "" if self.is_bus else self.track_id)

    def build_send_menu(self) -> QMenu:
        menu = QMenu(self)
        buses = [b for b in self._buses if not (self.is_bus and b == self.track_id)]
        cur = {s["bus"]: s for s in self._sends}
        if not buses:
            menu.addAction("（尚無匯流排，先按「＋ 匯流排」）").setEnabled(False)
        for b in buses:
            label = f"{b}  {float(cur[b]['db']):+.1f} dB" if b in cur else f"{b}  關"
            menu.addAction(label, lambda bb=b: self.set_send(bb))
        off = [b for b in buses if b in cur]
        if off:
            menu.addSeparator()
            for b in off:
                menu.addAction(f"關閉送出 {b}", lambda bb=b: self._route_cmd(f"send {_fd.q(self.owner)} {_fd.q(bb)} off"))
        menu.addSeparator()
        outs = menu.addMenu("輸出到")
        for b in [None, *buses]:
            act = outs.addAction(b or "主混音", lambda bb=b: self._route_cmd(f"route {_fd.q(self.owner)} {_fd.q(bb or 'main')}"))
            act.setCheckable(True)
            act.setChecked(self._out == b)
        return menu

    def _show_send_menu(self) -> None:
        self.build_send_menu().exec(self.send_btn.mapToGlobal(QPoint(0, self.send_btn.height())))

    def set_send(self, bus: str) -> None:
        cur = next((s for s in self._sends if s["bus"] == bus), None)
        db = _fd.ask_db(self, f"送出到 {bus}", float(cur["db"]) if cur else -6.0)
        if db is not None:
            self._route_cmd(f"send {_fd.q(self.owner)} {_fd.q(bus)} {db:g}")

    # ── 事件 → 指令 ────────────────────────────────────────────────────
    def _on_gain_slider(self, v: int) -> None:
        if self._suppress:
            return
        self.gain_spin.setValue(v / 10.0)

    def _on_gain_spin(self, v: float) -> None:
        if self._suppress:
            return
        self._suppress = True
        self.gain_slider.setValue(int(round(v * 10)))
        self._suppress = False
        if self.is_bus:
            self.command_requested.emit(f"bus gain {_fd.q(self.track_id)} {v:.2f}", "")
        else:
            self.command_requested.emit(f"set extra_db {_fd.q(self.track_id)} {v:.2f}", "")

    def _on_pan_spin(self, v: float) -> None:
        if self._suppress:
            return
        self.command_requested.emit(f"set pan {_fd.q(self.track_id)} {v:.2f}", self.track_id)

    def _on_wet_slider(self, v: int) -> None:
        if self._suppress:
            return
        self.wet_spin.setValue(v / 100.0)

    def _on_wet_spin(self, v: float) -> None:
        if self._suppress:
            return
        self._suppress = True
        self.wet_slider.setValue(int(round(v * 100)))
        self._suppress = False
        self.command_requested.emit(f"set wet {_fd.q(self.track_id)} {v:.2f}", "")

    def _on_eq_apply(self) -> None:
        cmd = (
            f"set eq {_fd.q(self.track_id)} peak "
            f"{self.eq_freq_spin.value():.1f} "
            f"{self.eq_gain_spin.value():.2f} "
            f"{self.eq_q_spin.value():.2f}"
        )
        self._refresh_eq_slot_text()
        self.command_requested.emit(cmd, self.track_id)

    def _on_eq_clear(self) -> None:
        self.command_requested.emit(f"set eq {_fd.q(self.track_id)} clear", self.track_id)


class MasterStripWidget(QFrame):
    """固定在混音台最右的母帶條：雙聲道電平表（含 dB 刻度）、上限標示、真峰值數值。不隨軌道捲動。"""

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MasterStrip")
        self.setFixedWidth(MASTER_STRIP_WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("MasterStripBar")
        bar.setFixedSize(26, 2)
        head = QWidget()
        head_l = QVBoxLayout(head)
        head_l.setContentsMargins(12, 10, 10, 6)
        head_l.setSpacing(3)
        self.title_label = QLabel("母帶")
        self.title_label.setObjectName("MasterStripTitle")
        self.ceiling_label = QLabel("上限 — dBTP")
        self.ceiling_label.setObjectName("MasterCeilingLabel")
        self.title_label.setFixedHeight(20)
        head_l.addWidget(self.title_label)
        head_l.addWidget(bar)
        head_l.addWidget(self.ceiling_label)
        lay.addWidget(head)

        body = QWidget()
        body_l = QHBoxLayout(body)
        body_l.setContentsMargins(6, 6, 22, 6)
        self.meter = StereoMeterWidget(theme_manager, bar_w=8, gap=4, show_scale=True)
        self.meter.setObjectName("MasterMeter")
        self.meter.set_color("key")
        body_l.addStretch(1)
        body_l.addWidget(self.meter)
        body_l.addStretch(1)
        lay.addWidget(body, 1)

        self.tp_label = QLabel("— dBTP")
        self.tp_label.setObjectName("MasterTpLabel")
        self.tp_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tp_label.setFixedHeight(24)
        lay.addWidget(self.tp_label)
        self.lufs_label = QLabel("— LUFS")
        self.lufs_label.setObjectName("MasterLufsLabel")
        self.lufs_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lufs_label.setToolTip("短期響度（3 秒窗）")
        self.lufs_label.setFixedHeight(26)
        lay.addWidget(self.lufs_label)
        mark_cells(self)

    def set_levels(self, left_db: float, right_db: float, rms: tuple[float, float] | None = None) -> None:
        self.meter.set_levels(left_db, right_db, rms)

    def set_lufs(self, lufs: float | None) -> None:
        self.lufs_label.setText("— LUFS" if lufs is None else f"{lufs:.1f} LUFS")

    def set_ceiling(self, db: float | None) -> None:
        self.ceiling_label.setText("上限 — dBTP" if db is None else f"上限 {db:+.1f} dBTP")

    def set_tp(self, db: float | None) -> None:
        self.tp_label.setText("— dBTP" if db is None or db < -100 else f"{db:+.1f} dBTP")


class MixerPanelWidget(QFrame):
    """多軌混音台：橫向捲動的推桿條＋固定母帶條。"""

    strip_command_requested = Signal(str, str)
    run_clicked = Signal()
    remix_clicked = Signal()
    balance_clicked = Signal()
    add_track_clicked = Signal()
    add_bus_clicked = Signal()

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MixerPanel")
        self._theme = theme_manager
        self._eq_visible = True
        self._project_dir: Path | None = None
        self.own_chains: Callable[[], Any] = dict
        self.track_strips: dict[str, TrackStripWidget] = {}
        self.bus_strips: dict[str, TrackStripWidget] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        hdr = QFrame()
        hdr.setObjectName("MixerHeader")
        hdr.setFixedHeight(36)
        hdr_row = QHBoxLayout(hdr)
        hdr_row.setContentsMargins(16, 6, 14, 0)
        hdr_row.setSpacing(6)
        self.title_label = QLabel("混音台")
        self.title_label.setObjectName("SectionTitle")
        self.title_label.setToolTip("支援拖曳 WAV 至視窗直接匯入新軌")
        hdr_row.addWidget(self.title_label)
        hdr_row.addStretch(1)

        self.toggle_eq_btn = QPushButton("隱藏等化器")
        self.toggle_eq_btn.setObjectName("ToggleEqBtn")
        self.toggle_eq_btn.setProperty("role", "compact")
        self.toggle_eq_btn.setCheckable(True)
        self.toggle_eq_btn.toggled.connect(self._on_toggle_eq)

        self.quick_run_btn = QPushButton("產生聲音")
        self.quick_run_btn.setObjectName("QuickRunBtn")
        self.quick_run_btn.setProperty("role", "compact")
        self.quick_run_btn.setToolTip("改過音符或樂器以後按這個：重新演奏每一軌，再混在一起")
        self.quick_run_btn.clicked.connect(self.run_clicked.emit)

        self.balance_btn = QPushButton("幫我混音")
        self.balance_btn.setObjectName("BalanceBtn")
        self.balance_btn.setProperty("role", "compact")
        self.balance_btn.setToolTip("量過每一軌之後，一次調好音量、左右、等化、壓縮和殘響。可以復原")
        self.balance_btn.clicked.connect(self.balance_clicked.emit)
        self.add_track_btn = QPushButton("＋ 軌道")
        self.add_track_btn.setObjectName("AddTrackBtn")
        self.add_track_btn.setProperty("role", "compact")
        self.add_track_btn.setToolTip("新增軌道（名字、群組、樂器）")
        self.add_track_btn.clicked.connect(self.add_track_clicked.emit)
        self.add_bus_btn = QPushButton("＋ 匯流排")
        self.add_bus_btn.setObjectName("AddBusBtn")
        self.add_bus_btn.setProperty("role", "compact")
        self.add_bus_btn.setToolTip("好幾軌一起處理用的通道：可以放效果，軌道用「送出」送進來")
        self.add_bus_btn.clicked.connect(self.add_bus_clicked.emit)
        for b in (self.add_track_btn, self.add_bus_btn):
            hdr_row.addWidget(b)
        hdr_row.addWidget(self.toggle_eq_btn)
        hdr_row.addWidget(self.quick_run_btn)
        hdr_row.addWidget(self.balance_btn)
        lay.addWidget(hdr)

        body = QWidget()
        body_l = QHBoxLayout(body)
        body_l.setContentsMargins(0, 0, 14, 12)
        body_l.setSpacing(12)

        self.strip_scroll = QScrollArea()
        self.strip_scroll.setObjectName("StripScrollArea")
        self.strip_scroll.setWidgetResizable(True)
        self.strip_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.strip_container = QWidget()
        self.strip_container.setObjectName("StripContainer")
        self.strip_layout = QHBoxLayout(self.strip_container)
        self.strip_layout.setContentsMargins(14, 6, 0, 0)
        self.strip_layout.setSpacing(12)
        self.strip_layout.addStretch(1)
        self.strip_scroll.setWidget(self.strip_container)
        body_l.addWidget(self.strip_scroll, 1)

        self.master_strip = MasterStripWidget(theme_manager)
        master_l = QVBoxLayout()
        master_l.setContentsMargins(0, 6, 0, 0)
        master_l.addWidget(self.master_strip)
        body_l.addLayout(master_l)
        lay.addWidget(body, 1)

        mark_cells(self)

    def _on_toggle_eq(self, hidden: bool) -> None:
        self._eq_visible = not hidden
        self.toggle_eq_btn.setText("顯示等化器" if hidden else "隱藏等化器")
        for strip in self.track_strips.values():
            strip.set_eq_visible(self._eq_visible)

    def set_armed(self, track_id: str | None) -> None:
        for tid, strip in self.track_strips.items():
            strip.rec_btn.setChecked(tid == track_id)

    def set_project_dir(self, path: Path | None) -> None:
        self._project_dir = path
        for st in [*self.track_strips.values(), *self.bus_strips.values()]:
            st.project_dir = path
            st.own_chains = self.own_chains

    def sync_tracks(
        self, tracks: list[dict[str, Any]], *, rebuild: bool = False, buses: list[dict[str, Any]] | None = None
    ) -> None:
        buses = list(buses or [])
        bus_ids = [str(b["id"]) for b in buses]
        if rebuild or [str(t["id"]) for t in tracks] != list(self.track_strips) or bus_ids != list(self.bus_strips):
            for strip in [*self.track_strips.values(), *self.bus_strips.values()]:
                self.strip_layout.removeWidget(strip)
                strip.deleteLater()
            self.track_strips.clear()
            self.bus_strips.clear()
            while self.strip_layout.count() > 0:
                item = self.strip_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            for tr in tracks:
                strip = TrackStripWidget(tr, theme_manager=self._theme)
                strip.set_eq_visible(self._eq_visible)
                strip.command_requested.connect(self.strip_command_requested.emit)
                self.strip_layout.addWidget(strip)
                self.track_strips[str(tr["id"])] = strip
            for b in buses:
                strip = TrackStripWidget(
                    {"id": b["id"], "group": "bus", "instrument_type": "aux", "gain_db": b.get("gain_db", 0.0), "fx": b.get("fx") or [],
                     "sends": b.get("sends") or [], "out": b.get("out")},
                    theme_manager=self._theme,
                    bus=True,
                )
                strip.command_requested.connect(self.strip_command_requested.emit)
                self.strip_layout.addWidget(strip)
                self.bus_strips[str(b["id"])] = strip
            self.strip_layout.addStretch(1)
            self.set_project_dir(self._project_dir)
        else:
            for tr in tracks:
                tid = str(tr["id"])
                if tid in self.track_strips:
                    self.track_strips[tid].sync_from_track(tr)
            for b in buses:
                self.bus_strips[str(b["id"])].sync_from_track(
                    {"id": b["id"], "gain_db": b.get("gain_db", 0.0), "fx": b.get("fx") or [],
                     "sends": b.get("sends") or [], "out": b.get("out")}
                )
        for st in [*self.track_strips.values(), *self.bus_strips.values()]:
            st.set_buses(bus_ids)
            st.set_tracks([str(t["id"]) for t in tracks])

    # ── 電平表 ─────────────────────────────────────────────────────────
    def update_peaks(self, peaks_db: dict[str, float]) -> None:
        """相容舊介面：每軌單一峰值（兩聲道相同）。"""
        for tid, db in peaks_db.items():
            if tid in self.track_strips:
                self.track_strips[tid].set_peak_db(db)

    def update_levels(
        self,
        tracks: dict[str, tuple[float, float]],
        master: tuple[float, float],
        tracks_rms: dict[str, tuple[float, float]] | None = None,
        master_rms: tuple[float, float] | None = None,
    ) -> None:
        rms = tracks_rms or {}
        for tid, (lv, rv) in tracks.items():
            strip = self.track_strips.get(tid)
            if strip is not None:
                strip.set_levels(lv, rv, rms.get(tid))
        self.master_strip.set_levels(*master, master_rms)

    def reset_meters(self) -> None:
        """停止或無分軌時：餵入最低電平，讓電平表自然回落。"""
        for strip in self.track_strips.values():
            strip.set_levels(FLOOR_DB, FLOOR_DB)
        self.master_strip.set_levels(FLOOR_DB, FLOOR_DB)

    def meters_at_floor(self) -> bool:
        meters = [st.meter for st in self.track_strips.values()] + [self.master_strip.meter]
        return all(max(m.levels_db) <= FLOOR_DB + 0.5 for m in meters)
