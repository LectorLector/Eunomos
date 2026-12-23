"""母帶與響度分析獨立面板（LufsBarWidget、MasterMeterPanelWidget）。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.mixer_panel import configure_compact_spin
from eunomos.gui.widgets.spectrum import SpectrumWidget
from eunomos.gui.widgets.track_style import GROUP_NAMES


class LufsBarWidget(QWidget):
    """母帶響度／峰值長條量表（無真實量測時顯示「—」，配色取自 ThemeManager）。"""

    def __init__(
        self,
        title: str,
        min_val: float = -36.0,
        max_val: float = 0.0,
        warn_val: float = -6.0,
        clip_val: float = -1.0,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("LufsBar")
        self._theme = theme_manager
        self._title = title
        self._min = min_val
        self._max = max_val
        self._warn = warn_val
        self._clip = clip_val
        self._val: float | None = None
        self._unit = "LUFS" if "LUFS" in title else ("LU" if "LRA" in title else "dBTP")
        self.setMinimumHeight(46)
        if self._theme is not None:
            self._theme.theme_reloaded.connect(lambda _t: self.update())

    @property
    def display_text(self) -> str:
        if self._val is None:
            return "—"
        if self._unit == "LU":
            return f"{self._val:.1f} LU"
        return f"{self._val:+.1f} {self._unit}"

    def set_value(self, val: float | None) -> None:
        self._val = None if val is None else float(val)
        self.update()

    def clear(self) -> None:
        self.set_value(None)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        # 版面：左「標題」、右「大號等寬數值＋單位」，下方 3px 細量表（文字不壓在色塊上）
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        bar_h = 3
        text_h = h - bar_h - 4
        well = self._theme.color("well") if self._theme else self.palette().base().color()
        p.fillRect(0, h - bar_h, w, bar_h, well)
        if self._val is not None:
            norm = max(0.0, min(1.0, (self._val - self._min) / max(1e-6, self._max - self._min)))
            fill_w = int(w * norm)
            if self._val >= self._clip:
                col = self._theme.color("clip") if self._theme else self.palette().highlight().color()
            elif self._val >= self._warn:
                col = self._theme.color("warn") if self._theme else self.palette().highlight().color()
            elif self._unit == "LU":
                col = self._theme.color("num") if self._theme else self.palette().highlight().color()
            else:
                col = self._theme.color("ok") if self._theme else self.palette().highlight().color()
            if fill_w > 0:
                p.fillRect(0, h - bar_h, fill_w, bar_h, col)
        txt_col = self._theme.color("muted") if self._theme else self.palette().text().color()
        val_col = (
            self._theme.color("text")
            if self._val is not None and self._theme
            else (self._theme.color("muted") if self._theme else self.palette().text().color())
        )
        p.setPen(txt_col)
        p.drawText(0, 0, w, text_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._title.split()[0])
        unit_f = self._theme.font("mono", 11) if self._theme else QFont()
        val_f = self._theme.font("mono", 20) if self._theme else QFont()
        unit_w = QFontMetrics(unit_f).horizontalAdvance(self._unit) + 2
        p.setFont(unit_f)
        p.setPen(txt_col)
        p.drawText(w - unit_w, 0, unit_w, text_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self._unit)
        p.setFont(val_f)
        p.setPen(val_col)
        num = "—" if self._val is None else (f"{self._val:.1f}" if self._unit == "LU" else f"{self._val:+.1f}")
        p.drawText(0, 0, w - unit_w - 4, text_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, num)
        p.end()


class MasterMeterPanelWidget(QFrame):
    """右側母帶與響度分析面板（群組匯流排增益、母帶設定、三條真實量表、段落響度表）。"""

    group_gain_changed = Signal(str, float)
    master_mode_changed = Signal(str)
    tp_target_changed = Signal(float)
    section_clicked = Signal(float)

    def __init__(self, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MasterMeterPanel")
        self.setFixedWidth(300)
        self._theme = theme_manager
        self._suppress = False
        self.group_spins: dict[str, QDoubleSpinBox] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 12)
        lay.setSpacing(8)

        self.hdr_label = QLabel("母帶")
        self.hdr_label.setObjectName("SectionTitle")
        lay.addWidget(self.hdr_label)
        self._hdr_sep = None
        mm_lbl = QLabel("母帶模式")
        mm_lbl.setObjectName("MasterFieldLabel")
        self.master_mode_combo = QComboBox()
        self.master_mode_combo.setObjectName("MasterModeCombo")
        self.master_mode_combo.addItem("只調音量", "linear_gain")
        self.master_mode_combo.addItem("擋住過高的峰值", "tp_limiter")
        self.master_mode_combo.currentIndexChanged.connect(lambda _i: self._on_mode_changed(self.master_mode_combo.currentData()))

        tp_lbl = QLabel("真峰值上限")
        tp_lbl.setObjectName("MasterFieldLabel")
        self.tp_target_spin = QDoubleSpinBox()
        self.tp_target_spin.setObjectName("TpTargetSpin")
        self.tp_target_spin.setRange(-12.0, -1.5)
        self.tp_target_spin.setSingleStep(0.1)
        self.tp_target_spin.setDecimals(2)
        self.tp_target_spin.setSuffix(" dBTP")
        self.tp_target_spin.valueChanged.connect(self._on_tp_changed)

        mm_row = QHBoxLayout()
        mm_row.setSpacing(6)
        mm_row.addWidget(mm_lbl)
        mm_row.addWidget(self.master_mode_combo, 1)
        tp_row = QHBoxLayout()
        tp_row.setSpacing(6)
        tp_row.addWidget(tp_lbl)
        tp_row.addWidget(self.tp_target_spin, 1)

        self.lufs_bar = LufsBarWidget("整合響度 LUFS", -36.0, -6.0, -14.0, -9.0, theme_manager=self._theme)
        self.lufs_bar.setObjectName("LufsMeterBar")
        self.tp_bar = LufsBarWidget("真峰值 True Peak", -24.0, 0.0, -2.0, -0.5, theme_manager=self._theme)
        self.tp_bar.setObjectName("TruePeakMeterBar")
        self.lra_bar = LufsBarWidget("動態範圍 LRA", 0.0, 24.0, 18.0, 22.0, theme_manager=self._theme)
        self.lra_bar.setObjectName("LraMeterBar")
        lay.addWidget(self.lufs_bar)
        lay.addWidget(self.tp_bar)
        lay.addWidget(self.lra_bar)

        self.spectrum = SpectrumWidget(theme_manager)
        lay.addWidget(self.spectrum)

        self.status_badge = QLabel("")
        self.status_badge.setObjectName("StatusBadge")
        self.status_badge.setWordWrap(True)
        lay.addWidget(self.status_badge)

        grp_lbl = QLabel("群組音量")
        grp_lbl.setObjectName("SectionTitle")
        lay.addWidget(grp_lbl)
        self.group_grid = QGridLayout()  # 兩欄換行，群組多時不擠在一列
        self.group_grid.setHorizontalSpacing(6)
        self.group_grid.setVerticalSpacing(4)
        lay.addLayout(self.group_grid)
        lay.addLayout(mm_row)
        lay.addLayout(tp_row)

        sec_hdr = QLabel("每一段的響度（dB）")
        sec_hdr.setObjectName("SectionTitle")
        sec_hdr.setToolTip("段落響度與動態（點選跳轉試聽）")
        lay.addWidget(sec_hdr)
        self.sections_table = QTableWidget(0, 4)
        self.sections_table.setObjectName("SectionsTable")
        self.sections_table.setAlternatingRowColors(False)
        self.sections_table.setShowGrid(False)
        self.sections_table.setWordWrap(False)
        self.sections_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.sections_table.setHorizontalHeaderLabels(["段落", "時間", "RMS", "Peak"])
        hh = self.sections_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)  # 段落名稱吃剩餘寬度
        for col in (1, 2, 3):  # 時間與數值欄依內容寬度，不截斷
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.sections_table.verticalHeader().setVisible(False)
        self.sections_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.sections_table.cellClicked.connect(self._on_section_row_clicked)
        lay.addWidget(self.sections_table, 1)

    def _on_mode_changed(self, mode: str) -> None:
        if not self._suppress:
            self.master_mode_changed.emit(mode)

    def _on_tp_changed(self, val: float) -> None:
        if not self._suppress:
            self.tp_target_changed.emit(val)

    def _on_group_changed(self, gname: str, val: float) -> None:
        if not self._suppress:
            self.group_gain_changed.emit(gname, val)

    def _on_section_row_clicked(self, row: int, _col: int) -> None:
        item = self.sections_table.item(row, 0)
        if item is not None:
            start_s = item.data(Qt.ItemDataRole.UserRole)
            if start_s is not None:
                self.section_clicked.emit(float(start_s))

    def clear_meters(self) -> None:
        self.lufs_bar.clear()
        self.tp_bar.clear()
        self.lra_bar.clear()
        self.sections_table.setRowCount(0)

    def sync_from_recipe(self, recipe: dict[str, Any], version: int = 0) -> None:
        self._suppress = True
        try:
            g_gains = recipe.get("mix", {}).get("group_gains_db", {})
            if set(g_gains.keys()) != set(self.group_spins.keys()):
                while self.group_grid.count():
                    it = self.group_grid.takeAt(0)
                    if it.widget() is not None:
                        it.widget().deleteLater()
                    elif it.layout() is not None:
                        sub = it.layout()
                        while sub.count():
                            si = sub.takeAt(0)
                            if si.widget() is not None:
                                si.widget().deleteLater()
                self.group_spins.clear()
                for gi, (gname, gval) in enumerate(g_gains.items()):
                    col = QVBoxLayout()
                    col.setSpacing(2)
                    lbl = QLabel(GROUP_NAMES.get(str(gname).lower(), str(gname)))
                    lbl.setObjectName("GroupGainLabel")
                    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    sp = configure_compact_spin(QDoubleSpinBox(), -24.0, 24.0, 0.5, 1, " dB")
                    sp.setObjectName(f"GroupSpin_{gname}")
                    sp.setValue(float(gval))
                    sp.valueChanged.connect(lambda val, g=gname: self._on_group_changed(g, val))
                    self.group_spins[gname] = sp
                    col.addWidget(lbl)
                    col.addWidget(sp)
                    self.group_grid.addLayout(col, gi // 2, gi % 2)
            else:
                for gname, gval in g_gains.items():
                    self.group_spins[gname].setValue(float(gval))

            m_cfg = recipe.get("master", {})
            mode = str(m_cfg.get("mode", "linear_gain"))
            idx = self.master_mode_combo.findData(mode)
            if idx >= 0:
                self.master_mode_combo.setCurrentIndex(idx)
            self.tp_target_spin.setValue(float(m_cfg.get("tp_target_dbtp", -1.6)))
            self.status_badge.setText(
                f"第 {version} 版　{len(recipe.get('tracks', []))} 軌"
            )
        finally:
            self._suppress = False

    def populate_sections(self, secs: list[dict[str, Any]]) -> None:
        self.sections_table.setRowCount(len(secs))
        for i, sec in enumerate(secs):
            name = str(sec.get("段落", sec.get("name", f"S{i+1}")))
            start_s = float(sec.get("start_s", 0.0))
            span_full = str(sec.get("時間", f"{start_s:.0f}s"))
            span = _compact_span(span_full)
            rms_v = sec.get("RMS_dB", sec.get("rms_dbfs", -120.0))
            pk_v = sec.get("Peak_dB", sec.get("peak_dbfs", rms_v))
            rms = f"{float(rms_v):.1f}"
            pk = f"{float(pk_v):.1f}"
            for col_idx, cell_txt in enumerate((name, span, rms, pk)):
                item = QTableWidgetItem(cell_txt)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, start_s)
                    item.setToolTip(f"{name}　{span_full}")
                elif col_idx == 1:
                    item.setToolTip(span_full)
                self.sections_table.setItem(i, col_idx, item)


def _compact_span(span: str) -> str:
    """把「0:21.82–1:03.56」縮成「0:21–1:03」給表格顯示；完整時間放在提示文字。"""
    import re

    return re.sub(r"(\d+:\d{2})\.\d+", r"\1", span)
