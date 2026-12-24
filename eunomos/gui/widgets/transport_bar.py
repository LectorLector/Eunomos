"""走帶列（TransportBarWidget）：播放、錄音、整首波形、時間與音量；以及左側圖示欄、標題列與資訊列。

打開專案、匯入 WAV、擷取預設與段落書籤收在左上角的專案選單。
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from eunomos.gui.theme import repolish
from eunomos.gui.widgets.icons import IconButton, draw_mark
from eunomos.gui.widgets.mixer_panel import StereoMeterWidget
from eunomos.gui.widgets.segments import SegmentsWidget
from eunomos.gui.widgets.track_style import mark_cells
from eunomos.gui.widgets.wave_overview import WaveOverview


def tapped_bpm(taps: list[float]) -> float | None:
    """按下的時間點換成速度。取中間值，偶爾按歪一下不影響。"""
    gaps = sorted(b - a for a, b in zip(taps, taps[1:]))
    if not gaps or gaps[len(gaps) // 2] <= 0:
        return None
    return round(min(300.0, max(20.0, 60 / gaps[len(gaps) // 2])))


class _MenuPopup(QFrame):
    """專案選單：真正的 QPushButton／QComboBox 放在彈出框裡。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("TopBarMenuPopup")
        self.setFrameShape(QFrame.Shape.NoFrame)


class _Say:
    """替選單項目記住要送出的內容。"""

    def __init__(self, signal, value) -> None:
        self._signal, self._value = signal, value

    def emit(self) -> None:
        self._signal.emit(self._value)


class _ElidedLabel(QLabel):
    """文字太長時自動以「…」截短（完整文字放提示），顯示的文字永遠放得下。"""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        self.set_full_text(text)

    def setText(self, text: str) -> None:  # type: ignore[override]
        self.set_full_text(text)

    def set_full_text(self, text: str) -> None:
        self._full = str(text)
        self._apply()

    def _apply(self) -> None:
        width = max(20, self.maximumWidth() if self.maximumWidth() < 100000 else 220) - 4
        shown = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, width)
        super().setText(shown)
        self.setToolTip(self._full if shown != self._full else "")

    def event(self, e) -> bool:  # type: ignore[override]
        r = super().event(e)
        if e.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.Polish):
            self._apply()
        return r


def _stat(caption: str, value: str, name: str, tip: str = "") -> tuple[QWidget, QLabel]:
    w = QWidget()
    w.setObjectName(f"{name}Block")
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(8)
    cap = QLabel(caption)
    cap.setObjectName("StatCaption")
    val = _Value(value)
    if tip:
        val.setToolTip(tip)
        val.setCursor(Qt.CursorShape.PointingHandCursor)
    val.setObjectName(name)
    val.setProperty("role", "stat_value")
    lay.addWidget(cap)
    lay.addWidget(val)
    return w, val


class _Value(QLabel):
    """可以點的數值。"""

    clicked = Signal()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self.isEnabled() and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


def _vline() -> QFrame:
    sep = QFrame()
    sep.setObjectName("TopBarSeparator")
    sep.setFixedSize(1, 16)
    return sep


class TransportBarWidget(QFrame):
    """走帶列。同時擁有左側圖示欄 `rail`、標題列 `header` 與資訊列 `info`，由主視窗放到各自的位置。"""

    play_clicked = Signal()
    pause_clicked = Signal()
    stop_clicked = Signal()
    seek_released = Signal(int)
    ab_toggled = Signal(bool)
    bookmark_selected = Signal(int)
    load_clicked = Signal()
    import_wav_clicked = Signal()
    preset_clicked = Signal()
    wizard_clicked = Signal()
    theme_toggle_clicked = Signal()
    command_requested = Signal(str)  # U5：節拍器／預備拍／輸出（每個按鍵＝一條指令）
    new_clicked = Signal()
    save_clicked = Signal()
    record_clicked = Signal()
    loop_toggled = Signal(bool)
    rec_menu_requested = Signal()
    view_chosen = Signal(str)  # arrange／roll／steps／mix
    hum_clicked = Signal()
    history_clicked = Signal()
    volume_changed = Signal(float)
    midi_clicked = Signal(bool)  # True＝開成新專案，False＝加進目前的專案
    export_dialog_clicked = Signal()
    tempo_tapped = Signal(float)
    value_clicked = Signal(str)  # tempo／key／timesig
    save_as_clicked = Signal()
    idea_clicked = Signal()
    rename_clicked = Signal()
    guide_clicked = Signal()
    remix_clicked = Signal()

    def __init__(self, parent: QWidget | None = None, theme_manager=None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setFixedHeight(92)
        self._theme = theme_manager
        self._build_rail(theme_manager)
        self._build_header(theme_manager)
        self._build_info()
        self._build_transport(theme_manager)
        self._build_menu()
        for w in (self, self.header, self.info, self.rail):
            mark_cells(w)

    # ── 左側圖示欄 ─────────────────────────────────────────────────────
    def _build_rail(self, theme) -> None:
        self.rail = QFrame()
        self.rail.setObjectName("Rail")
        self.rail.setFixedWidth(56)
        lay = QVBoxLayout(self.rail)
        lay.setContentsMargins(5, 12, 5, 12)
        lay.setSpacing(0)
        self.wordmark = QLabel()
        self.wordmark.setObjectName("Wordmark")
        self.wordmark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.wordmark.setFixedHeight(36)
        self.wordmark.setAccessibleName("Eunomos")
        lay.addWidget(self.wordmark)
        lay.addSpacing(8)

        def rail(icon: str, tip: str, name: str) -> IconButton:
            b = IconButton(icon, tip, theme, role="rail", size=33)
            b.setObjectName(name)
            return b

        self.menu_btn = rail("menu", "專案：開新的、打開、匯入", "TopBarMenuBtn")
        self.menu_btn.clicked.connect(self._open_menu)
        self.history_btn = rail("history", "復原歷史（Ctrl+Shift+H）", "HistoryBtn")
        self.history_btn.clicked.connect(self.history_clicked.emit)
        self.theme_btn = rail("theme", "切換深淺", "ThemeToggleBtn")
        self.theme_btn.clicked.connect(self.theme_toggle_clicked.emit)
        self.settings_btn = rail("gear", "設定", "SettingsBtn")
        self.settings_btn.clicked.connect(self.wizard_clicked.emit)
        for b in (self.menu_btn, self.history_btn):
            lay.addWidget(b)
        lay.addStretch(1)
        lay.addWidget(self.theme_btn)
        lay.addWidget(self.settings_btn)
        self._paint_mark()
        if theme is not None:
            theme.theme_reloaded.connect(lambda _t=None: self._paint_mark())

    def _paint_mark(self) -> None:
        t = self._theme
        self.wordmark.setPixmap(draw_mark(t.color("text").name(), t.color("key").name(), "#c98a6e") if t else draw_mark("#2e2723", "#b06b70", "#c98a6e"))

    # ── 標題列 ─────────────────────────────────────────────────────────
    def _build_header(self, theme) -> None:
        self.header = QFrame()
        self.header.setObjectName("HeaderBar")
        self.header.setFixedHeight(56)
        lay = QHBoxLayout(self.header)
        lay.setContentsMargins(24, 0, 18, 0)
        lay.setSpacing(4)
        self.project_badge = _ElidedLabel("還沒有打開專案")
        self.project_badge.setObjectName("ProjectBadge")
        self.project_badge.setMaximumWidth(300)
        lay.addWidget(self.project_badge)
        lay.addStretch(1)
        self.views = SegmentsWidget([("arrange", "編曲"), ("roll", "捲簾"), ("steps", "鼓格"), ("mix", "混音")])
        self.views.chosen.connect(self.view_chosen.emit)
        lay.addWidget(self.views)
        lay.addSpacing(4)
        self.undo_btn = IconButton("undo", "復原（Ctrl+Z）", theme, text="復原")
        self.undo_btn.setObjectName("HeaderUndoBtn")
        self.undo_btn.setFixedHeight(46)
        self.undo_btn.clicked.connect(lambda: self.command_requested.emit("undo"))
        lay.addWidget(self.undo_btn)
        self.export_btn = IconButton("export", "輸出成檔案", theme, text="輸出", color="on_key", role="primary")
        self.export_btn.setObjectName("ExportBtn")
        self.export_btn.setFixedHeight(46)
        self.export_menu = QMenu(self)
        self.export_menu.setObjectName("ExportMenu")
        for label, cmd in (("試聽 MP3", "export review"), ("母帶 WAV", "export master"), ("母帶 FLAC", "export flac"),
                           ("分軌 WAV", "export stems"), ("MIDI", "export midi")):
            self.export_menu.addAction(label, lambda c=cmd: self.command_requested.emit(c))
        self.export_menu.addSeparator()
        self.export_menu.addAction("自己選格式和範圍…", self.export_dialog_clicked.emit)
        self.export_btn.clicked.connect(
            lambda: self.export_menu.popup(self.export_btn.mapToGlobal(self.export_btn.rect().bottomLeft()))
        )
        lay.addWidget(self.export_btn)

    # ── 資訊列 ─────────────────────────────────────────────────────────
    def _build_info(self) -> None:
        self.info = QFrame()
        self.info.setObjectName("InfoStrip")
        self.info.setFixedHeight(40)
        lay = QHBoxLayout(self.info)
        lay.setContentsMargins(24, 0, 18, 0)
        lay.setSpacing(14)
        bpm_w, self.bpm_value = _stat("速度", "—", "BpmValue", "按一下，改整首歌的速度")
        key_w, self.key_value = _stat("調性", "—", "KeyValue", "按一下，換一個調")
        sig_w, self.sig_value = _stat("拍號", "4/4", "SigValue", "按一下，改拍號")
        lufs_w, self.lufs_value = _stat("響度", "—", "LufsValue")
        tp_w, self.tp_value = _stat("真峰值", "—", "TpValue")
        for val, what in ((self.bpm_value, "tempo"), (self.key_value, "key"), (self.sig_value, "timesig")):
            val.clicked.connect(lambda w=what: self.value_clicked.emit(w))
        self.tap_btn = QPushButton("打拍子")
        self.tap_btn.setObjectName("TapTempoBtn")
        self.tap_btn.setProperty("role", "compact")
        self.tap_btn.setToolTip("跟著心裡的速度按四下以上，停下來就會套用")
        self.tap_btn.clicked.connect(self._tap)
        bpm_w.layout().addWidget(self.tap_btn)
        self._taps: list[float] = []
        self._tap_timer = QTimer(self)
        self._tap_timer.setSingleShot(True)
        self._tap_timer.setInterval(1600)
        self._tap_timer.timeout.connect(self._tap_done)
        for i, w in enumerate((bpm_w, key_w, sig_w, lufs_w, tp_w)):
            if i:
                lay.addWidget(_vline())
            lay.addWidget(w)
        lay.addStretch(1)
        self.state_pill = QLabel("空狀態")
        self.state_pill.setObjectName("StatePill")
        self.state_pill.setProperty("state", "empty")
        lay.addWidget(self.state_pill)

    def _tap(self) -> None:
        self._taps.append(time.monotonic())
        bpm = tapped_bpm(self._taps)
        self.tap_btn.setText(f"{bpm:.0f}" if bpm else "再按")
        self._tap_timer.start()

    def _tap_done(self) -> None:
        bpm = tapped_bpm(self._taps) if len(self._taps) >= 4 else None
        self._taps = []
        self.tap_btn.setText("打拍子")
        if bpm:
            self.tempo_tapped.emit(bpm)

    # ── 走帶 ───────────────────────────────────────────────────────────
    def _build_transport(self, theme) -> None:
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 0, 24, 0)
        lay.setSpacing(2)

        def small(icon: str, tip: str, name: str, color: str = "text2") -> IconButton:
            b = IconButton(icon, tip, theme, color=color)
            b.setObjectName(name)
            return b

        self.stop_btn = small("start", "停止並回到開頭", "StopBtn")
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        self.play_btn = IconButton("play", "播放／暫停", theme, size=42, color="on_key", role="primary", icon=20)
        self.play_btn.setObjectName("PlayBtn")
        self.play_btn.setProperty("playing", False)
        self.play_btn.clicked.connect(self.play_clicked.emit)
        self.pause_btn = QPushButton("暫停")
        self.pause_btn.setObjectName("PauseBtn")
        self.pause_btn.clicked.connect(self.pause_clicked.emit)
        self.pause_btn.setVisible(False)  # 播放鍵兼任暫停；保留元件供相容
        self.rec_btn = small("record", "錄音／停止錄音（R）", "RecBtn", "key")
        self.rec_btn.setProperty("recording", False)
        self.rec_btn.setEnabled(False)
        self.rec_btn.clicked.connect(lambda _on=False: self.record_clicked.emit())
        self.loop_btn = small("loop", "循環播放（只影響即時播放）；沒有循環範圍時自動取目前的 4 小節", "LoopBtn")
        self.loop_btn.setCheckable(True)
        self.loop_btn.setEnabled(False)
        self.loop_btn.clicked.connect(lambda on: self.loop_toggled.emit(on))
        self.metro_btn = small("metro", "節拍器：播放時的節拍聲（metro on|off）；不會進輸出檔", "MetroBtn")
        self.metro_btn.setCheckable(True)
        self.metro_btn.clicked.connect(lambda on: self.command_requested.emit(f"metro {'on' if on else 'off'}"))
        self._countin = 0
        for b in (self.stop_btn, self.play_btn, self.rec_btn, self.loop_btn, self.metro_btn):
            lay.addWidget(b)
        lay.addSpacing(8)
        self.bar_value = QLabel("1.1.0")
        self.bar_value.setObjectName("BarValue")
        self.bar_value.setToolTip("小節．拍．格")
        self.bar_value.setMinimumWidth(78)
        lay.addWidget(self.bar_value)

        # 錄音中才顯示：輸入電平＋錄音時間
        self.rec_info = QWidget()
        rl = QHBoxLayout(self.rec_info)
        rl.setContentsMargins(4, 0, 10, 0)
        rl.setSpacing(6)
        self.input_meter = StereoMeterWidget(theme, bar_w=5, gap=2)
        self.input_meter.setObjectName("InputMeter")
        self.input_meter.setMinimumHeight(0)
        self.input_meter.setFixedHeight(32)
        self.input_meter.setToolTip("輸入電平")
        self.rec_time = QLabel("00:00.0")
        self.rec_time.setObjectName("RecTimeLabel")
        rl.addWidget(self.input_meter)
        rl.addWidget(self.rec_time)
        self.rec_info.setVisible(False)
        lay.addWidget(self.rec_info)

        self.seek_slider = WaveOverview(theme)
        self.seek_slider.setObjectName("SeekSlider")
        self.seek_slider.sliderReleased.connect(lambda: self.seek_released.emit(self.seek_slider.value()))
        lay.addWidget(self.seek_slider, 1)
        lay.addSpacing(14)
        self.time_label = QLabel("00:00.00")
        self.time_label.setObjectName("TimeLabel")
        self.total_label = QLabel("/ 00:00.00")
        self.total_label.setObjectName("TotalTimeLabel")
        self.time_label.setMinimumWidth(76)
        self.total_label.setMinimumWidth(94)
        lay.addWidget(self.time_label)
        lay.addWidget(self.total_label)
        lay.addSpacing(6)
        self.ab_btn = QPushButton("A（即時混音）")
        self.ab_btn.setObjectName("AbToggleBtn")
        self.ab_btn.setProperty("role", "ab_toggle")
        self.ab_btn.setProperty("abMode", "A")
        self.ab_btn.setCheckable(True)
        self.ab_btn.toggled.connect(self.ab_toggled.emit)
        lay.addWidget(self.ab_btn)
        cap = QLabel("音量")
        cap.setObjectName("StatCaption")
        lay.addSpacing(10)
        lay.addWidget(cap)
        lay.addSpacing(6)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setObjectName("VolumeSlider")
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedHeight(30)
        self.volume_slider.setToolTip("監聽音量，不影響輸出的檔案")
        self.volume_slider.valueChanged.connect(lambda v: self.volume_changed.emit(v / 100))
        lay.addWidget(self.volume_slider)

    # ── 專案選單（保留原 objectName 與屬性） ───────────────────────────
    def _build_menu(self) -> None:
        self._menu = _MenuPopup(self)
        ml = QVBoxLayout(self._menu)
        ml.setContentsMargins(6, 6, 6, 6)
        ml.setSpacing(1)

        def item(text: str, name: str, signal) -> QPushButton:
            b = QPushButton(text)
            b.setObjectName(name)
            b.setProperty("role", "menu_item")
            b.clicked.connect(lambda _c=False: signal.emit())
            b.clicked.connect(self._menu.hide)
            ml.addWidget(b)
            return b

        self.new_btn = item("新專案…", "NewProjectBtn", self.new_clicked)
        self.guide_btn = item("一步一步做一首…", "GuideMenuBtn", self.guide_clicked)
        self.save_btn = item("儲存（Ctrl+S）", "SaveProjectBtn", self.save_clicked)
        self.save_as_btn = item("另存新檔…", "SaveAsBtn", self.save_as_clicked)
        self.rename_btn = item("改歌名…", "RenameBtn", self.rename_clicked)
        self.load_btn = item("打開專案…", "LoadProjectBtn", self.load_clicked)
        self.open_idea_btn = item("打開想法…", "OpenIdeaBtn", self.idea_clicked)
        self.open_midi_btn = item("打開 MIDI 檔…", "OpenMidiBtn", _Say(self.midi_clicked, True))
        self.add_midi_btn = item("加入 MIDI 檔…", "AddMidiBtn", _Say(self.midi_clicked, False))
        self.import_wav_btn = item("匯入錄音…", "ImportWavBtn", self.import_wav_clicked)
        self.quick_remix_btn = item("只重做混音", "QuickRemixBtn", self.remix_clicked)
        self.quick_remix_btn.setToolTip("每一軌的聲音不變，只照現在的音量和效果重新混一次，比「產生聲音」快")
        self.preset_btn = item("擷取預設…", "CapturePresetBtn", self.preset_clicked)
        self.rec_settings_btn = item("錄音設定…", "RecSettingsBtn", self.rec_menu_requested)
        self.wizard_btn = item("設定…", "AssetWizardBtn", self.wizard_clicked)
        self.countin_btn = QPushButton("預備拍：0 小節")
        self.countin_btn.setObjectName("CountInBtn")
        self.countin_btn.setProperty("role", "menu_item")
        self.countin_btn.setToolTip("播放前預備小節數（countin 0|1|2）")
        self.countin_btn.clicked.connect(lambda: self.command_requested.emit(f"countin {(self._countin + 1) % 3}"))
        ml.addWidget(self.countin_btn)
        bm_lbl = QLabel("跳到段落")
        bm_lbl.setObjectName("StatCaption")
        bm_lbl.setContentsMargins(12, 6, 0, 2)
        ml.addWidget(bm_lbl)
        self.bookmark_combo = QComboBox()
        self.bookmark_combo.setObjectName("BookmarkCombo")
        self.bookmark_combo.setMinimumWidth(180)
        self.bookmark_combo.currentIndexChanged.connect(self.bookmark_selected.emit)
        ml.addWidget(self.bookmark_combo)
        self._menu.setMinimumWidth(200)

    # ── 選單 ───────────────────────────────────────────────────────────
    def _open_menu(self) -> None:
        self._menu.adjustSize()
        self._menu.move(self.menu_btn.mapToGlobal(self.menu_btn.rect().topRight()))
        self._menu.show()

    def set_open(self, on: bool) -> None:
        """還沒有打開專案的時候，用不到的工具先收起來。"""
        for w in (self, self.info, self.views, self.undo_btn, self.export_btn, self.history_btn):
            w.setVisible(on)

    # ── 顯示更新 ───────────────────────────────────────────────────────
    @staticmethod
    def format_timecode(sec: float) -> str:
        sec = max(0.0, float(sec))
        cs = int(round(sec * 100))
        return f"{cs // 6000:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"

    def set_timecode(self, pos_s: float, dur_s: float) -> None:
        self.time_label.setText(self.format_timecode(pos_s))
        self.total_label.setText(f"/ {self.format_timecode(dur_s)}")

    def set_position_info(self, bar: int, beat: int, tick: int, bpm: float) -> None:
        self.bar_value.setText(f"{bar}.{beat}.{tick}")
        self.bpm_value.setText(f"{bpm:.1f}")

    def set_time_signature(self, sig: str) -> None:
        self.sig_value.setText(sig)

    def set_playing(self, playing: bool) -> None:
        self.play_btn.set_icon("pause" if playing else "play")
        if bool(self.play_btn.property("playing")) != playing:
            self.play_btn.setProperty("playing", playing)
            repolish(self.play_btn)

    def set_recording(self, recording: bool, elapsed_s: float = 0.0, peak_db: float = -120.0) -> None:
        if bool(self.rec_btn.property("recording")) != recording:
            self.rec_btn.setProperty("recording", recording)
            repolish(self.rec_btn)
            self.rec_btn.set_icon("stop" if recording else "record")
            self.rec_info.setVisible(recording)
            if not recording:
                self.input_meter.reset()
        if recording:
            self.rec_time.setText(f"{int(elapsed_s) // 60:02d}:{elapsed_s % 60:04.1f}")
            self.input_meter.set_levels(peak_db, peak_db)

    def set_metronome(self, on: bool, countin: int) -> None:
        self._countin = int(countin)
        self.metro_btn.setChecked(bool(on))
        self.countin_btn.setText(f"預備拍：{self._countin} 小節")

    def set_theme_label(self, mode: str) -> None:
        self.theme_btn.setToolTip(f"現在是{'淺色' if mode == 'light' else '深色'}，按一下切換（Ctrl+Shift+L）")

    def set_key(self, text: str) -> None:
        self.key_value.setText(text or "—")

    def set_loudness(self, lufs: float | None, peak: float | None) -> None:
        self.lufs_value.setText("—" if lufs is None or lufs < -100 else f"{lufs:.1f} LUFS")
        self.tp_value.setText("—" if peak is None or peak < -100 else f"{peak:.1f} dBTP")

    def set_state_pill(self, state: str, text: str, tooltip: str = "") -> None:
        self.state_pill.setText(text)
        self.state_pill.setToolTip(tooltip)
        self.state_pill.setProperty("state", state)
        repolish(self.state_pill)

    def set_ab_mode_display(self, mode: str) -> None:
        m = mode.upper()
        self.ab_btn.setText("B（參考）" if m == "B" else "A（即時混音）")
        self.ab_btn.setProperty("abMode", m)
        repolish(self.ab_btn)
