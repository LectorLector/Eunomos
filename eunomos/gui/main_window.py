"""Eunomos 桌面工作站主視窗（P4 r6：模組化佈局＋可替換設計 Token／QSS＋唯讀編曲與鋼琴捲簾）。

架構原則：
- 佈局與邏輯分離：主視窗僅負責組合獨立元件（TransportBarWidget、MixerPanelWidget、
  ArrangementViewWidget、MasterMeterPanelWidget、ChatPanel（對話與指令）、PianoRollDialog、HumDialog）
  並協調 ConsoleSession、RealtimeMixerEngine、CommandWorker 與 ThemeManager。
- 介面可替換：所有顏色、字體、圓角與狀態樣式集中於 `eunomos/gui/theme/tokens.json` 與
  `default.qss`，程式碼內零寫死色碼，支援 `theme reload` 熱重載。
- 使用者可預期錯誤（缺配方、格式錯、語法錯）一律記於指令臺與狀態列，絕不觸發未捕捉崩潰視窗。
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QAbstractButton,
    QAbstractSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from eunomos import speak
from eunomos.ai.plan import MODE_NAMES
from eunomos.assets.config import (
    ensure_shared_presets_dir,
    get_assets_config_path,
    load_assets_config,
    record_recent_project,
)
from eunomos.console import CommandResult, CommandSyntaxError, ConsoleExecutionError, ConsoleSession
from eunomos.gui.settings_dialog import SettingsDialog
from eunomos.gui.preset_dialog import PresetCaptureDialog
from eunomos.gui.realtime_mixer import (
    AudioBackend,
    NullAudioBackend,
    RealtimeMixerEngine,
    SoundDeviceBackend,
    discover_reference_audio,
)
from eunomos.console.project_commands import list_templates
from eunomos.console.record_commands import CHANNEL_MODES, rec_settings
from eunomos.console.parser import quote
from eunomos.engine.metronome import render_clicks
from eunomos.engine.midi_edit import NOTE_NAMES
from eunomos.engine.midi_in import input_names as midi_input_names
from eunomos.engine import plugin_scan
from eunomos.engine.recorder import AudioInput, input_device_names
from eunomos.files import safe_name
from eunomos.gui.record_controller import RecordController
from eunomos.gui.speak_qt import use_english
from eunomos.gui.words import use_chinese_words
from eunomos.gui.theme import ThemeManager, repolish
from eunomos.gui.widgets import fx_dialogs
from eunomos.gui.widgets.keys import SR as KEY_SR, KeySound
from eunomos.gui.widgets.arrangement_view import AUDIO_EXTS, AUDIO_FILTER
from eunomos.gui.widgets.chat_panel import ChatPanel
from eunomos.gui.widgets.flow_cards import AUTO, WRITE
from eunomos.gui.widgets.guide_dialog import GuideDialog
from eunomos.gui.widgets.hum_dialog import HumDialog
from eunomos.gui.widgets.mixer_panel import short_term_lufs
from eunomos.gui.widgets.wave_overview import wave_peaks
from eunomos.gui.widgets import (
    ArrangementViewWidget,
    LufsBarWidget,
    MasterMeterPanelWidget,
    MixerPanelWidget,
    PeakBarWidget,
    PianoRollDialog,
    TrackStripWidget,
    TransportBarWidget,
)
from eunomos.recipe.validator import RecipeValidationError

__all__ = [
    "EunomosMainWindow",
    "CommandWorker",
    "LufsBarWidget",
    "PeakBarWidget",
    "TrackStripWidget",
]


def _load_wav_stereo(wav_path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


_LONG_COMMAND_VERBS = frozenset({"run", "remix", "render", "balance", "tone", "export", "check", "song", "hum", "ai", "plugins"})


#: 做完之後，即時播放要換成新的聲音
_NEW_SOUND = frozenset({"run", "remix", "render", "balance", "tone"})


START = "在右邊打字，或選一種方式開始。"
ASK = "今天想寫什麼歌？"
NO_SOUND = "還沒有聲音。先讓樂器把音符演奏一遍，就可以播放和調整混音。"
NO_NOTES = "段落排好了，還沒有音符。按「寫成歌」就開始寫。"


def _opens_project(r: Any) -> bool:
    return r.op in ("load", "new", "song", "midi") and bool((r.data or {}).get("recipe_path"))


def _flat(results: list[Any]) -> list[Any]:
    """`ai` 一句話會連帶執行好幾條指令，把它們的結果攤平。"""
    return [x for r in results for x in (*((r.data or {}).get("then") or []), r)]


def _only_plays(script: str) -> bool:
    """只把音符演奏成聲音，不會改歌的內容。"""
    return all(line.split()[0].lower() in ("render", "run", "remix", "check", "export") for line in script.splitlines() if line.strip())


def _is_long_command_script(script: str) -> bool:
    for raw in script.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        verb = line.split()[0].lower()
        if verb in _LONG_COMMAND_VERBS or re.match(r"(?i)(clip\s+(tune|tuneskip|notes|pitch|stretch)|track\s+bounce)\b", line):
            return True  # 修音與伸縮要算好幾秒，放背景跑
    return False


class ScriptProgress:
    """一份指令從頭到尾只有一條進度：照每一行大概要多久分配，只會往前，不會倒退。"""

    COST = {"auto": 20, "tune": 10, "arrange": 10, "write": 60, "mine": 12, "pick": 12, "run": 14, "balance": 5}

    def __init__(self, script: str) -> None:
        rows = [x.split() for x in script.splitlines() if x.strip() and not x.strip().startswith("#")]
        self.ops = [r[0].lower() for r in rows]
        cost = [self.COST.get(r[1].lower() if op == "song" and len(r) > 1 else op, 1) for op, r in zip(self.ops, rows)]
        total = sum(cost) or 1
        self.spans = [(100 * sum(cost[:k]) / total, 100 * sum(cost[: k + 1]) / total) for k in range(len(cost))] or [(0.0, 100.0)]
        self.shown, self.last = 0.0, 0.0
        self.line(0)

    def line(self, k: int) -> None:
        k = min(k, len(self.spans) - 1)
        self.base, self.end = max(self.shown, self.spans[k][0]), self.spans[k][1]
        self.last = 0.0
        self.room = 0.7 if self.ops[k : k + 1] == ["ai"] else 1.0  # 一句話後面可能還跟著別的工作，先不要走到底

    def at(self, pct: float) -> int:
        """這一行自己說做到幾成（0 到 100）。"""
        if pct < self.last:  # 同一行裡換了一件工作：從現在的位置接著走
            self.base = self.shown
        self.last = pct
        self.shown = max(self.shown, self.base + (self.end - self.base) * pct / 100 * self.room)
        return round(self.shown)


class CommandWorker(QThread):
    """背景執行長時間指令（run / remix / export / check）並同步在背景準備即時混音層。"""

    progress_changed = Signal(int, int, str)  # current, total, status_text
    finished_with_results = Signal(list, str, bool, str)  # results, err, realtime_loaded, realtime_err

    def __init__(
        self,
        session: ConsoleSession,
        script: str,
        realtime_engine: RealtimeMixerEngine | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.script = script
        self.realtime_engine = realtime_engine
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        prev_cb = self.session.progress_cb
        prev_stage_cb = getattr(self.session, "stage_progress_cb", None)
        prev_cancel = self.session.cancel_event

        track = ScriptProgress(self.script)

        def _stage_cb(stage: str, cur: int, total: int, message: str) -> None:
            if not total:  # 說不出做到幾成的事
                self.progress_changed.emit(0, 0, message)
                return
            denom = max(1, int(total))
            frac = max(0.0, min(1.0, float(cur) / float(denom)))
            if stage == "stems":
                pct = max(1, min(60, int(round(60.0 * frac))))
                self.progress_changed.emit(track.at(pct), 100, f"[1/3 分軌渲染] 第 {cur} / {total} 軌 · {message}")
            elif stage == "mix":
                pct = 60 + max(1, min(25, int(round(25.0 * frac))))
                self.progress_changed.emit(track.at(pct), 100, f"[2/3 混音與殘響] {message}")
            else:
                pct = max(1, min(100, int(round(100.0 * frac))))
                self.progress_changed.emit(track.at(pct), 100, message)

        self.session.stage_progress_cb = _stage_cb
        self.session.line_cb = track.line
        self.session.cancel_event = self.cancel_event
        self.session.hold_edit_events()
        try:
            results = self.session.execute_script(self.script)
            realtime_loaded = False
            realtime_err = ""
            rendered_now = any(r.ok and r.op in _NEW_SOUND for r in _flat(results))
            if (
                rendered_now
                and self.realtime_engine is not None
                and self.session.recipe is not None
                and self.session._stem_state is not None
            ):
                self.progress_changed.emit(track.at(88), 100, "[3/3 準備即時播放] 正在背景準備即時混音層（每軌殘響分軌）…")
                try:
                    stems = self.session._stem_state["stems"]
                    scalar = 1.0
                    if self.session._last_mix_result and "master_info" in self.session._last_mix_result:
                        scalar = float(
                            self.session._last_mix_result["master_info"].get("linear_gain_scalar", 1.0)
                        )
                    self.realtime_engine.load_project_stems(
                        stems=stems,
                        recipe=self.session.recipe,
                        reverb_host=self.session._reverb_host,
                        master_gain_scalar=scalar,
                        fx_ctx=self.session._fx_context(),
                    )
                    realtime_loaded = True
                    self.progress_changed.emit(100, 100, "[3/3 準備即時播放] 即時混音層已就緒")
                except Exception as rt_exc:
                    realtime_err = f"{type(rt_exc).__name__}: {rt_exc}"
            self.finished_with_results.emit(results, "", realtime_loaded, realtime_err)
        except Exception as exc:
            self.finished_with_results.emit([], str(exc), False, "")
        finally:
            self.session.progress_cb = prev_cb
            self.session.stage_progress_cb = prev_stage_cb
            self.session.line_cb = None
            self.session.cancel_event = prev_cancel


class _LiveBankWorker(QThread):
    """背景準備試彈用的單音。"""

    done = Signal(str, object, str)  # 軌 id, (bank, 是否單發) 或 None, 錯誤訊息

    def __init__(self, session: ConsoleSession, track: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session, self.track = session, track

    def run(self) -> None:
        try:
            self.done.emit(self.track, self.session.live_bank(self.track), "")
        except Exception as exc:
            self.done.emit(self.track, None, str(exc))


#: 錄音中不能執行的指令（會換掉專案、分軌或循環範圍，錄音就對不齊）
_BLOCKED_WHILE_RECORDING = frozenset({"load", "new", "undo", "redo", "run", "remix", "render", "export", "check", "loop", "tempo", "bars", "midi",
                                       "import_wav"})


def _blocked_verb(script: str) -> str:
    for line in script.splitlines():
        toks = line.split()
        if toks and toks[0].lower() in _BLOCKED_WHILE_RECORDING:
            return toks[0]
    return ""


class _WorkspaceTabsShim(QObject):
    """相容 `win.workspace_tabs`：舊版以分頁切換混音台／編曲視圖，現在兩者同時顯示，切換無實際作用。"""

    def __init__(self, widgets: list[QWidget], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._widgets = widgets
        self._index = 0

    def count(self) -> int:
        return len(self._widgets)

    def widget(self, index: int) -> QWidget | None:
        return self._widgets[index] if 0 <= index < len(self._widgets) else None

    def currentIndex(self) -> int:
        return self._index

    def currentWidget(self) -> QWidget | None:
        return self.widget(self._index)

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < len(self._widgets):
            self._index = index

    def setCurrentWidget(self, widget: QWidget) -> None:
        if widget in self._widgets:
            self._index = self._widgets.index(widget)


_RECOMPUTE_VERBS = {"fx", "send", "auto"}


def _recompute_target(script: str) -> str:
    """fx／send／auto 指令改了某軌的處理鏈：回傳要讓即時層重算的軌 id（匯流排或其他指令回傳空字串）。"""
    try:
        toks = re.findall(r'"[^"]*"|\S+', script.strip().splitlines()[0])
    except IndexError:
        return ""
    if len(toks) < 3 or toks[0].lower() not in _RECOMPUTE_VERBS:
        return ""
    ref = toks[2] if toks[0].lower() == "auto" and toks[1].lower() in ("pt", "ptdel", "lane") else toks[1]
    if toks[0].lower() == "fx":
        ref = toks[2]
    return "" if ref.startswith("bus:") else ref.strip('"')


class EunomosMainWindow(QMainWindow):
    """Eunomos 桌面工作站主視窗（模組化可替換主題架構）。"""

    task_progress = Signal(int, int, str)
    _writing = False  # 背景正在寫一首歌
    user_error_occurred = Signal(str)

    def __init__(
        self,
        session: ConsoleSession,
        audio_backend: AudioBackend | None = None,
        block_size: int = 512,
        config_path: Path | None = None,
        theme_dir: Path | None = None,
        watch_theme: bool = False,
        parent: QWidget | None = None,
        audio_input: Callable[..., Any] = AudioInput,
    ) -> None:
        if speak.english():
            use_english()
        else:
            use_chinese_words()
        super().__init__(parent)
        self.setObjectName("EunomosMainWindow")
        self.session = session
        self.config_path = Path(config_path) if config_path is not None else get_assets_config_path()
        self.theme_manager = ThemeManager(theme_dir=theme_dir, watch_files=watch_theme, parent=self)

        self.setWindowTitle("Eunomos")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 700)
        self.setAcceptDrops(True)
        self.theme_manager.apply_to(self)
        self._install_theme_shortcut()

        self.audio_backend = (
            audio_backend
            if audio_backend is not None
            else (NullAudioBackend() if session.host_kind == "fake" else SoundDeviceBackend())
        )
        if isinstance(self.audio_backend, SoundDeviceBackend):
            self.audio_backend.device = lambda: rec_settings()["output"]
        self.realtime_engine = RealtimeMixerEngine(
            sample_rate=48000,
            block_size=block_size,
            backend=self.audio_backend,
        )

        self._active_worker: CommandWorker | None = None
        self._pending_recompute_tid: str = ""
        self._stems_ready: bool = False
        self._has_rendered_output: bool = False
        self._realtime_load_error: str = ""
        self._last_mix_lufs: float | None = None
        self._ab_ref_error: str = ""
        self._open_piano_rolls: list[PianoRollDialog] = []  # 中間的編輯區，一次一條軌道
        self._editor_picked: str | None = None
        self._editor_part = -1  # 捲簾打開第幾段（0 起算），-1 是整首
        self._meters_idle: bool = True
        self._play_from: float | None = None  # 算好聲音之後要從哪裡播
        self._lufs_t: float = 0.0
        self._loop_on: bool = False
        self._live_worker: _LiveBankWorker | None = None
        self._note_sound: KeySound | None = None
        self._live_track: str | None = None
        self._hum: HumDialog | None = None
        self._guide: GuideDialog | None = None  # 關掉只是收起來，做到一半的東西還在
        self._chat_undo: int | None = None  # 對話送出的工作開始時，有幾步可以復原；None＝不是對話送出的
        self._audio_input = audio_input
        self._wave_of: Any = None
        self.record_controller = RecordController(
            session,
            self.realtime_engine,
            lambda text: self.execute_console_text(text, source="mouse"),
            lambda text: self._append_log(text),
            audio_input=audio_input,
        )

        self._build_ui()
        for b in self.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._click_cache: tuple[Any, int, Any] | None = None
        for keys, verb in ((("Ctrl+Z",), "undo"), (("Ctrl+Y", "Ctrl+Shift+Z"), "redo")):
            a = QAction(verb, self)
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            a.triggered.connect(lambda _=False, v=verb: self.execute_console_text(v, source="mouse"))
            self.addAction(a)
        self.act_palette = QAction("指令面板", self)
        self.act_palette.setShortcut(QKeySequence("Ctrl+K"))
        self.act_palette.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_palette.triggered.connect(self.command_console.open_palette)
        self.addAction(self.act_palette)
        self.act_record = QAction("錄音", self)
        self.act_record.setShortcut(QKeySequence("R"))
        self.act_record.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_record.setAutoRepeat(False)
        self.act_record.triggered.connect(self._on_record_shortcut)
        self.addAction(self.act_record)
        self.act_play = QAction("播放／暫停", self)
        self.act_play.setShortcut(QKeySequence("Space"))
        self.act_play.setAutoRepeat(False)
        self.act_play.triggered.connect(self._on_space)
        self.addAction(self.act_play)
        self.act_save = QAction("儲存", self)
        self.act_save.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save.triggered.connect(lambda _c=False: self._on_save())
        self.addAction(self.act_save)
        self.act_new = QAction("新專案", self)
        self.act_new.setShortcut(QKeySequence("Ctrl+N"))
        self.act_new.triggered.connect(lambda _c=False: self._on_new_dialog())
        self.addAction(self.act_new)

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)  # ~30 fps：時間碼與電平表
        self._ui_timer.timeout.connect(self._refresh_transport_and_peaks)
        self._ui_timer.start()

        # 自動存檔：每 2 分鐘，僅在有未存的編輯時寫入
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(120_000)
        self.autosave_timer.timeout.connect(self._autosave_tick)
        self.autosave_timer.start()

        self._refresh_recent_projects()
        self.sync_ui_from_recipe(rebuild_strips=True)

    # ── 相容屬性捷徑（供測試與外部腳本存取獨立子元件） ───────────────────────
    @property
    def track_strips(self) -> dict[str, TrackStripWidget]:
        return self.mixer_panel.track_strips

    @property
    def group_spins(self) -> dict[str, Any]:
        return self.master_panel.group_spins

    # ── UI 佈局組合（不含業務細節與寫死色碼） ─────────────────────────────────
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)
        sides = QHBoxLayout(root)
        sides.setContentsMargins(0, 0, 0, 0)
        sides.setSpacing(0)
        outer = QVBoxLayout()
        outer.setSpacing(0)
        upper = QHBoxLayout()
        upper.setSpacing(0)
        center = QVBoxLayout()
        center.setSpacing(0)

        # 1. 左側圖示欄、標題列、資訊列與底下的走帶列（都屬於 TransportBarWidget）
        self.transport_bar = TransportBarWidget(parent=root, theme_manager=self.theme_manager)
        self.transport_bar.record_clicked.connect(self.toggle_record)
        self.transport_bar.loop_toggled.connect(self._on_loop_toggled)
        self.transport_bar.rec_menu_requested.connect(self._open_rec_menu)
        self.transport_bar.play_clicked.connect(self._on_play)
        self.transport_bar.pause_clicked.connect(self._on_pause)
        self.transport_bar.stop_clicked.connect(self._on_stop)
        self.transport_bar.seek_released.connect(self._on_seek_released)
        self.transport_bar.ab_toggled.connect(self._on_ab_toggled)
        self.transport_bar.bookmark_selected.connect(self._on_bookmark_selected)
        self.transport_bar.load_clicked.connect(self._on_load_dialog)
        self.transport_bar.import_wav_clicked.connect(self._on_import_wav_dialog)
        self.transport_bar.preset_clicked.connect(self._on_preset_dialog)
        self.transport_bar.wizard_clicked.connect(self._on_asset_wizard)
        self.transport_bar.theme_toggle_clicked.connect(self.toggle_theme)
        self.transport_bar.command_requested.connect(self._on_transport_command)
        self.transport_bar.new_clicked.connect(self._on_new_dialog)
        self.transport_bar.midi_clicked.connect(self._on_midi_dialog)
        self.transport_bar.export_dialog_clicked.connect(self._on_export_dialog)
        self.transport_bar.tempo_tapped.connect(self._on_tempo_tapped)
        self.transport_bar.value_clicked.connect(self._on_value_clicked)
        self.transport_bar.save_as_clicked.connect(self._on_save_as)
        self.transport_bar.rename_clicked.connect(self._on_rename)
        self.transport_bar.idea_clicked.connect(self._on_open_idea)
        self.transport_bar.remix_clicked.connect(lambda: self.run_command_async("remix", source="mouse"))
        self.transport_bar.save_clicked.connect(lambda: self.act_save.trigger())
        self.theme_manager.theme_reloaded.connect(lambda _t=None: self.transport_bar.set_theme_label(self.theme_manager.effective_mode))
        self.transport_bar.set_theme_label(self.theme_manager.effective_mode)
        self.transport_bar.view_chosen.connect(self.show_view)
        self.transport_bar.guide_clicked.connect(self.open_guide)
        self.transport_bar.history_clicked.connect(lambda: self.history_dock.setVisible(not self.history_dock.isVisible()))
        self.transport_bar.volume_changed.connect(lambda v: setattr(self.realtime_engine, "volume", v * v))
        sides.addWidget(self.transport_bar.rail)
        sides.addLayout(outer, 1)
        outer.addLayout(upper, 1)
        upper.addLayout(center, 1)
        center.addWidget(self.transport_bar.header)
        center.addWidget(self.transport_bar.info)

        # 常用捷徑參照（維持向後相容）
        self.project_badge = self.transport_bar.project_badge
        self.state_pill = self.transport_bar.state_pill
        self.play_btn = self.transport_bar.play_btn
        self.pause_btn = self.transport_bar.pause_btn
        self.stop_btn = self.transport_bar.stop_btn
        self.time_label = self.transport_bar.time_label
        self.seek_slider = self.transport_bar.seek_slider
        self.ab_btn = self.transport_bar.ab_btn
        self.bookmark_combo = self.transport_bar.bookmark_combo
        self.load_btn = self.transport_bar.load_btn
        self.import_wav_btn = self.transport_bar.import_wav_btn
        self.preset_btn = self.transport_bar.preset_btn
        self.wizard_btn = self.transport_bar.wizard_btn

        # 2. 中央：空狀態或工作區；右側：對話與指令
        self.main_stack = QStackedWidget()
        self.main_stack.setObjectName("MainStack")
        center.addWidget(self.main_stack, 1)

        # Page 0：空狀態引導頁
        self.empty_state_widget = self._build_empty_state_page()
        self.main_stack.addWidget(self.empty_state_widget)

        # Page 1：已打開工作區（混音台／編曲視圖分頁 + 右側母帶分析）
        workspace_page = QWidget()
        workspace_page.setObjectName("WorkspacePage")
        ws_lay = QVBoxLayout(workspace_page)
        ws_lay.setContentsMargins(0, 0, 0, 0)
        ws_lay.setSpacing(0)

        self.unrendered_banner = QFrame()
        self.unrendered_banner.setObjectName("UnrenderedBanner")
        ub_lay = QHBoxLayout(self.unrendered_banner)
        ub_lay.setContentsMargins(24, 0, 12, 0)
        ub_lay.setSpacing(10)
        self.unrendered_label = QLabel(NO_SOUND)
        self.unrendered_label.setObjectName("UnrenderedLabel")
        self.unrendered_run_btn = QPushButton("產生聲音")
        self.unrendered_run_btn.setObjectName("UnrenderedRunBtn")
        self.unrendered_run_btn.setProperty("role", "primary")
        self.unrendered_run_btn.clicked.connect(self._fill_in)
        ub_lay.addWidget(self.unrendered_label, 1)
        ub_lay.addWidget(self.unrendered_run_btn)
        ws_lay.addWidget(self.unrendered_banner)

        mid_split = QSplitter(Qt.Orientation.Horizontal)
        mid_split.setObjectName("WorkspaceHorizontalSplitter")
        mid_split.setChildrenCollapsible(False)
        mid_split.setHandleWidth(1)
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(mid_split)
        self.editor_host = QWidget()  # 捲簾與鼓格
        host_lay = QVBoxLayout(self.editor_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        self.editor_empty = QLabel("先選一條用音符演奏的軌道。")
        self.editor_empty.setObjectName("EmptySubtitle")
        self.editor_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        host_lay.addWidget(self.editor_empty, 1)
        self.view_stack.addWidget(self.editor_host)
        ws_lay.addWidget(self.view_stack, 1)

        # 左側：編曲視圖（上）＋混音台（下），垂直分割，不再用分頁切換
        self.left_split = QSplitter(Qt.Orientation.Vertical)
        self.left_split.setObjectName("ArrangementMixerSplitter")
        self.left_split.setChildrenCollapsible(False)
        self.left_split.setHandleWidth(1)

        self.arrangement_view = ArrangementViewWidget(theme_manager=self.theme_manager, parent=self.left_split)
        self.arrangement_view.seek_requested.connect(self._on_seek_seconds)
        self.arrangement_view.track_double_clicked.connect(lambda t: self.open_piano_roll(t, -1))
        self.arrangement_view.part_double_clicked.connect(self.open_piano_roll)
        self.arrangement_view.notice.connect(self._set_task_status)
        self.arrangement_view.bind_session(self.session, lambda text: self.execute_console_text(text, source="mouse"))

        self.mixer_panel = MixerPanelWidget(theme_manager=self.theme_manager, parent=self.left_split)
        self.mixer_panel.strip_command_requested.connect(self._on_strip_command)
        self.mixer_panel.own_chains = self.session.own_chains
        self.mixer_panel.run_clicked.connect(lambda: self.run_command_async("run", source="mouse"))
        self.mixer_panel.balance_clicked.connect(lambda: self.run_command_async("balance", source="mouse"))
        self.mixer_panel.add_track_clicked.connect(self._on_add_track_clicked)
        self.mixer_panel.add_bus_clicked.connect(self._on_add_bus_clicked)
        self.mixer_panel.setMinimumHeight(300)
        self.arrangement_view.setMinimumHeight(112)

        self.left_split.addWidget(self.arrangement_view)
        self.left_split.addWidget(self.mixer_panel)
        self.left_split.setStretchFactor(0, 1)
        self.left_split.setStretchFactor(1, 0)
        self.left_split.setSizes([330, 390])
        mid_split.addWidget(self.left_split)
        # 相容舊版分頁屬性（兩個工作區現在同時顯示）
        self.workspace_tabs = _WorkspaceTabsShim([self.mixer_panel, self.arrangement_view], parent=self)

        self.toggle_eq_btn = self.mixer_panel.toggle_eq_btn
        self.quick_run_btn = self.mixer_panel.quick_run_btn
        self.quick_remix_btn = self.transport_bar.quick_remix_btn

        # 右側母帶與響度分析面板
        self.master_panel = MasterMeterPanelWidget(theme_manager=self.theme_manager, parent=mid_split)
        self.master_panel.group_gain_changed.connect(self._on_group_gain_changed)
        self.master_panel.master_mode_changed.connect(self._on_master_mode_changed)
        self.master_panel.tp_target_changed.connect(self._on_tp_target_changed)
        self.master_panel.section_clicked.connect(self._on_seek_seconds)
        self.master_panel.hide()  # 只在「混音」裡出現
        mid_split.addWidget(self.master_panel)
        mid_split.setSizes([980, 300])
        mid_split.setStretchFactor(0, 1)
        mid_split.setStretchFactor(1, 0)

        self.lufs_bar = self.master_panel.lufs_bar
        self.tp_bar = self.master_panel.tp_bar
        self.lra_bar = self.master_panel.lra_bar
        self.master_mode_combo = self.master_panel.master_mode_combo
        self.tp_target_spin = self.master_panel.tp_target_spin
        self.status_badge = self.master_panel.status_badge
        self.sections_table = self.master_panel.sections_table

        self.main_stack.addWidget(workspace_page)

        self.chat = ChatPanel(self.session, self.theme_manager)
        self.chat.command_requested.connect(self._on_chat_command)
        self.chat.hum_requested.connect(self.open_hum)
        self.chat.folder_requested.connect(self._open_folder)
        self.chat.listening.connect(lambda: self.realtime_engine.is_playing and self.realtime_engine.pause())
        self.chat.cancel_requested.connect(self.cancel_active_task)
        upper.addWidget(self.chat)
        self.command_console = self.chat.terminal
        self.command_console.run_script_requested.connect(self._on_console_script_requested)
        self.command_console.undo_requested.connect(lambda: self.execute_console_text("undo", source="mouse"))
        self.command_console.check_requested.connect(lambda: self.run_command_async("check", source="mouse"))
        self.command_console.cancel_requested.connect(self.cancel_active_task)
        self.terminal = self.command_console
        self._refresh_terminal_history_path()
        self.console_log = self.command_console.console_log
        self.console_input = self.command_console.console_input
        self.console_run_btn = self.command_console.console_run_btn
        self.undo_btn = self.command_console.undo_btn
        self.check_btn = self.command_console.check_btn

        # 復原歷史：右側停靠面板，點一列＝復原到該步之後的狀態（以 `undo` 指令逐步執行）
        self.history_list = QListWidget()
        self.history_list.setObjectName("HistoryList")
        self.history_list.itemClicked.connect(self._on_history_clicked)
        self.history_dock = QDockWidget("復原歷史", self)
        self.history_dock.setObjectName("HistoryDock")
        # 「可重做」另列一區：點第 n 列＝重做 n 步
        self.redo_list = QListWidget()
        self.redo_list.setObjectName("HistoryList")
        self.redo_list.itemClicked.connect(self._on_redo_clicked)
        self.redo_list.hide()
        hist_box = QWidget()
        hist_lay = QVBoxLayout(hist_box)
        hist_lay.setContentsMargins(0, 0, 0, 0)
        hist_lay.setSpacing(1)
        hist_lay.addWidget(self.history_list, 2)
        hist_lay.addWidget(self.redo_list, 1)
        self.history_dock.setWidget(hist_box)
        self.history_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.history_dock)
        self.history_dock.setMinimumWidth(180)
        self.history_dock.hide()  # 預設收起（1280 寬時不擠壓走帶列）；Ctrl+Shift+H 開關
        act = self.history_dock.toggleViewAction()
        act.setShortcut(QKeySequence("Ctrl+Shift+H"))
        act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.addAction(act)

        # 3. 背景工作進度列：只在工作進行中或出錯時出現
        task_frame = self.task_frame = QFrame()
        task_frame.setObjectName("TaskBar")
        task_frame.setFixedHeight(34)
        tb_lay = QHBoxLayout(task_frame)
        tb_lay.setContentsMargins(24, 0, 18, 0)
        tb_lay.setSpacing(10)

        self.task_status_label = QLabel("就緒")
        self.task_status_label.setObjectName("TaskStatusLabel")
        self.task_status_label.setProperty("state", "normal")
        tb_lay.addWidget(self.task_status_label, 1)

        self.task_progress_bar = QProgressBar()
        self.task_progress_bar.setObjectName("TaskProgressBar")
        self.task_progress_bar.setRange(0, 100)
        self.task_progress_bar.setValue(0)
        self.task_progress_bar.setFixedWidth(210)
        self.task_progress_bar.setVisible(False)
        tb_lay.addWidget(self.task_progress_bar)

        self.task_cancel_btn = QPushButton("取消工作")
        self.task_cancel_btn.setObjectName("TaskCancelBtn")
        self.task_cancel_btn.setProperty("role", "tool")
        self.task_cancel_btn.setVisible(False)
        self.task_cancel_btn.clicked.connect(self.cancel_active_task)
        tb_lay.addWidget(self.task_cancel_btn)

        task_frame.hide()
        center.addWidget(task_frame)
        outer.addWidget(self.transport_bar)

    def _build_empty_state_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("EmptyStatePage")
        empty_outer = QVBoxLayout(page)
        empty_outer.setContentsMargins(20, 14, 20, 14)
        empty_outer.addStretch(1)

        empty_card = QFrame()
        empty_card.setObjectName("EmptyCard")
        empty_card.setMaximumWidth(560)
        empty_card.setMinimumWidth(460)
        ec_lay = QVBoxLayout(empty_card)
        ec_lay.setContentsMargins(26, 22, 26, 22)
        ec_lay.setSpacing(12)

        ec_title = self.empty_title = QLabel(ASK)
        ec_title.setObjectName("EmptyTitle")
        ec_lay.addWidget(ec_title)

        ec_sub = self.empty_sub = QLabel(START)
        ec_sub.setObjectName("EmptySubtitle")
        ec_sub.setWordWrap(True)
        ec_lay.addWidget(ec_sub)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(4)
        self.empty_auto_btn = QPushButton("直接寫一首")
        self.empty_auto_btn.setObjectName("EmptyAutoBtn")
        self.empty_auto_btn.setProperty("role", "primary")
        self.empty_auto_btn.setToolTip("什麼都不用填，全部由 Eunomos 決定")
        self.empty_auto_btn.clicked.connect(self._write_one)
        self.empty_guide_btn = QPushButton("一步一步做")
        self.empty_guide_btn.setObjectName("EmptyGuideBtn")
        self.empty_guide_btn.clicked.connect(self.open_guide)
        self.empty_hum_btn = QPushButton("給一段旋律")
        self.empty_hum_btn.setObjectName("EmptyHumBtn")
        self.empty_hum_btn.clicked.connect(self.open_hum)
        self.empty_new_btn = QPushButton("空白專案…")
        self.empty_new_btn.setObjectName("EmptyNewBtn")
        self.empty_new_btn.setToolTip("Ctrl+N")
        self.empty_new_btn.clicked.connect(self._on_new_dialog)
        self.empty_load_btn = QPushButton("打開專案…")
        self.empty_load_btn.setObjectName("EmptyLoadBtn")
        self.empty_load_btn.clicked.connect(self._on_load_dialog)
        cta_row.addWidget(self.empty_auto_btn, 1)
        cta_row.addWidget(self.empty_hum_btn, 1)
        cta_row.addWidget(self.empty_guide_btn, 1)
        ec_lay.addLayout(cta_row)
        ec_lay.addSpacing(6)

        recent_hdr = QLabel("最近打開的專案")
        recent_hdr.setObjectName("SectionTitle")
        old_row = QHBoxLayout()
        old_row.setSpacing(6)
        old_row.addWidget(recent_hdr, 1)
        for b in (self.empty_new_btn, self.empty_load_btn):
            b.setProperty("role", "tool")
            old_row.addWidget(b)
        ec_lay.addLayout(old_row)

        self.recent_list = QListWidget()
        self.recent_list.setObjectName("RecentProjectsList")
        self.recent_list.setMaximumHeight(130)
        self.recent_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.itemActivated.connect(self._on_recent_item_clicked)
        self.recent_list.itemClicked.connect(self._on_recent_item_clicked)
        ec_lay.addWidget(self.recent_list)

        center_row = QHBoxLayout()
        center_row.addStretch(1)
        center_row.addWidget(empty_card)
        center_row.addStretch(1)
        empty_outer.addLayout(center_row)
        empty_outer.addStretch(1)
        return page

    # ── 狀態列錯誤與訊息提示（絕不誤觸崩潰視窗） ─────────────────────────────
    def _set_task_status(self, text: str, *, state: str = "normal") -> None:
        self.task_status_label.setText(text)
        self.task_frame.setVisible(state == "error")
        self.task_status_label.setProperty("state", state)
        repolish(self.task_status_label)

    def _report_user_error(self, message: str) -> None:
        self._append_log(f"[ERR] {message}")
        self._set_task_status(f"錯誤：{message}", state="error")
        self.user_error_occurred.emit(message)

    # ── 拖曳 WAV 匯入 ─────────────────────────────────────────────────────────
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith(AUDIO_EXTS):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile() and url.toLocalFile().lower().endswith(AUDIO_EXTS):
                self.import_wav_file(Path(url.toLocalFile()))
        event.acceptProposedAction()

    def import_wav_file(self, wav_path: Path) -> None:
        if self.is_recording:
            self._report_user_error("錄音中不能匯入，請先停止錄音")
            return
        try:
            res = self.session.import_wav_track(wav_path)
        except (ConsoleExecutionError, CommandSyntaxError, RecipeValidationError, OSError, ValueError) as exc:
            self._report_user_error(str(exc))
            return
        self._append_log(f"[{'OK' if res.ok else 'ERR'}] {res.message}")
        if res.ok:
            self._set_task_status(res.message, state="ready")
            self.sync_ui_from_recipe(rebuild_strips=True)
            if self.realtime_engine.n_samples > 0 and self.session.recipe is not None:
                self._reload_realtime_if_stems_ready()
        else:
            self._set_task_status(res.message, state="error")

    # ── 指令執行（同步 vs 背景 QThread 非同步） ────────────────────────────────
    @property
    def is_recording(self) -> bool:
        return self.record_controller.active

    def is_task_running(self) -> bool:
        # 背景執行緒結束（isRunning() 變 False）早於主執行緒收到 finished_with_results；
        # 必須等 _on_worker_finished 把介面狀態更新完、清掉 _active_worker 才算結束，否則會在兩者之間誤判「已完成」。
        return self._active_worker is not None

    def cancel_active_task(self) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self._set_task_status("正在取消背景工作，等待目前分軌收尾…")
            self.task_cancel_btn.setEnabled(False)

    def run_command_async(
        self, script: str, recompute_track_id: str = "", source: str = "typed"
    ) -> CommandWorker | None:
        """背景執行長指令。`source`："typed"（終端機已自行回顯）或 "mouse"（回顯 `# 滑鼠 › ...`）。"""
        if self.is_task_running():
            self._append_log("[INFO] 已有背景工作進行中，請等待完成或先按「取消工作」。")
            return None
        if self.is_recording:
            self._report_user_error("錄音中，請先停止錄音")
            return None
        if self._live_worker is not None:
            self._append_log("[INFO] 試彈音色準備中，請稍候。")
            return None

        self._pending_recompute_tid = recompute_track_id
        if source == "mouse":
            self.command_console.echo_mouse(script)
        self.command_console.begin_progress(script.strip().splitlines()[0])
        self._writing = "song write" in script
        self._set_task_busy(True, f"開始執行：{script.strip().splitlines()[0]}")
        worker = CommandWorker(self.session, script, realtime_engine=self.realtime_engine, parent=self)
        worker.progress_changed.connect(self._on_worker_progress)
        worker.finished_with_results.connect(self._on_worker_finished)
        worker.finished.connect(lambda w=worker: self._on_worker_thread_exit(w))
        self._active_worker = worker
        worker.start()
        return worker

    def _on_worker_thread_exit(self, worker: CommandWorker) -> None:
        # 保險：執行緒已結束但結果訊號沒送達（例如 run() 在 emit 前被中斷），避免介面永遠卡在「執行中」。
        if self._active_worker is worker:
            QTimer.singleShot(0, lambda w=worker: self._finalize_orphan_worker(w))
        worker.deleteLater()

    def _finalize_orphan_worker(self, worker: CommandWorker) -> None:
        if self._active_worker is worker:
            self._active_worker = None
            self.session.release_edit_events()
            self._set_task_busy(False, "背景工作意外結束，沒有回傳結果")
            self._set_task_status("背景工作意外結束，沒有回傳結果", state="error")

    def _on_worker_progress(self, cur: int, total: int, text: str) -> None:
        self.task_progress_bar.setRange(0, total)
        self.task_progress_bar.setValue(min(cur, total))
        self.command_console.show_progress(cur, total, text)
        self.chat.show_progress(cur, total, text)
        self._set_task_status(text)
        self.task_progress.emit(cur, total, text)

    def _on_worker_finished(
        self,
        results: list[Any],
        err_text: str,
        realtime_loaded: bool = False,
        realtime_error: str = "",
    ) -> None:
        self._set_task_busy(False, "就緒")
        self._active_worker = None
        if err_text:
            self._play_from = None
        self.command_console.end_progress()
        self.session.release_edit_events()
        from_chat, self._chat_undo = self._chat_undo, None
        if self._hum is not None:
            self._hum.refresh(err_text)
        if err_text:
            self._report_user_error(err_text)
            if from_chat is not None:
                self.chat.show_error(err_text)
            return

        all_ok = True
        last_msg = ""
        for r in results:
            prefix = "OK" if r.ok else "ERR"
            self._append_log(f"[{prefix}] {r.message}")
            last_msg = r.message
            if not r.ok:
                all_ok = False
        self._post_command_sync(
            results,
            self._pending_recompute_tid,
            realtime_already_loaded=realtime_loaded,
            realtime_error=realtime_error,
        )
        self._pending_recompute_tid = ""
        if from_chat is not None:
            self.chat.show_results(results, len(self.session.undo_entries) - from_chat)
            if self.session.song is not None:
                self._save_quietly()
        for what in (u for r in results if r.op == "ai" for u in (r.data or {}).get("ui") or []):
            if what == "play" and not self.realtime_engine.is_playing:
                self._on_play()
            elif what == "stop":
                self._on_stop()
        at, self._play_from = self._play_from, None
        if at is not None and all_ok and self._stems_ready and not self.realtime_engine.is_playing:
            self._on_seek_seconds(min(at, self.realtime_engine.duration_s))
            self.realtime_engine.play()
        if self.session.stems_stale:  # 演奏的途中又改了音符，下次播放要再算一次
            self.session._invalidate_stems()
        if self._realtime_load_error:
            self._set_task_status(f"渲染完成，但播放準備失敗：{self._realtime_load_error}", state="error")
        elif all_ok:
            self._set_task_status(f"已完成：{last_msg}", state="ready")
        else:
            self._set_task_status(f"工作未通過：{last_msg}", state="error")

    def _set_task_busy(self, busy: bool, status_text: str) -> None:
        self._set_task_status(status_text)
        self.task_frame.hide()  # 進度和取消都在對話欄，不用兩條
        self.chat.set_busy(busy)
        for b in (self.empty_auto_btn, self.empty_hum_btn, self.empty_guide_btn, self.empty_new_btn, self.empty_load_btn):
            b.setEnabled(not busy)
        writing = busy and self._writing
        self.empty_title.setText("正在寫歌" if writing else ASK)
        self.empty_sub.setText("寫好會自動打開。進度在右邊。" if writing else START)
        for pr in self._open_piano_rolls:
            pr.piano_roll.set_busy(busy)
        if self._hum is not None:
            self._hum.set_busy(busy)
        self.task_progress_bar.setVisible(busy)
        self.task_cancel_btn.setVisible(busy)
        self.task_cancel_btn.setEnabled(busy)
        self.command_console.set_busy(busy)
        if not busy:
            self.command_console.end_progress()
        if busy:
            self.task_progress_bar.setRange(0, 0)
        else:
            self.task_progress_bar.setRange(0, 100)
            self.task_progress_bar.setValue(0)
        for btn in (
            self.console_run_btn,
            self.quick_run_btn,
            self.quick_remix_btn,
            self.unrendered_run_btn,
            self.check_btn,
            self.undo_btn,
        ):
            btn.setEnabled(not busy)

    def execute_console_text(self, script: str, recompute_track_id: str = "", source: str = "typed") -> list[Any]:
        """同步執行指令並雙向同步介面與即時混音器；使用者可預期錯誤不會觸發崩潰視窗。

        `source`："typed"（終端機提交時已回顯 `Eunomos › ...`，或程式內部呼叫）；
        "mouse"（滑鼠操作產生的等價指令，先回顯 `# 滑鼠 › ...` 再執行）。
        """
        verb = _blocked_verb(script) if self.is_recording else ""
        if verb:
            msg = f"錄音中不能執行 {verb}，請先停止錄音"
            self._report_user_error(msg)
            return [CommandResult(op="error", raw=script, ok=False, message=msg)]
        if self.is_task_running() and not _only_plays(self._active_worker.script):
            msg = "Eunomos 還在改這首歌，等它做完再改，你的修改才不會被蓋掉。要現在改，先按「取消」"
            self._report_user_error(msg)
            return [CommandResult(op="error", raw=script, ok=False, message=msg)]
        if source == "mouse":
            self.command_console.echo_mouse(script)
        recompute_track_id = recompute_track_id or _recompute_target(script)
        busy = _is_long_command_script(script)  # 滑鼠觸發的修音／伸縮：給等待游標
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            results = self.session.execute_script(script)
        except (
            ConsoleExecutionError,
            CommandSyntaxError,
            RecipeValidationError,
            json.JSONDecodeError,
            ValueError,
            OSError,
        ) as exc:
            self._report_user_error(str(exc))
            return [CommandResult(op="error", raw=script, ok=False, message=str(exc))]
        finally:
            if busy:
                QApplication.restoreOverrideCursor()

        for r in results:
            prefix = "OK" if r.ok else "ERR"
            self._append_log(f"[{prefix}] {r.message}")
        self._post_command_sync(results, recompute_track_id)
        if results:
            last = results[-1]
            self._set_task_status(last.message, state="ready" if last.ok else "error")
        return results

    def _save_quietly(self) -> None:
        """Eunomos 寫完歌、關閉程式時自動存檔。最初的 recipe.json 不會被蓋掉。"""
        if self.session.recipe is not None and self.session.unsaved:
            try:
                self.session.execute_script("save")
            except (ConsoleExecutionError, OSError) as exc:
                self._append_log(f"[WARN] 自動存檔失敗：{exc}")

    # ── 自動存檔與復原歷史 ────────────────────────────────────────────────────
    def _autosave_tick(self) -> None:
        if self.session.recipe is not None and self.session.needs_autosave:
            try:
                self.session.autosave("timer")
            except OSError as exc:
                self._append_log(f"[WARN] 自動存檔失敗：{exc}")

    def offer_autosave_restore(self, ask: Any = None) -> bool:
        """啟動時若有比專案檔新的自動存檔，問一次是否還原。只由 app 入口呼叫（測試與無頭環境不會彈窗）。"""
        items = self.session.list_autosaves()
        if not items:
            return False
        latest = items[-1]
        try:
            meta = json.loads((latest / "meta.json").read_text(encoding="utf-8"))
            made = (latest / "recipe.json").stat().st_mtime
            rp = meta.get("recipe_path")
            if not meta.get("unsaved", True) or (rp and any(p.stat().st_mtime >= made for p in Path(rp).parent.glob("recipe*.json"))):
                return False
        except (OSError, ValueError):
            pass
        if ask is None:
            def ask(text: str) -> bool:
                return QMessageBox.question(self, "還原自動存檔", text) == QMessageBox.StandardButton.Yes
        if not ask(f"找到較新的自動存檔「{latest.name}」，要還原嗎？"):
            return False
        self.execute_console_text(f"autosave restore {latest.name}", source="mouse")
        self.sync_ui_from_recipe(rebuild_strips=True)
        return True

    def _refresh_history(self) -> None:
        entries = self.session.undo_entries
        lw = self.history_list
        lw.blockSignals(True)
        lw.clear()
        lw.addItem("0  初始狀態")
        for i, raw in enumerate(entries, 1):
            lw.addItem(f"{i}  {raw}")
        lw.setCurrentRow(lw.count() - 1)
        lw.scrollToBottom()
        lw.blockSignals(False)
        self.redo_list.clear()
        for i, raw in enumerate(self.session.redo_entries, len(entries) + 1):
            self.redo_list.addItem(f"{i}  ↷ {raw}")
        self.redo_list.setVisible(self.redo_list.count() > 0)

    def _on_redo_clicked(self, item: QListWidgetItem) -> None:
        n = self.redo_list.row(item) + 1
        self.execute_console_text("\n".join(["redo"] * n), source="mouse")

    def _on_history_clicked(self, item: QListWidgetItem) -> None:
        n = len(self.session.undo_entries) - self.history_list.row(item)
        if n > 0:
            self.execute_console_text("\n".join(["undo"] * n), source="mouse")

    def _install_theme_shortcut(self) -> None:
        """Ctrl+Shift+L：深↔淺切換，經由指令層執行 `theme light|dark`（可回顯、可重播）。"""
        self.act_toggle_theme = QAction("切換深色／淺色主題", self)
        self.act_toggle_theme.setShortcut(QKeySequence("Ctrl+Shift+L"))
        self.act_toggle_theme.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_toggle_theme.triggered.connect(self.toggle_theme)
        self.addAction(self.act_toggle_theme)

    def toggle_theme(self) -> None:
        target = "dark" if self.theme_manager.effective_mode == "light" else "light"
        self.execute_console_text(f"theme {target}", source="mouse")

    def _post_command_sync(
        self,
        results: list[Any],
        recompute_track_id: str = "",
        realtime_already_loaded: bool = False,
        realtime_error: str = "",
    ) -> None:
        for r in results:
            if r.ok and r.op == "theme":
                mode = (r.data or {}).get("mode")
                if mode:
                    self.theme_manager.set_mode(str(mode), persist=False)
                else:
                    self.theme_manager.reload(emit_signal=True)

        results = _flat(results)
        loaded_now = any(r.ok and _opens_project(r) for r in results)
        mixed_now = any(r.ok and r.op in ("run", "remix") for r in results)
        rendered_now = mixed_now or any(r.ok and r.op in _NEW_SOUND for r in results)
        exported_now = any(r.ok and r.op == "export" and not r.raw.split()[-1].lower() in ("stems", "midi") for r in results)

        loaded_dir: Path | None = None
        if self.session.recipe_path is not None:
            loaded_dir = self.session.recipe_path.parent
        else:
            for r in results:
                if r.ok and _opens_project(r):
                    loaded_dir = Path(r.data["recipe_path"]).parent
                    break

        if loaded_now:
            self._loop_on = False
            self._set_live(False)

        if loaded_now and loaded_dir is not None:
            try:
                record_recent_project(loaded_dir, self.config_path)
            except Exception:
                pass
            self._refresh_recent_projects()
            self._stems_ready = False
            self._has_rendered_output = False
            self._realtime_load_error = ""
            self._last_mix_lufs = None
            self._wave_of = None
            self.seek_slider.set_peaks(np.zeros(0, np.float32))
            self.transport_bar.set_loudness(None, None)
            self._editor_picked = None
            self.show_view("arrange")
            self.master_panel.clear_meters()
            self.mixer_panel.master_strip.set_tp(None)
            self._load_ab_reference_for_project(loaded_dir)
        elif loaded_dir is not None and any(r.ok and r.op in ("save", "autosave") for r in results):
            # 從自動存檔救回來的歌也要出現在「最近打開的專案」
            record_recent_project(loaded_dir, self.config_path)
            self._refresh_recent_projects()

        for r in results:
            if r.ok and r.op == "export":
                self.chat.exported(r.message, str((r.data or {})["version_dir"]))
            elif r.ok and (r.data or {}).get("saved_as"):
                record_recent_project(Path(r.data["saved_as"]), self.config_path)
                self._refresh_recent_projects()

        rebuild = loaded_now or any(r.op in ("undo", "redo", "import_wav", "song") for r in results)
        self.sync_ui_from_recipe(rebuild_strips=rebuild)

        recording = self.is_recording
        if not recording and not realtime_already_loaded and any(r.ok and r.op in ("clip", "audio", "take", "undo", "redo") for r in results):
            self._sync_audio_realtime()

        if self.session.recipe is not None and self.realtime_engine.n_samples > 0 and not realtime_already_loaded:
            recomp = [recompute_track_id] if recompute_track_id else None
            self.realtime_engine.update_recipe_params(self.session.recipe, recompute_track_ids=recomp)

        if mixed_now or exported_now:
            self._has_rendered_output = True
            self._refresh_meters_from_session()
            if self.realtime_engine.has_ab_reference and self._last_mix_lufs is not None:
                self.realtime_engine.match_ab_loudness(self._last_mix_lufs)

        if rendered_now:
            if realtime_already_loaded:
                self._stems_ready = True
                self._realtime_load_error = ""
            elif realtime_error:
                self._stems_ready = False
                self._realtime_load_error = realtime_error
                self._append_log(f"[ERR] 播放準備失敗：{realtime_error}")
            else:
                try:
                    self._reload_realtime_if_stems_ready()
                    self._realtime_load_error = ""
                except Exception as rt_exc:
                    self._stems_ready = False
                    self._realtime_load_error = f"{type(rt_exc).__name__}: {rt_exc}"
                    self._append_log(f"[ERR] 播放準備失敗：{self._realtime_load_error}")

        self._sync_metronome()
        self._sync_loop()
        if self._live_track is not None and self.session.rec_state["arm"] != self._live_track:
            self._set_live(False)
        self._update_ui_state()

    def _load_ab_reference_for_project(self, project_dir: Path) -> None:
        self._ab_ref_error = ""
        self.ab_btn.blockSignals(True)
        self.ab_btn.setChecked(False)
        self.ab_btn.blockSignals(False)
        self.transport_bar.set_ab_mode_display("A")
        self.realtime_engine.clear_ab_reference()

        ref_path = discover_reference_audio(self.session.recipe, project_dir)
        if ref_path is None:
            return
        try:
            info = self.realtime_engine.load_ab_reference(
                ref_path,
                target_lufs=self._last_mix_lufs,
                ffmpeg=self.session.ffmpeg,
            )
            self._append_log(
                f"[OK] 已打開 A/B 參考音檔：{ref_path.name}（參考響度："
                f"{info['ref_lufs']:.1f} LUFS）" if info.get("ref_lufs") is not None
                else f"[OK] 已打開 A/B 參考音檔：{ref_path.name}"
            )
        except Exception as exc:
            self._ab_ref_error = str(exc)
            self._append_log(f"[WARN] A/B 參考音檔打不開（{ref_path.name}）：{exc}")

    def _on_console_script_requested(self, text: str) -> None:
        if _is_long_command_script(text):
            self.run_command_async(text, source="typed")
        else:
            self.execute_console_text(text, source="typed")

    def _on_chat_command(self, text: str) -> None:
        """對話欄送來的指令：一樣回顯在指令頁，做完把結果講回對話。"""
        self._chat_undo = len(self.session.undo_entries)
        if _is_long_command_script(text):
            if "song write" in text and not self.is_task_running():
                self.chat.say("開始寫了，要幾分鐘。寫好會出現在左邊。", "quiet")
            if self.run_command_async(text, source="mouse") is None:
                self._chat_undo = None
                self.chat.show_error("現在還不能做這件事，請先等目前的工作或錄音結束。")
            return
        results = self.execute_console_text(text, source="mouse")
        before, self._chat_undo = self._chat_undo, None
        self.chat.show_results(results, len(self.session.undo_entries) - before)

    # ── 哼唱 ──────────────────────────────────────────────────────────────────
    def open_hum(self) -> HumDialog:
        if self._hum is None:
            self._hum = HumDialog(self.session, self._run_hum, self.theme_manager, self, audio_input=self._audio_input)
            self._hum.finished.connect(lambda _r: setattr(self, "_hum", None))
        if self.realtime_engine.is_playing:
            self.realtime_engine.pause()  # 麥克風才不會錄到正在播的歌
        self._hum.set_joining(self.chat.choosing())
        self._hum.show()
        self._hum.raise_()
        return self._hum

    # ── 帶我做 ────────────────────────────────────────────────────────────────
    def open_guide(self) -> GuideDialog:
        if self._guide is None:
            self._guide = GuideDialog(
                self.session, self._write_guided, self.theme_manager, self, audio_input=self._audio_input, busy=self.is_task_running)
        if self.realtime_engine.is_playing:
            self.realtime_engine.pause()
        self._guide.show()
        self._guide.raise_()
        return self._guide

    def _write_guided(self, picture: str, script: str) -> bool:
        if self.is_task_running():
            return False
        self.chat.me(picture or "寫成歌")
        self._on_chat_command(script)
        return True

    def _write_one(self) -> None:
        """什麼都沒填就按下去：直接建立新專案，寫完一首。"""
        if not self.is_task_running():
            self.chat.me("直接寫一首")
            self._on_chat_command(f"song fresh\n{AUTO}")

    def _fill_in(self) -> None:
        """段落排好還沒寫的，接著寫；寫好還沒有聲音的，演奏一遍。"""
        song = self.session.song
        if song is not None and len(self.session.unwritten()) == len(song.sections):
            self._on_chat_command(WRITE)
        else:
            self.run_command_async("run", source="mouse")

    def _run_hum(self, script: str) -> CommandWorker | None:
        if script.startswith("hum tune") and not self.chat.talking():
            script = f"song fresh\n{script}"  # 沒有在聊的歌：這條旋律是一首全新的
        self._chat_undo = len(self.session.undo_entries) if script.startswith(("hum song", "hum tune", "hum place", "song fresh")) else None
        worker = self.run_command_async(script, source="mouse")
        if worker is None:
            self._chat_undo = None
        return worker

    def _on_strip_command(self, cmd_line: str, recompute_tid: str) -> None:
        if _is_long_command_script(cmd_line):
            self.run_command_async(cmd_line, source="mouse")
            return
        self.execute_console_text(cmd_line, recompute_track_id=recompute_tid, source="mouse")
        self.mixer_panel.set_armed(self.session.rec_state["arm"])

    # ── 錄音 ──────────────────────────────────────────────────────────────────
    def _on_record_shortcut(self) -> None:
        w = QApplication.focusWidget()
        if isinstance(w, (QLineEdit, QAbstractSpinBox)) or (isinstance(w, (QPlainTextEdit, QTextEdit)) and not w.isReadOnly()):
            return
        self.toggle_record()

    def _record_target(self) -> str | None:
        """沒有備錄軌時：編曲畫面選取的軌，或專案裡唯一的音訊軌。"""
        canvas = self.arrangement_view.canvas
        i = canvas._selected_lane_idx
        if 0 <= i < len(canvas._lanes):
            return canvas._lanes[i].track_id
        audio = [t["id"] for t in self.session.recipe["tracks"] if t.get("kind") == "audio"]
        return audio[0] if len(audio) == 1 else None

    def toggle_record(self) -> None:
        if self.is_recording:
            self.stop_recording()
            return
        if self.session.recipe is None:
            return
        if self.is_task_running() or self._live_worker is not None:
            self._report_user_error("背景工作進行中，完成後再錄音")
            return
        try:
            arm = self.session.rec_state["arm"]
            if arm not in [t["id"] for t in self.session.recipe["tracks"]]:
                target = self._record_target()
                if target is None:
                    self._report_user_error("還沒有備錄軌：請先選一軌按「備錄」（混音條的 R）")
                    return
                if not all(r.ok for r in self.execute_console_text(f"rec arm {fx_dialogs.q(target)}", source="mouse")):
                    return
            eng = self.realtime_engine
            if eng.n_samples <= 0:
                eng.sample_rate = int(self.session.recipe["project"]["sample_rate"])
            self._sync_loop()
            self.record_controller.start()
        except Exception as exc:
            self._report_user_error(f"無法開始錄音：{exc}")
        else:
            self._set_task_status("錄音中…再按一次 R 或停止鈕結束")
        self._update_ui_state()

    def stop_recording(self) -> None:
        results: list[Any] = []
        try:
            results = self.record_controller.stop()
        except Exception as exc:
            self._report_user_error(f"錄音沒有存下來：{exc}")
        self.transport_bar.set_recording(False)
        self._sync_metronome()
        self._update_ui_state()
        if results and all(r.ok for r in results) and self.realtime_engine.n_samples == 0:
            self.run_command_async("run", source="mouse")  # 讓使用者馬上聽得到

    # ── 循環播放 ──────────────────────────────────────────────────────────────
    def _bar_start_s(self, bar: int) -> float:
        model = self.session.edit_model
        return float(model.tick_to_seconds(model.bar_to_tick(bar)))

    def _on_loop_toggled(self, checked: bool) -> None:
        self._loop_on = bool(checked) and self.session.recipe is not None
        if self._loop_on and self.session.loop_range is None:
            bar = self.arrangement_view.position_info(self.realtime_engine.playhead_s)[0]
            a = (bar - 1) // 4 * 4 + 1
            self.execute_console_text(f"loop {a}-{a + 3}", source="mouse")
        self._sync_loop()

    def _sync_loop(self) -> None:
        if self.is_recording:
            return  # 錄音開始時的循環範圍要維持到停止
        rng = self.session.loop_range if self.session.recipe is not None else None
        on = self._loop_on and rng is not None
        if on:
            try:
                self.realtime_engine.set_loop(self._bar_start_s(rng[0]), self._bar_start_s(rng[1] + 1))
            except Exception as exc:
                self._append_log(f"[WARN] 無法設定循環播放：{exc}")
                on = False
        if not on:
            self._loop_on = False
            self.realtime_engine.set_loop(None)
        self.transport_bar.loop_btn.setChecked(on)

    # ── 錄音設定與試彈 ────────────────────────────────────────────────────────
    def build_rec_menu(self) -> QMenu:
        cur = rec_settings()
        menu = QMenu(self)

        def run(text: str) -> None:
            self.execute_console_text(text, source="mouse")

        def check(m: QMenu, label: str, on: bool, fn: Callable[[], Any]) -> QAction:
            a = m.addAction(label)
            a.setCheckable(True)
            a.setChecked(on)
            a.triggered.connect(lambda _c=False: fn())
            return a

        dev = menu.addMenu("輸入裝置")
        check(dev, "系統預設", cur["input"] is None, lambda: run("rec input default"))
        for name in input_device_names():
            check(dev, name, cur["input"] == name, lambda n=name: run(f'rec input "{n}"'))
        keys = menu.addMenu("MIDI 鍵盤")
        check(keys, "第一個接上的", cur["midi"] is None, lambda: run("rec midi default"))
        for name in midi_input_names():
            check(keys, name, cur["midi"] == name, lambda n=name: run(f'rec midi "{n}"'))
        ch = menu.addMenu("聲道")
        for mode, label in zip(CHANNEL_MODES, ("立體聲", "只取左", "只取右", "單聲道")):
            check(ch, label, cur["channels"] == mode, lambda v=mode: run(f"rec channels {v}"))
        check(menu, "監聽輸入（請戴耳機）", bool(cur["monitor"]), lambda: run(f"rec monitor {'off' if cur['monitor'] else 'on'}"))
        menu.addAction(f"延遲微調（{float(cur['offset_ms']):g} 毫秒）…", self._ask_offset)
        menu.addSeparator()
        label = "試彈（MIDI 鍵盤）" + ("：準備中…" if self._live_worker is not None else "")
        a = check(menu, label, self._live_track is not None, lambda: self._set_live(self._live_track is None))
        a.setEnabled(self._live_worker is None and self.session.recipe is not None)
        return menu

    def _open_rec_menu(self) -> None:
        btn = self.transport_bar.menu_btn
        self.build_rec_menu().exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _ask_offset(self) -> None:
        val, ok = QInputDialog.getDouble(self, "延遲微調", "毫秒（正值＝錄音往前移）", float(rec_settings()["offset_ms"]), -500.0, 500.0, 1)
        if ok:
            self.execute_console_text(f"rec offset {val:g}", source="mouse")

    def _set_live(self, on: bool) -> None:
        if not on:
            if self._live_track is not None:
                self._live_track = None
                self.record_controller.set_live(None)
            return
        arm = self.session.rec_state["arm"] if self.session.recipe is not None else None
        if arm is None:
            self._report_user_error("試彈前請先備錄一條 MIDI 或鼓軌")
            return
        if self.is_task_running() or self.is_recording or self._live_worker is not None:
            self._report_user_error("目前忙碌中，稍後再打開試彈")
            return
        worker = _LiveBankWorker(self.session, arm, self)
        worker.done.connect(self._on_live_bank)
        self._live_worker = worker
        self._set_task_status("試彈音色準備中…")
        worker.start()

    def _on_live_bank(self, track: str, result: Any, err: str) -> None:
        worker, self._live_worker = self._live_worker, None
        if worker is not None:
            worker.wait()
            worker.deleteLater()
        if result is None:
            self._report_user_error(f"無法打開試彈：{err}")
            return
        if self.session.recipe is None or self.session.rec_state["arm"] != track:
            return
        eng = self.realtime_engine
        try:
            if eng.n_samples <= 0:
                eng.sample_rate = int(self.session.recipe["project"]["sample_rate"])
            self.record_controller.set_live(track, *result)
        except Exception as exc:
            self.record_controller.set_live(None)
            self._report_user_error(f"無法打開試彈：{exc}")
            return
        self._live_track = track
        self._set_task_status(f"試彈已打開：{track}", state="ready")

    def _on_add_track_clicked(self) -> None:
        if self.session.recipe is None:
            return
        rec = self.session.recipe
        groups = list(dict.fromkeys([str(t.get("group", "other")) for t in rec["tracks"]] + ["strings", "brass", "woodwind", "percussion", "keys", "other"]))
        cmd = fx_dialogs.ask_new_track(self, groups, [p.name for p in plugin_scan.known(plugin_scan.INSTRUMENT)])
        if cmd:
            self.execute_console_text(cmd, source="mouse")

    def _on_add_bus_clicked(self) -> None:
        if self.session.recipe is None:
            return
        name = fx_dialogs.ask_text(self, "新增匯流排", "名稱（不含空白）")
        if name:
            self.execute_console_text(f"bus add {name}", source="mouse")

    def _on_group_gain_changed(self, group_name: str, val: float) -> None:
        if self.session.recipe is None:
            return
        self.execute_console_text(f"set group {group_name} {val:.2f}", source="mouse")

    def _on_master_mode_changed(self, mode: str) -> None:
        if self.session.recipe is None:
            return
        self.execute_console_text(f"set master mode {mode}", source="mouse")

    def _on_tp_target_changed(self, val: float) -> None:
        if self.session.recipe is None:
            return
        self.execute_console_text(f"set master tp_target {val:.2f}", source="mouse")

    # ── 介面狀態機（空狀態 / 已打開未渲染 / 已渲染可播放 / 即時層失敗） ───────
    def _update_ui_state(self) -> None:
        recipe = self.session.recipe
        has_project = recipe is not None
        stems_ready = has_project and (self._stems_ready or self.realtime_engine.n_samples > 0)
        rt_failed = bool(has_project and not stems_ready and self._realtime_load_error)

        self.main_stack.setCurrentIndex(1 if has_project else 0)
        self.unrendered_banner.setVisible(has_project and not stems_ready and not rt_failed)
        song = ((recipe or {}).get("ui") or {}).get("song") or {}
        empty = bool(song) and not any((song.get("versions") or {}).values())  # 段落排好了，一個音都還沒寫
        self.unrendered_label.setText(NO_NOTES if empty else NO_SOUND)
        self.unrendered_run_btn.setText("寫成歌" if empty else "產生聲音")
        self.transport_bar.set_open(has_project)

        recording = self.is_recording
        for w in (self.play_btn, self.pause_btn, self.stop_btn, self.seek_slider):
            w.setEnabled(stems_ready or recording)
        if has_project and not rt_failed and recipe.get("tracks"):
            self.play_btn.setEnabled(True)  # 還沒有聲音時，按播放會先算好再播
        self.transport_bar.rec_btn.setEnabled(has_project)
        self.transport_bar.loop_btn.setEnabled(has_project and not recording)
        self.play_btn.setToolTip(
            f"播放準備失敗：{self._realtime_load_error}" if rt_failed else "播放／暫停（空白鍵）"
        )

        # A/B 比較按鈕狀態與提示
        has_ref = self.realtime_engine.has_ab_reference
        if not has_ref:
            self.ab_btn.setEnabled(False)
            if self.ab_btn.isChecked():
                self.ab_btn.blockSignals(True)
                self.ab_btn.setChecked(False)
                self.ab_btn.blockSignals(False)
                self.realtime_engine.set_ab_mode("A")
            self.transport_bar.set_ab_mode_display("A")
            self.ab_btn.setToolTip(
                f"參考音檔打不開：{self._ab_ref_error}" if self._ab_ref_error else "此專案沒有參考音檔"
            )
        else:
            self.ab_btn.setEnabled(stems_ready)
            ref_name = self.realtime_engine.ab_reference_path.name if self.realtime_engine.ab_reference_path else "參考音檔"
            gain_db = self.realtime_engine.ab_gain_db
            self.ab_btn.setToolTip(
                f"切換 A（即時混音）／ B（參考：{ref_name}，預聽響度對齊 {gain_db:+.1f} dB，不影響輸出）"
            )
            self.transport_bar.set_ab_mode_display("B" if self.ab_btn.isChecked() else "A")

        self.ab_btn.setVisible(has_ref or bool(self._ab_ref_error))
        self.bookmark_combo.setEnabled(has_project)
        self.import_wav_btn.setEnabled(has_project)
        self.transport_bar.add_midi_btn.setEnabled(has_project)
        self.transport_bar.tap_btn.setEnabled(has_project and not recording)

        if has_project:
            name = str((recipe.get("project") or {}).get("name") or "未命名專案")
            unsaved = self.session.unsaved
            self.project_badge.setText(f"{name}　•" if unsaved else name)
            self.project_badge.setToolTip(f"{name}\n還有沒存的修改（Ctrl+S 存檔）" if unsaved else name)
            self.setWindowTitle(f"{name}{' *' if unsaved else ''} - Eunomos")
        if not has_project:
            self.project_badge.setText("還沒有打開專案")
            self.transport_bar.set_state_pill("empty", "還沒有歌")
        elif rt_failed:
            self.transport_bar.set_state_pill(
                "error",
                "不能播放",
                f"已完成渲染並更新量表，但播放準備失敗：{self._realtime_load_error}",
            )
        elif not stems_ready:
            self.transport_bar.set_state_pill("unrendered", "還沒有聲音")
        else:
            self.transport_bar.set_state_pill("ready", "可以播放")

    def _refresh_recent_projects(self) -> None:
        self.recent_list.clear()
        try:
            cfg = load_assets_config(self.config_path)
            recents = cfg.get("recent_projects") or []
        except Exception:
            recents = []
        if not recents:
            placeholder = QListWidgetItem("還沒有專案")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent_list.addItem(placeholder)
            return
        for p in recents:
            item = QListWidgetItem(str(p))
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            self.recent_list.addItem(item)

    def _on_recent_item_clicked(self, item: QListWidgetItem) -> None:
        proj_path = item.data(Qt.ItemDataRole.UserRole)
        if proj_path:
            self.execute_console_text(f'load "{proj_path}"', source="mouse")

    # ── 介面同步（Recipe -> GUI） ─────────────────────────────────────────────
    def sync_ui_from_recipe(self, rebuild_strips: bool = False) -> None:
        self._refresh_history()
        recipe = self.session.recipe
        self.command_console.set_project(recipe)
        if recipe is None:
            self.arrangement_view.load_project(None, None)
            self.transport_bar.set_key("")
            self._update_ui_state()
            return

        tracks = recipe.get("tracks", [])
        self.mixer_panel.set_project_dir(self.session._project_dir())
        self.mixer_panel.sync_tracks(
            tracks, rebuild=rebuild_strips, buses=[b for b in self.session.buses if b.get("kind") == "aux"]
        )
        self.arrangement_view.sync_mix(tracks)
        self.master_panel.sync_from_recipe(recipe, version=int(getattr(self.session, "version", 0)))
        self.mixer_panel.master_strip.set_ceiling(float(self.master_panel.tp_target_spin.value()))
        self.mixer_panel.set_armed(self.session.rec_state["arm"])
        if rebuild_strips:
            self.arrangement_view.load_project(recipe, self.session.midi_path)
            self.arrangement_view.sync_mix(tracks)
            self.transport_bar.set_time_signature(self.arrangement_view.time_signature)
        scale = (recipe.get("ui") or {}).get("scale") or {}
        self.transport_bar.set_key(f"{scale['root']} {MODE_NAMES.get(scale['mode'], scale['mode'])}" if scale.get("root") else "")
        self.chat.sync()
        self._refresh_bookmarks(recipe)
        self._update_ui_state()

    def _refresh_bookmarks(self, recipe: dict[str, Any]) -> None:
        self.bookmark_combo.blockSignals(True)
        self.bookmark_combo.clear()
        tmap = self.arrangement_view.tempo_map
        bpb = self.arrangement_view.beats_per_bar
        for sec in recipe.get("sections", []):
            name = sec.get("name", "")
            if "start_s" in sec:
                start_s = float(sec["start_s"])
            elif tmap is not None and "bar_start" in sec:
                start_s = tmap.tick_to_seconds(max(0, int(sec["bar_start"]) - 1) * tmap.ticks_per_beat * bpb)
            else:
                start_s = max(0.0, float(int(sec.get("bar_start", 1)) - 1) * bpb * 0.5)
            self.bookmark_combo.addItem(f"{name} ({start_s:.1f}s)", start_s)
        self.bookmark_combo.blockSignals(False)

    def _sync_audio_realtime(self) -> None:
        """clip／audio／undo 之後讓即時層跟上音訊軌：換軌上乾聲、新軌加槽；長度變了或軌被移除就整個重載。"""
        st, rec, eng = self.session._stem_state, self.session.recipe, self.realtime_engine
        if st is None or rec is None or eng.n_samples <= 0:
            return
        ids = {t["id"] for t in rec["tracks"]}
        try:
            if any(t not in ids for t in eng.track_ids) or any(
                st["stems"][t].shape[1] != eng.n_samples for t in self.session.audio_tracks if t in st["stems"]
            ):
                self._reload_realtime_if_stems_ready()
                return
            for t in self.session.audio_tracks:
                if t in st["stems"] and not eng.update_track_stem(rec, t, st["stems"][t]):
                    self._reload_realtime_if_stems_ready()
                    return
        except Exception as exc:
            self._append_log(f"[ERR] 即時層更新音訊軌失敗：{type(exc).__name__}: {exc}")

    def _reload_realtime_if_stems_ready(self) -> None:
        if self.session.recipe is None or self.session._stem_state is None:
            return
        stems = self.session._stem_state["stems"]
        scalar = 1.0
        if self.session._last_mix_result and "master_info" in self.session._last_mix_result:
            scalar = float(self.session._last_mix_result["master_info"].get("linear_gain_scalar", 1.0))
        self.realtime_engine.load_project_stems(
            stems=stems,
            recipe=self.session.recipe,
            reverb_host=self.session._reverb_host,
            master_gain_scalar=scalar,
            fx_ctx=self.session._fx_context(),
        )
        self._stems_ready = True

    def _refresh_meters_from_session(self) -> None:
        res = self.session._last_mix_result
        if not res:
            self.master_panel.clear_meters()
            self.mixer_panel.master_strip.set_tp(None)
            self._last_mix_lufs = None
            self.transport_bar.set_loudness(None, None)
            return
        minfo = res.get("master_info") or {}
        eb = minfo.get("wav_ebur128") or minfo.get("mp3_ebur128") or {}
        lufs_val = eb.get("I", eb.get("I_LUFS", minfo.get("lufs_after")))
        lra_val = eb.get("LRA", eb.get("LRA_LU"))
        tp_val = eb.get("TP", eb.get("TP_dBTP", minfo.get("tp_after_dbtp")))
        if (lufs_val is None or tp_val is None) and res.get("wav_path") and Path(res["wav_path"]).is_file():
            try:
                from eunomos.engine.measure import lufs as measure_lufs, true_peak_db

                arr, sr_m = _load_wav_stereo(Path(res["wav_path"]))
                if lufs_val is None:
                    lufs_val = measure_lufs(arr.T, sr_m)
                if tp_val is None:
                    tp_val = true_peak_db(arr.T)
            except Exception:
                pass
        if lra_val is None and res.get("wav_path") and Path(res["wav_path"]).is_file():
            try:
                from eunomos.engine.measure import ebur128

                eb_now = ebur128(Path(res["wav_path"]), ffmpeg=self.session.ffmpeg)
                lra_cand = eb_now.get("LRA_LU", eb_now.get("LRA"))
                if isinstance(lra_cand, (int, float)):
                    lra_val = lra_cand
            except Exception:
                pass

        self._last_mix_lufs = float(lufs_val) if isinstance(lufs_val, (int, float)) else None
        self.lufs_bar.set_value(self._last_mix_lufs)
        self.tp_bar.set_value(float(tp_val) if isinstance(tp_val, (int, float)) else None)
        self.mixer_panel.master_strip.set_tp(float(tp_val) if isinstance(tp_val, (int, float)) else None)
        self.lra_bar.set_value(float(lra_val) if isinstance(lra_val, (int, float)) else None)

        self.transport_bar.set_loudness(self._last_mix_lufs, float(tp_val) if isinstance(tp_val, (int, float)) else None)
        self._refresh_wave(res.get("wav_path"))

        sec_rep = res.get("sections_report") or {}
        self.master_panel.populate_sections(sec_rep.get("sections") or [])

    def _refresh_wave(self, path: Any) -> None:
        if path and Path(path).is_file() and self._wave_of != (str(path), Path(path).stat().st_mtime):
            self._wave_of = (str(path), Path(path).stat().st_mtime)
            self.seek_slider.set_peaks(wave_peaks(Path(path)))

    # ── 切換畫面 ───────────────────────────────────────────────────────────────
    def show_view(self, view: str) -> None:
        """arrange：編曲加混音台；mix：混音台加母帶；roll／steps：在中間編輯一條軌道的音符。"""
        self.transport_bar.views.select(view)
        if view in ("roll", "steps"):
            self.view_stack.setCurrentWidget(self.editor_host)
            tid = self._editor_track(view)
            if tid is None:
                self._close_editor()
                return
            dlg = self._open_piano_rolls[0] if self._open_piano_rolls and self._open_piano_rolls[0].track_id == tid else self.open_piano_roll(tid)
            if dlg is not None:
                dlg.show_step_view() if view == "steps" else dlg.show_roll_view()
            return
        self._close_editor()
        self.view_stack.setCurrentIndex(0)
        self.arrangement_view.setVisible(view == "arrange")
        self.master_panel.setVisible(view == "mix")

    def _editor_track(self, view: str) -> str | None:
        """捲簾用選取的軌道，沒有選就用第一條；鼓格優先找鼓。"""
        tracks = [t for t in (self.session.recipe or {}).get("tracks", []) if t["instrument_type"] in ("sound", "vst3", "sampler")]
        ids = [t["id"] for t in tracks]
        if view == "steps":
            drums = [t["id"] for t in tracks if t["instrument_type"] == "sampler" or t.get("sound") == "drums" or t.get("group") == "percussion"]
            ids = drums or ids
        picked = self._editor_picked or self.arrangement_view.selected_track
        return picked if picked in ids else ids[0] if ids else None

    def _close_editor(self) -> None:
        rolls, self._open_piano_rolls = self._open_piano_rolls, []
        for dlg in rolls:
            dlg.reject()
            self.editor_host.layout().removeWidget(dlg)
            dlg.deleteLater()
        self.editor_empty.show()

    # ── 鋼琴捲簾打開（可編輯；編輯指令以滑鼠來源執行並回顯） ──────────────────────────────────────────────────
    def open_piano_roll(self, track_id: str, part: int | None = None) -> PianoRollDialog | None:
        """part：單獨打開第幾段（0 起算），-1 是整首，沒說就維持上次看的那一段。"""
        lane = self.arrangement_view.get_lane(track_id)
        if lane is None:
            return None
        self._close_editor()
        dlg = PianoRollDialog(
            track_id=lane.track_id,
            notes=lane.notes,
            length_s=self.arrangement_view.length_s,
            tempo_map=self.arrangement_view.tempo_map,
            beats_per_bar=self.arrangement_view.beats_per_bar,
            group_name=f"{lane.group_name}/{lane.track_id}",
            theme_manager=self.theme_manager,
            parent=self,
            session=self.session,
            executor=lambda text: self.execute_console_text(text, source="mouse"),
        )
        dlg.seek_requested.connect(self._on_seek_seconds)
        dlg.piano_roll.heard.connect(self._hear_note)
        dlg.piano_roll.asked.connect(self._on_roll_asked)
        dlg.piano_roll.set_busy(self.is_task_running())
        self._tune_note_sound(track_id)
        dlg.set_playhead_s(self.realtime_engine.playhead_s)
        dlg.finished.connect(lambda _res, d=dlg: self._remove_piano_roll(d))
        self._open_piano_rolls.append(dlg)
        self._editor_picked = track_id
        dlg.setWindowFlags(Qt.WindowType.Widget)
        dlg.stack.currentChanged.connect(
            lambda _i, d=dlg: self.transport_bar.views.select("steps" if d.stack.currentWidget() is d.step_seq else "roll")
        )
        self.editor_host.layout().addWidget(dlg, 1)
        self.editor_empty.hide()
        self.view_stack.setCurrentWidget(self.editor_host)
        self.transport_bar.views.select("steps" if dlg.stack.currentWidget() is dlg.step_seq else "roll")
        dlg.show()
        self._editor_part = self._editor_part if part is None else part
        dlg.piano_roll.open_section(self._editor_part)
        dlg.piano_roll.section_opened.connect(lambda i: setattr(self, "_editor_part", i))
        return dlg

    def _on_roll_asked(self, script: str, said: str) -> None:
        """在捲簾請 AI 改：話和結果一樣寫在右邊的對話裡。"""
        if said:
            self.chat.me(said)
        self._on_chat_command(script)

    # ── 在捲簾點音符時，用那一軌的樂器彈出來 ──
    def _tune_note_sound(self, track_id: str) -> None:
        if isinstance(self.audio_backend, NullAudioBackend):
            return
        if self._note_sound is None:
            self._note_sound = KeySound(self)
        tr = next((t for t in (self.session.recipe or {}).get("tracks", []) if t["id"] == track_id), {})
        same_rate = (self.session.recipe or {}).get("project", {}).get("sample_rate", KEY_SR) == KEY_SR
        if tr.get("instrument_type") in ("sound", "sampler") and same_rate:
            tag = (track_id, tr.get("sound"), json.dumps(tr.get("sampler"), sort_keys=True))
            self._note_sound.use(tag, lambda: self.session.live_bank(track_id))
        else:
            self._note_sound.use("piano")  # 外部插件要打開才有聲音，太慢，先用鋼琴代替

    def _hear_note(self, pitch: int, vel: int) -> None:
        if self._note_sound is not None:
            self._note_sound.on(pitch, vel) if vel else self._note_sound.off(pitch)

    def _remove_piano_roll(self, dlg: PianoRollDialog) -> None:
        if dlg in self._open_piano_rolls:
            self.show_view("arrange")  # 使用者自己關掉（Esc）

    # ── 播放控制與互動回呼 ────────────────────────────────────────────────────
    def _on_play(self) -> None:
        # 播放鍵兼任暫停：播放中再按一次即暫停
        if self.is_recording:
            self.stop_recording()
        elif self.realtime_engine.is_playing:
            self.realtime_engine.pause()
        elif self.session.recipe is not None and self.session._stem_state is None:
            self._render_then_play()
        else:
            self.realtime_engine.play()

    def _render_then_play(self) -> None:
        """音符改過之後，先把改到的軌重新演奏一遍，再從原來的地方播。沒改到的軌直接用算好的。"""
        at = self.realtime_engine.playhead_s
        if self.run_command_async("render", source="mouse") is not None:
            self._play_from = at

    def _on_space(self) -> None:
        w = QApplication.focusWidget()
        if isinstance(w, QAbstractButton) and w.focusPolicy() == Qt.FocusPolicy.TabFocus:
            w.click()  # 用 Tab 走到的按鈕，空白鍵仍然是按下它
        elif self.play_btn.isEnabled():
            self._on_play()

    def _on_pause(self) -> None:
        if self.is_recording:
            self.stop_recording()
        else:
            self.realtime_engine.pause()

    def _on_stop(self) -> None:
        if self.is_recording:
            self.stop_recording()
        self.realtime_engine.stop()
        self.seek_slider.setValue(0)
        self.arrangement_view.set_playhead_s(0.0)
        for pr in list(self._open_piano_rolls):
            pr.set_playhead_s(0.0)

    def _on_seek_released(self, slider_val: int) -> None:
        dur = self.realtime_engine.duration_s
        if dur > 0:
            self._on_seek_seconds(dur * (slider_val / 1000.0))

    def _on_seek_seconds(self, sec: float) -> None:
        self.realtime_engine.seek(float(sec))
        self.arrangement_view.set_playhead_s(float(sec))
        for pr in list(self._open_piano_rolls):
            pr.set_playhead_s(float(sec))

    def _on_ab_toggled(self, checked: bool) -> None:
        mode = "B" if checked else "A"
        self.realtime_engine.set_ab_mode(mode)
        self.transport_bar.set_ab_mode_display(mode)

    def _on_bookmark_selected(self, idx: int) -> None:
        sec_s = self.bookmark_combo.itemData(idx)
        if sec_s is not None:
            self._on_seek_seconds(float(sec_s))

    def _on_transport_command(self, text: str) -> None:
        if _is_long_command_script(text):
            self.run_command_async(text, source="mouse")
        else:
            self.execute_console_text(text, source="mouse")
            self._sync_metronome()  # 指令失敗時把按鈕狀態拉回

    def _on_midi_dialog(self, fresh: bool) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打開 MIDI 檔" if fresh else "加入 MIDI 檔", "", "MIDI (*.mid *.midi)")
        if path:
            self.execute_console_text(f'midi {"open" if fresh else "add"} "{path}"', source="mouse")

    def _on_export_dialog(self) -> None:
        if self.session.recipe is None:
            self._report_user_error("還沒有歌可以輸出")
            return
        folder = self.session.renders_dir / safe_name(self.session.recipe["project"]["name"])
        cmd = fx_dialogs.ask_export(self, max(1, len(self.arrangement_view.canvas._bar_ts)), str(folder))
        if cmd:
            self._on_transport_command(cmd)

    def _on_value_clicked(self, what: str) -> None:
        """資訊列上的速度、調性、拍號：按一下就能改。"""
        if self.session.recipe is None or self.is_recording:
            return
        if what == "tempo":
            v, ok = QInputDialog.getDouble(self, "速度", "每分鐘幾拍", round(self.session.main_bpm(), 1), 20.0, 300.0, 1)
            if ok:
                self.execute_console_text(f"tempo set 1.1 {v:g}", source="mouse")
        elif what == "timesig":
            sigs = ["2/4", "3/4", "4/4", "5/4", "6/4", "7/4", "3/8", "6/8", "7/8", "9/8", "12/8"]
            now = self.transport_bar.sig_value.text()
            v, ok = QInputDialog.getItem(self, "拍號", "從第 1 小節起", sigs, sigs.index(now) if now in sigs else 2, False)
            if ok and v != now:
                self.execute_console_text(f"timesig set 1 {v}", source="mouse")
        else:
            scale = ((self.session.recipe.get("ui") or {}).get("scale")) or {"root": "C", "mode": "major"}
            at = NOTE_NAMES.index(scale["root"]) if scale["root"] in NOTE_NAMES else 0
            song = self.session.song is not None
            v, ok = QInputDialog.getItem(self, "調性", "整首歌移到" if song else "主音", list(NOTE_NAMES), at, False)
            if not ok:
                return
            by = (NOTE_NAMES.index(v) - at + 6) % 12 - 6
            if song and by:  # 有歌就真的移調，往近的那邊走
                self.run_command_async(f"song move {by:+d}\nrun", source="mouse")
            elif not song:
                self.execute_console_text(f"scale {v} {scale['mode']}", source="mouse")

    def _talking(self) -> bool:
        """正在聊一首還沒排成段落的新歌。"""
        flow = self.session.flow
        return flow is not None and flow.step != "plan" and bool(flow.talk.log)

    def _on_save(self) -> None:
        """Ctrl+S：打開的歌和聊到一半的想法都存。想法第一次存的時候問名字。"""
        if self.is_task_running():
            self._report_user_error("正在寫，等這一步做完再存檔")
            return
        if self.session.recipe is not None:
            self.execute_console_text("save", source="mouse")
        if self._talking():
            self._keep_idea(ask=not self.session.flow.name)

    def _keep_idea(self, ask: bool) -> None:
        name = ""
        if ask:
            name, ok = QInputDialog.getText(self, "把想法存起來", "取個名字", text=self.session.flow.title())
            if not ok:
                return
        self._on_chat_command(f"song keep {quote(name.strip())}" if name.strip() else "song keep")

    def _on_open_idea(self) -> None:
        names = self.session.kept_ideas()
        if not names:
            self._report_user_error("還沒有存過想法。跟 Eunomos 聊想法的時候按 Ctrl+S，就會存在這裡")
            return
        name, ok = QInputDialog.getItem(self, "打開想法", "接著做哪一個", names, 0, False)
        if ok:
            self._on_chat_command(f"song open {quote(name)}")

    def _on_save_as(self) -> None:
        if self.session.recipe is None:
            if self._talking():
                self._keep_idea(ask=True)
            return
        name, ok = QInputDialog.getText(self, "另存新檔", "新的名字", text=f"{self.session.recipe['project']['name']} 2")
        if ok and name.strip():
            self.execute_console_text(f"save as {quote(name.strip())}", source="mouse")

    def _on_rename(self) -> None:
        if self.session.recipe is None:
            return
        name, ok = QInputDialog.getText(self, "改歌名", "歌名", text=str(self.session.recipe["project"]["name"]))
        if ok and name.strip():
            self.execute_console_text(f"rename {quote(name.strip())}", source="mouse")

    def _open_folder(self, folder: str) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _on_tempo_tapped(self, bpm: float) -> None:
        """打出來的速度套用在播放頭所在的那一段。"""
        m = self.session.edit_model
        if self.session.recipe is None or m is None:
            self._report_user_error("先打開一首歌，才能改速度")
            return
        tick = m.seconds_to_tick(self.realtime_engine.playhead_s)
        at = 0 if self.session.breathing() else [t for t, _ in m.tempo_events() if t <= tick][-1]
        self.execute_console_text(f"tempo set {m.format_position(at)} {bpm:g}", source="mouse")

    def _on_new_dialog(self) -> None:
        cmd = fx_dialogs.ask_new_project(self, list_templates(), str(self.session.workspace_dir / "projects"))
        if cmd:
            self.execute_console_text(cmd, source="mouse")

    def _sync_metronome(self) -> None:
        """讓走帶鈕與即時層跟上 recipe.ui 的節拍器設定與目前速度地圖。"""
        if self.is_recording:
            return  # 錄音中的節拍器由錄音流程準備（含專案結尾之後）
        rec = self.session.recipe
        ui = (rec or {}).get("ui") or {}
        on, countin = bool(ui.get("metronome")), int(ui.get("countin", 0))
        self.transport_bar.set_metronome(on, countin)
        eng = self.realtime_engine
        model = None
        if (on or countin) and eng.n_samples > 0:
            try:
                model = self.session.edit_model
            except Exception as exc:
                self._append_log(f"[WARN] 節拍器無法讀取速度地圖：{exc}")
        if model is None:
            eng.set_metronome(None, [], False, 0)
            return
        cache = self._click_cache
        if cache is None or cache[0] is not model or cache[1] != eng.n_samples:
            cache = self._click_cache = (model, eng.n_samples, render_clicks(model, eng.sample_rate, eng.n_samples))
        eng.set_metronome(cache[2][0], cache[2][1], on, countin)

    def _on_load_dialog(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "選擇專案資料夾")
        if d:
            self.execute_console_text(f'load "{d}"', source="mouse")

    def _on_import_wav_dialog(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "選擇錄音", "", AUDIO_FILTER)
        if f:
            self.import_wav_file(Path(f))

    def _on_preset_dialog(self) -> None:
        dlg = PresetCaptureDialog(
            presets_dir=self.session.presets_dir or ensure_shared_presets_dir(),
            host_kind=self.session.host_kind,
            parent=self,
        )
        if dlg.exec() and dlg.saved_path is not None:
            self._append_log(f"[OK] 已擷取插件預設：{dlg.saved_path}")

    def _refresh_transport_and_peaks(self) -> None:
        dur = self.realtime_engine.duration_s
        pos = self.realtime_engine.playhead_s
        self.transport_bar.set_timecode(pos, dur)
        bar, beat, tick, bpm = self.arrangement_view.position_info(pos)
        self.transport_bar.set_position_info(bar, beat, tick, bpm)
        self.transport_bar.set_playing(self.realtime_engine.is_playing)
        rc = self.record_controller
        if rc.recorder is not None:
            r = rc.recorder
            self.transport_bar.set_recording(True, max(0.0, (r.end_u - r.start) / r.sr), rc.input_peak_db)
        if dur > 0 and not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(int(round(1000.0 * pos / dur)))
        self._update_meters()
        self.arrangement_view.set_playhead_s(pos)
        for pr in list(self._open_piano_rolls):
            pr.set_playhead_s(pos)

    def _update_meters(self) -> None:
        """電平表：播放中讀即時混音層（NullAudioBackend 下由已渲染分軌在播放頭位置推得），停止後自然回落。"""
        eng = self.realtime_engine
        if eng.is_playing and eng.n_samples > 0:
            lv = eng.peek_levels(0.05)
            self.mixer_panel.update_levels(lv["tracks"], lv["master"], lv.get("tracks_rms"), lv.get("master_rms"))
            self._meters_idle = False
            now = time.monotonic()
            if now - self._lufs_t >= 1.0:  # 短期 LUFS（3 秒窗）每秒更新一次，省 CPU
                self._lufs_t = now
                self.mixer_panel.master_strip.set_lufs(short_term_lufs(eng.peek_master_window(3.0), eng.sample_rate))
            if self.master_panel.isVisible():
                self.master_panel.spectrum.feed(eng.peek_master_window(0.2), eng.sample_rate)
        elif not self._meters_idle:
            self.mixer_panel.reset_meters()
            self.mixer_panel.master_strip.set_lufs(None)
            self._meters_idle = self.master_panel.spectrum.rest() and self.mixer_panel.meters_at_floor()

    def _refresh_terminal_history_path(self) -> None:
        """終端機歷史存在工作區（最近 500 筆）。"""
        self.command_console.set_history_path(Path(self.session.workspace_dir) / "terminal_history.txt")

    def _append_log(self, text: str) -> None:
        self.command_console.append_log(text)

    def _on_asset_wizard(self) -> None:
        dlg = SettingsDialog(self.config_path, self.theme_manager, self)
        if dlg.exec():
            self.apply_assets_config(dlg.config)

    def apply_assets_config(self, cfg: dict[str, Any]) -> None:
        """將設定即時套用到目前執行中的工作階段（無須重啟）。"""
        self.session.presets_dir = Path(cfg["presets_dir"]) if cfg.get("presets_dir") else None
        self.session.set_folders(cfg.get("projects_dir"), cfg.get("output_dir"))
        self.session.ffmpeg = cfg.get("ffmpeg_path") or "ffmpeg"
        ws_val = str(cfg.get("workspace_dir", "")).strip()
        if ws_val:
            try:
                old_ws = self.session.workspace_dir.resolve()
                new_ws = self.session.set_workspace_dir(Path(ws_val))
                self._refresh_terminal_history_path()
                if new_ws.resolve() != old_ws:
                    self._stems_ready = False
                    self._has_rendered_output = False
            except OSError as exc:
                self._report_user_error(f"無法切換工作區至 {ws_val}：{exc}")
                return
        self._update_ui_state()
        msg = "設定已更新"
        self._append_log(f"[OK] {msg}")
        self._set_task_status(msg, state="ready")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._ui_timer.stop()
        if self.is_recording:
            self.stop_recording()  # 關窗前把錄到的存下來
        if self._live_worker is not None:
            self._live_worker.wait()
            self._live_worker = None
        self._set_live(False)
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self._set_task_status("正在停下手上的工作…")
            for _ in range(100):  # 最多等 20 秒；模型關掉以後，等它回答的工作馬上就會停
                if self._active_worker is None or self._active_worker.wait(200):
                    break
                self.session.runtime.halt()
        self._save_quietly()
        self.chat.setup.stop()
        self._close_editor()
        if self._note_sound is not None:
            self._note_sound.close()
        if self._hum is not None:
            self._hum.close()
        if self._guide is not None:
            self._guide.close()
        self.realtime_engine.stop()
        self.session.runtime.stop()
        super().closeEvent(event)

    @property
    def stuck(self) -> bool:
        """關窗以後背景工作還停不下來。東西都存好了，直接結束程式就好。"""
        return self._active_worker is not None and self._active_worker.isRunning()
