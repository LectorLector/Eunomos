"""U3 混音小對話框：插件瀏覽器、效果參數表（含 VST3 原生介面）、新增軌道表單。

全部只收集輸入並回傳／送出「一條指令」；實際修改仍由指令層執行（source="mouse"）。
入口函式（`pick_plugin`、`ask_new_track`、`ask_text`、`ask_db`、`launch_native_editor`）可由測試 monkeypatch。
"""

from __future__ import annotations

import multiprocessing
import re
import time
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtWidgets import (
    QSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from eunomos.console.parser import quote as q
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.engine.fxchain import FX_DEFAULTS
from eunomos.engine.plugin_scan import split_ref
from eunomos.engine.synth import CHOICES, DEFAULT, PARAMS, PRESET_NAMES
from eunomos.speak import back, tr

from .plugin_browser import pick_plugin  # noqa: F401  混音台和編曲畫面從這裡用


def ask_text(parent: QWidget | None, title: str, label: str, text: str = "") -> str | None:
    val, ok = QInputDialog.getText(parent, title, label, text=text)
    val = val.strip()
    return val if ok and val else None


def ask_db(parent: QWidget | None, title: str, value: float = 0.0) -> float | None:
    val, ok = QInputDialog.getDouble(parent, title, "電平（dB）", value, -60.0, 12.0, 1)
    return float(val) if ok else None


_DYN_KINDS = ("deess", "gate", "duck")
# U8 五種效果：(最小, 最大, 步進, 小數位)
_U8_RANGES: dict[str, dict[str, tuple[float, float, float, int]]] = {
    "filter": {"hp_hz": (0, 2000, 10, 0), "hp_slope": (6, 48, 6, 0), "lp_hz": (0, 20000, 100, 0), "lp_slope": (6, 48, 6, 0)},
    "deess": {"freq_hz": (2000, 12000, 100, 0), "threshold_db": (-60, 0, 0.5, 1), "max_reduction_db": (0, 24, 0.5, 1)},
    "gate": {"threshold_db": (-80, 0, 0.5, 1), "range_db": (0, 60, 0.5, 1), "hold_ms": (0, 1000, 5, 0)},
    "duck": {"threshold_db": (-60, 0, 0.5, 1), "max_reduction_db": (0, 24, 0.5, 1), "low_hz": (0, 20000, 50, 0), "high_hz": (0, 20000, 50, 0)},
    "sat": {"drive_db": (0, 24, 0.5, 1), "mix": (0, 1, 0.05, 2)},
    "tremolo": {"rate_hz": (0.05, 20, 0.1, 2), "depth": (0, 1, 0.05, 2)},
    "autopan": {"rate_hz": (0.02, 10, 0.05, 2), "depth": (0, 1, 0.05, 2)},
    "width": {"width": (0, 2, 0.05, 2)},
    "chorus": {"rate_hz": (0.05, 10, 0.05, 2), "depth": (0, 1, 0.05, 2), "delay_ms": (1, 50, 0.5, 1), "feedback": (-0.9, 0.9, 0.05, 2), "mix": (0, 1, 0.05, 2)},
    "flanger": {"rate_hz": (0.02, 5, 0.05, 2), "depth": (0, 1, 0.05, 2), "delay_ms": (1, 10, 0.1, 1), "feedback": (-0.9, 0.9, 0.05, 2), "mix": (0, 1, 0.05, 2)},
    "phaser": {"rate_hz": (0.02, 10, 0.05, 2), "depth": (0, 1, 0.05, 2), "center_hz": (100, 8000, 50, 0), "feedback": (-0.9, 0.9, 0.05, 2), "mix": (0, 1, 0.05, 2)},
    "drive": {"drive_db": (0, 60, 0.5, 1), "tone_hz": (500, 20000, 100, 0), "level_db": (-40, 12, 0.5, 1)},
    "crush": {"bits": (2, 16, 1, 0)},
    "shift": {"semitones": (-24, 24, 1, 2)},
    "limit": {"threshold_db": (-40, 0, 0.5, 1), "release_ms": (1, 1000, 5, 0)},
    "ladder": {"cutoff_hz": (40, 18000, 50, 0), "resonance": (0, 0.95, 0.05, 2), "drive": (1, 10, 0.1, 1)},
    "peq": {"hp_hz": (20, 2000, 10, 0), "lp_hz": (1000, 20000, 100, 0), **{f"{b}_q": (0.1, 10, 0.1, 2) for b in "abc"}},
}
KIND_TITLES = {"filter": "濾波", "deess": "齒音", "gate": "閘門", "duck": "側鏈", "sat": "飽和", "tremolo": "顫音", "autopan": "左右擺動",
               "width": "立體寬度", "chorus": "合唱", "flanger": "鑲邊", "phaser": "相位", "drive": "破音", "crush": "位元壓碎", "shift": "移調",
               "limit": "限制器", "ladder": "類比低通", "peq": "七段等化"}
PARAM_LABELS = {
    "hp_hz": "低切頻率（Hz）", "hp_slope": "低切斜率（dB/oct）", "lp_hz": "高切頻率（Hz）", "lp_slope": "高切斜率（dB/oct）",
    "freq_hz": "齒音頻率（Hz）", "threshold_db": "門檻（dB）", "ratio": "比例（:1）", "max_reduction_db": "最大衰減（dB）",
    "attack_ms": "啟動（ms）", "release_ms": "釋放（ms）", "range_db": "壓低幅度（dB）", "hold_ms": "保持（ms）",
    "low_hz": "頻段下限（Hz）", "high_hz": "頻段上限（Hz）", "drive_db": "推力（dB）", "mix": "混合比例（0–1）",
    "rate_hz": "速度（Hz）", "depth": "深度（0–1）", "width": "寬度（0 單聲道，1 原樣，2 最寬）", "delay_ms": "延遲（ms）", "feedback": "回授",
    "center_hz": "中心頻率（Hz）", "tone_hz": "音色（Hz）", "level_db": "輸出（dB）", "bits": "位元數", "semitones": "半音",
    "cutoff_hz": "截止頻率（Hz）", "resonance": "共鳴（0–1）", "drive": "推力（1–10）",
    **{f"{b}_{k}": f"{n}{t}" for b, n in (("low", "低頻"), ("a", "中低頻"), ("b", "中頻"), ("c", "中高頻"), ("high", "高頻"))
       for k, t in (("freq_hz", "（Hz）"), ("gain_db", "增益（dB）"), ("q", "寬窄（Q）"))},
}
_OFF_AT_ZERO = ("hp_hz", "lp_hz", "low_hz", "high_hz")


def param_range(kind: str, name: str) -> tuple[float, float, float, int]:
    """內建效果參數的 (最小, 最大, 步進, 小數位)；也供自動化車道換算垂直軸。"""
    n = name.lower()
    if n in _U8_RANGES.get(kind, {}):
        return _U8_RANGES[kind][n]
    if kind in _DYN_KINDS and n == "attack_ms":
        return 0.1, 200.0, 0.5, 1
    if n.endswith("_freq_hz"):
        return 20.0, 20000.0, 50.0, 0
    if n in ("threshold_db",):
        return -60.0, 0.0, 0.5, 1
    if n.endswith("_db"):
        return -24.0, 24.0, 0.5, 1
    if n == "ratio":
        return 1.0, 20.0, 0.1, 1
    if n.endswith("_ms"):
        return 0.1, 2000.0, 1.0, 1
    if n == "mid_q":
        return 0.1, 10.0, 0.1, 2
    if n == "delay_s":
        return 0.0, 2.0, 0.01, 3
    if n == "feedback":
        return 0.0, 0.95, 0.05, 2
    if kind == "vst3":
        return 0.0, 1.0, 0.01, 3
    return 0.0, 1.0, 0.05, 2


# ───────────── 新增軌道表單 ─────────────
class AddTrackDialog(QDialog):
    def __init__(self, groups: list[str], plugins: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AddTrackDialog")
        self.setWindowTitle("新增軌道")
        form = QFormLayout(self)
        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("例：Harp")
        self.group_combo = QComboBox()
        self.group_combo.setEditable(True)
        self.group_combo.addItems(groups)
        self.inst_combo = QComboBox()
        for inst in INSTRUMENTS.values():
            self.inst_combo.addItem(inst.name, inst.key)
        for key, name in PRESET_NAMES.items():
            self.inst_combo.addItem(f"合成器 · {name}", f"synth {key}")
        for p in plugins:
            self.inst_combo.addItem(f"VST3 · {p}", f"vst3 {q(p)}")
        self.inst_combo.addItem("音訊軌（片段）", "audio")
        self.inst_combo.addItem("鼓（取樣器）", "drumkit")
        form.addRow("id", self.id_edit)
        form.addRow("群組", self.group_combo)
        form.addRow("樂器", self.inst_combo)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self.id_edit.textChanged.connect(self._validate)
        self._validate()

    def _validate(self) -> None:
        ok = bool(re.fullmatch(r"\S+", self.id_edit.text().strip()))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def command(self) -> str:
        grp = back(self.group_combo.currentText().strip()) or "other"
        if self.inst_combo.currentData() == "audio":
            return f"audio add {self.id_edit.text().strip()} {q(grp)}"
        if self.inst_combo.currentData() == "drumkit":
            return f"sampler add {self.id_edit.text().strip()} kit"
        return f"track add {self.id_edit.text().strip()} {q(grp)} {self.inst_combo.currentData()}"


def ask_new_track(parent: QWidget | None, groups: list[str], plugins: list[str]) -> str | None:
    dlg = AddTrackDialog(groups, plugins, parent)
    return dlg.command() if dlg.exec() else None


# ───────────── 效果參數表／原生介面 ─────────────
def _editor_main(plugin_path: str, state_in: str, state_out: str) -> None:  # 在獨立行程執行（JUCE 事件迴圈不可進 Qt 主執行緒）
    from eunomos.engine.plugin_scan import open_plugin

    path, _, name = plugin_path.partition("::")
    plug = open_plugin(path, f"::{name}")
    if state_in:
        plug.raw_state = Path(state_in).read_bytes()
    plug.show_editor()
    Path(state_out).write_bytes(plug.raw_state)


def plugin_file(path: Path | str, ref: str | None) -> str:
    """要打開的檔案；檔案裡有好幾個插件時接著寫是哪一個。"""
    return "::".join(x for x in (str(path), split_ref(ref or "")[1]) if x)


class InstrumentWindow(QObject):
    """打開一軌的樂器插件讓使用者選音色，關上之後把選好的樣子記進專案。"""

    def __init__(self, track: str, plugin_path: Path, ref: str, project_dir: Path, state_file: str | None, run: Callable[[str], None],
                 says: Callable[[str], None], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._track, self._run, self._says = track, run, says
        self._rel = f"fx_states/{re.sub(r'[^\w.-]+', '_', track)}_{time.strftime('%H%M%S')}.vstate"  # 每次存新的，復原才回得去
        self._out = Path(project_dir) / self._rel
        self._out.parent.mkdir(parents=True, exist_ok=True)
        old = Path(project_dir) / state_file if state_file else None
        self._proc = launch_native_editor(plugin_file(plugin_path, ref), str(old) if old and old.is_file() else "", str(self._out))
        self._timer = QTimer(self)
        self._timer.setInterval(400)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        says("插件視窗打開了。選好音色之後關掉視窗，就會記住")

    def _poll(self) -> None:
        if self._proc.is_alive():
            return
        self._timer.stop()
        if self._proc.exitcode == 0 and self._out.is_file():
            self._run(f"track state {q(self._track)} {q(self._rel)}")
        else:
            self._says("這個插件的視窗打不開")


def launch_native_editor(plugin_path: str, state_in: str, state_out: str):
    proc = multiprocessing.get_context("spawn").Process(target=_editor_main, args=(plugin_path, state_in, state_out), daemon=True)
    proc.start()
    return proc


SYNTH_LABELS = {
    "wave1": "波形一", "wave2": "波形二", "mix": "波形二的比例", "semi": "波形二高幾個半音", "detune": "失諧（音分）", "unison": "疊幾層", "width": "左右寬度",
    "sub": "低八度", "noise": "雜訊", "cutoff": "濾波頻率（Hz）", "reso": "共鳴", "env": "包絡推動濾波（半音）", "key": "濾波跟著音高", "attack": "起音（秒）",
    "decay": "衰減（秒）", "sustain": "延續", "release": "放開（秒）", "f_attack": "濾波起音（秒）", "f_decay": "濾波衰減（秒）", "f_sustain": "濾波延續",
    "f_release": "濾波放開（秒）", "lfo": "慢速振盪推動", "lfo_rate": "慢速振盪（Hz）", "lfo_depth": "振盪深度", "glide": "滑音（秒）", "drive": "推力",
    "mode": "發聲", "volume": "音量（dB）",
}
SYNTH_WORDS = {"sine": "正弦", "triangle": "三角", "saw": "鋸齒", "square": "方波", "pitch": "音高", "cutoff": "濾波", "volume": "音量", "poly": "可以彈和弦", "mono": "一次一個音"}
SYNTH_PAGES = (("聲音", ("wave1", "wave2", "mix", "semi", "detune", "unison", "width", "sub", "noise", "mode", "glide", "volume")),
               ("濾波", ("cutoff", "reso", "env", "key", "f_attack", "f_decay", "f_sustain", "f_release", "drive")),
               ("起伏", ("attack", "decay", "sustain", "release", "lfo", "lfo_rate", "lfo_depth")))


class SynthDialog(QDialog):
    """內建合成器的旋鈕。每次調整送出一條 `synth` 指令。"""

    def __init__(self, track: str, cfg: dict[str, Any], run: Callable[[str], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SynthDialog")
        self.setWindowTitle(f"合成器 — {track}")
        self._track, self._run, self._busy = track, run, False
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("音色"))
        self.preset = QComboBox()
        self.preset.addItem("（自己調的）", "")
        for key, name in PRESET_NAMES.items():
            self.preset.addItem(name, key)
        self.preset.activated.connect(self._pick)
        row.addWidget(self.preset, 1)
        lay.addLayout(row)
        tabs = QTabWidget()
        lay.addWidget(tabs)
        self.inputs: dict[str, QDoubleSpinBox | QComboBox] = {}
        for title, keys in SYNTH_PAGES:
            page = QWidget()
            form = QFormLayout(page)
            for k in keys:
                form.addRow(SYNTH_LABELS[k], self._input(k))
            tabs.addTab(page, title)
        self.show_values(cfg)

    def _input(self, key: str) -> QDoubleSpinBox | QComboBox:
        if key in CHOICES:
            box = QComboBox()
            for v in CHOICES[key]:
                box.addItem(SYNTH_WORDS[v], v)
            box.currentIndexChanged.connect(lambda _i, k=key, b=box: self._send(k, b.currentData()))
        else:
            _, low, high = PARAMS[key]
            box = QDoubleSpinBox()
            whole = key in ("semi", "unison", "env", "cutoff", "detune")
            box.setDecimals(0 if whole else 3 if high <= 10 and low >= 0 and high != 1 else 2)
            box.setRange(low, high)
            box.setSingleStep(100 if key == "cutoff" else 1 if whole else 0.05)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda v, k=key: self._send(k, f"{v:g}"))
        self.inputs[key] = box
        return box

    def show_values(self, cfg: dict[str, Any]) -> None:
        self._busy = True
        for k, box in self.inputs.items():
            v = cfg.get(k, DEFAULT[k])
            if isinstance(box, QComboBox):
                box.setCurrentIndex(box.findData(v))
            else:
                box.setValue(float(v))
        self._busy = False

    def _send(self, key: str, value: str) -> None:
        if not self._busy:
            self.preset.setCurrentIndex(0)
            self._run(f"synth {q(self._track)} {key}={value}")

    def _pick(self, _i: int) -> None:
        key = self.preset.currentData()
        if key:
            from eunomos.engine.synth import PRESETS

            self._run(f"synth {q(self._track)} {key}")
            self.show_values(PRESETS[key])


class FxParamDialog(QDialog):
    """效果槽參數表。每次調整（鍵入確認／拖完）送出一條 `fx set`；VST3 另有「打開插件自己的視窗」。"""

    def __init__(
        self,
        owner: str,
        slot: dict[str, Any],
        run: Callable[[str], None],
        project_dir: Path | None = None,
        plugin_path: Path | None = None,
        parent: QWidget | None = None,
        key_tracks: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FxParamDialog")
        self._owner, self._slot, self._run = owner, slot, run
        self._project_dir, self._plugin_path = project_dir, plugin_path
        self._proc = None
        name = slot.get("plugin") or slot["kind"]
        self.setWindowTitle(f"{slot.get('plugin') or KIND_TITLES.get(name, name)} — 參數")
        lay = QVBoxLayout(self)
        self.form = QFormLayout()
        lay.addLayout(self.form)
        self.spins: dict[str, QDoubleSpinBox] = {}
        params = slot.get("params") or {}
        if slot["kind"] == "vst3":
            for k, v in params.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self._add_spin(k, float(v))
            row = QHBoxLayout()
            self.free_edit = QLineEdit()
            self.free_edit.setPlaceholderText("參數名稱=值（pedalboard 屬性名）")
            self.free_btn = QPushButton("套用")
            self.free_btn.setProperty("role", "compact")
            self.free_btn.clicked.connect(self._apply_free)
            row.addWidget(self.free_edit, 1)
            row.addWidget(self.free_btn)
            lay.addLayout(row)
            self.native_btn = QPushButton("打開插件自己的視窗")
            self.native_btn.clicked.connect(self.open_native)
            lay.addWidget(self.native_btn)
        else:
            if slot["kind"] == "duck":
                self.key_combo = QComboBox()
                cur = slot.get("key")
                self.key_combo.addItems(list(key_tracks or ([cur] if cur else [])))
                self.key_combo.setCurrentIndex(self.key_combo.findText(cur or ""))
                self.key_combo.currentTextChanged.connect(lambda t: self._run(f"fx set {q(self._owner)} {self._slot['id']} key={q(t)}"))
                self.form.addRow("觸發軌", self.key_combo)
            for k, d in FX_DEFAULTS[slot["kind"]].items():
                self._add_spin(k, float(params.get(k, d)))
        self.note = QLabel("")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

    def _add_spin(self, key: str, value: float) -> None:
        lo, hi, step, dec = param_range(self._slot["kind"], key)
        sp = QDoubleSpinBox()
        sp.setRange(min(lo, value), max(hi, value))
        sp.setSingleStep(step)
        sp.setDecimals(dec)
        sp.setKeyboardTracking(False)
        if key in _OFF_AT_ZERO:
            sp.setSpecialValueText("關")
        sp.setValue(value)
        sp.valueChanged.connect(lambda v, k=key: self._set(k, v))
        self.spins[key] = sp
        self.form.addRow(PARAM_LABELS.get(key, key) if self._slot["kind"] in _U8_RANGES else key, sp)

    def _set(self, key: str, value: float) -> None:
        self._run(f"fx set {q(self._owner)} {self._slot['id']} {key}={value:g}")

    def _apply_free(self) -> None:
        txt = self.free_edit.text().strip()
        if "=" in txt:
            self._run(f"fx set {q(self._owner)} {self._slot['id']} {txt}")

    def open_native(self) -> None:
        if self._plugin_path is None or self._project_dir is None:
            self.note.setText("打不開插件自己的視窗（找不到插件檔或專案還沒打開或存檔），請改用上方參數表。")
            return
        d = Path(self._project_dir) / "fx_states"
        d.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w.-]+", "_", f"{self._owner}_{self._slot['id']}")
        rel = f"fx_states/{safe}.vstate"
        out = Path(self._project_dir) / rel
        state_in = out if out.is_file() else (Path(self._project_dir) / self._slot["state_file"] if self._slot.get("state_file") else None)
        try:
            self._proc = launch_native_editor(plugin_file(self._plugin_path, self._slot.get("plugin")), str(state_in) if state_in and Path(state_in).is_file() else "", str(out))
        except Exception as exc:
            self.note.setText(f"打不開插件自己的視窗（{exc}），請改用上方參數表。")
            return
        self._rel = rel
        self.native_btn.setEnabled(False)
        self.note.setText("插件的視窗已經打開，關閉視窗後會把狀態存成檔並套用。")
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    def _poll(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._timer.stop()
        self.native_btn.setEnabled(True)
        ok = self._proc is not None and self._proc.exitcode == 0 and (Path(self._project_dir) / self._rel).is_file()
        if ok:
            self._run(f"fx state {q(self._owner)} {self._slot['id']} {self._rel}")
            self.note.setText(f"已存狀態檔 {self._rel}")
        else:
            self.note.setText("此插件打不開插件自己的視窗（或未產生狀態），已改用上方參數表。")


class ExportDialog(QDialog):
    """自選格式輸出：哪幾小節、什麼格式、多細。`command()` 是要送出的指令。"""

    def __init__(self, bars: int, parent: QWidget | None = None, folder: str = "") -> None:
        super().__init__(parent)
        self.setObjectName("ExportDialog")
        self.setWindowTitle("輸出")
        form = QFormLayout(self)
        self.kind, self.bits, self.rate, self.kbps = (QComboBox() for _ in range(4))
        for label, key in (("WAV", "wav"), ("FLAC（無損，檔案較小）", "flac"), ("MP3", "mp3")):
            self.kind.addItem(label, key)
        for label, key in (("16 位元", "16"), ("24 位元", "24"), ("32 位元浮點", "32")):
            self.bits.addItem(label, key)
        self.bits.setCurrentIndex(1)
        for r in (44100, 48000, 88200, 96000):
            self.rate.addItem(f"{r / 1000:g} kHz", str(r))
        self.rate.setCurrentIndex(1)
        for k in (320, 256, 192, 128):
            self.kbps.addItem(f"{k} kbps", f"{k}k")
        self.whole = QCheckBox("整首")
        self.whole.setChecked(True)
        self.first, self.last = QSpinBox(), QSpinBox()
        for s, v in ((self.first, 1), (self.last, bars)):
            s.setRange(1, bars)
            s.setValue(v)
            s.setPrefix("第 ")
            s.setSuffix(" 小節")
        row = QHBoxLayout()
        for w in (self.whole, self.first, QLabel("到"), self.last):
            row.addWidget(w)
        form.addRow("格式", self.kind)
        form.addRow("範圍", row)
        form.addRow("位元深度", self.bits)
        form.addRow("取樣率", self.rate)
        form.addRow("位元率", self.kbps)
        if folder:
            where = QLabel(folder)
            where.setObjectName("StatCaption")
            where.setWordWrap(True)
            form.addRow("放在", where)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = box.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("輸出")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)
        self.kind.currentIndexChanged.connect(self._sync)
        self.whole.toggled.connect(self._sync)
        self.first.valueChanged.connect(self._sync)
        self.last.valueChanged.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        kind = self.kind.currentData()
        self.bits.setEnabled(kind != "mp3")
        self.kbps.setEnabled(kind == "mp3")
        self.bits.model().item(2).setEnabled(kind == "wav")  # FLAC 沒有 32 位元
        if kind == "flac" and self.bits.currentIndex() == 2:
            self.bits.setCurrentIndex(1)
        for s in (self.first, self.last):
            s.setEnabled(not self.whole.isChecked())
        self.ok.setEnabled(self.whole.isChecked() or self.first.value() <= self.last.value())

    def command(self) -> str:
        kind = self.kind.currentData()
        span = [] if self.whole.isChecked() else [f"{self.first.value()}-{self.last.value()}"]
        return " ".join(["export", kind, *span, self.kbps.currentData() if kind == "mp3" else self.bits.currentData(), self.rate.currentData()])


def ask_export(parent: QWidget | None, bars: int, folder: str = "") -> str | None:
    dlg = ExportDialog(bars, parent, folder)
    return dlg.command() if dlg.exec() else None


def free_name(folder: str) -> str:
    """還沒有人用的專案名稱，什麼都不改也能直接建立。"""
    from pathlib import Path

    base = tr("新專案")
    return next(x for x in (base, *(f"{base} {n}" for n in range(2, 10_000))) if not (Path(folder) / x).exists())


def ask_new_project(parent, templates: list[tuple[str, str]], default_dir: str) -> str | None:
    """新專案對話框，回傳 `new` 指令（取消回傳 None）。"""
    from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QPushButton

    dlg = QDialog(parent)
    dlg.setWindowTitle("新專案")
    dlg.setMinimumWidth(440)
    form = QFormLayout(dlg)
    name, folder, combo = QLineEdit(free_name(default_dir)), QLineEdit(default_dir), QComboBox()
    name.selectAll()
    for key, title in templates:
        combo.addItem(title, key)
    browse = QPushButton("瀏覽…")
    browse.clicked.connect(lambda: folder.setText(QFileDialog.getExistingDirectory(dlg, "選擇資料夾") or folder.text()))
    row = QHBoxLayout()
    row.addWidget(folder, 1)
    row.addWidget(browse)
    form.addRow("名稱", name)
    form.addRow("範本", combo)
    form.addRow("位置", row)
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    form.addRow(box)
    ok = box.button(QDialogButtonBox.StandardButton.Ok)
    ok.setText("建立")
    name.textChanged.connect(lambda t: ok.setEnabled(bool(t.strip())))
    if dlg.exec() != QDialog.DialogCode.Accepted or not name.text().strip():
        return None
    return f'new "{name.text().strip()}" {combo.currentData()} "{folder.text().strip()}"'
