"""插件清單：樂器、效果、打不開的分開列，一顆按鈕掃描這台電腦。設定和「加插件」的視窗共用。"""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from eunomos.assets.config import get_plugins_dir, get_system_vst3_dirs, load_assets_config, save_assets_config
from eunomos.engine import plugin_scan
from eunomos.engine.plugin_scan import BROKEN, EFFECT, INSTRUMENT, KIND_NAMES, NEW, Plugin


class _Bell(QObject):
    says = Signal(str)
    done = Signal()


class PluginList(QWidget):
    """kind 有給就只列那一種，另外把還沒檢查的也列出來，因為它可能就是。"""

    chosen = Signal(str)

    def __init__(self, kind: str | None = None, dirs: list[Path] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind, self.dirs = kind, dirs
        self.plugins: list[Plugin] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._bell = _Bell()
        self._bell.says.connect(self._show_step)
        self._bell.done.connect(self._scanned)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜尋名稱或廠牌")
        self.search.textChanged.connect(self._fill)
        self.scan_btn = QPushButton("掃描這台電腦")
        self.scan_btn.clicked.connect(self.scan_clicked)
        row.addWidget(self.search, 1)
        row.addWidget(self.scan_btn)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setObjectName("PluginNames")
        self.list.setMinimumHeight(200)
        self.list.itemDoubleClicked.connect(lambda it: self.chosen.emit(it.data(Qt.ItemDataRole.UserRole) or ""))
        lay.addWidget(self.list, 1)
        self.note = QLabel()
        self.note.setObjectName("SettingsNote")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.reload()

    def reload(self) -> None:
        self.plugins = plugin_scan.known(None, self.dirs)
        self._fill()

    def _shown(self) -> list[Plugin]:
        want = self.search.text().strip().lower()
        kinds = (self.kind, NEW) if self.kind else (INSTRUMENT, EFFECT, NEW, BROKEN)
        return [p for k in kinds for p in self.plugins if p.kind == k and want in f"{p.name} {p.maker}".lower()]

    def _fill(self) -> None:
        self.list.clear()
        last = None
        for p in self._shown():
            if p.kind != last:
                head = QListWidgetItem(KIND_NAMES[p.kind])
                head.setFlags(Qt.ItemFlag.NoItemFlags)
                self.list.addItem(head)
                last = p.kind
            it = QListWidgetItem("    " + p.title + (f"　{p.maker}" if p.maker else "") + (f"　{p.note}" if p.note else ""))
            it.setData(Qt.ItemDataRole.UserRole, p.name)
            it.setToolTip(p.path)
            if p.kind == BROKEN:
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.list.addItem(it)
        if self.list.count() > 1:
            self.list.setCurrentRow(1)
        if not self.scanning:
            self.note.setText(self._summary())

    def _summary(self) -> str:
        n = {k: sum(p.kind == k for p in self.plugins) for k in KIND_NAMES}
        if not self.plugins:
            return "還沒有找到插件。按「掃描這台電腦」，會找這台電腦上裝好的 VST3。"
        parts = [f"{KIND_NAMES[k]} {n[k]} 個" for k in KIND_NAMES if n[k]]
        return "、".join(parts) + ("。還沒檢查的可以按「掃描這台電腦」檢查一次。" if n[NEW] else "。")

    @property
    def selected(self) -> str | None:
        it = self.list.currentItem()
        return (it.data(Qt.ItemDataRole.UserRole) or None) if it is not None and it.flags() & Qt.ItemFlag.ItemIsSelectable else None

    # ── 掃描 ──
    @property
    def scanning(self) -> bool:
        return self._thread is not None

    def scan_clicked(self) -> None:
        if self.scanning:
            self._stop.set()
            self.note.setText("正在停止")
            return
        self._ready_to_scan()
        self._stop.clear()
        self.scan_btn.setText("停止")
        self.note.setText("正在找插件")
        bell, dirs, stop = self._bell, self.dirs, self._stop

        def work() -> None:
            try:
                plugin_scan.scan(dirs, lambda i, n, m: bell.says.emit(f"{m}（{i + 1} / {n}）。有些插件會跳出自己的視窗，關掉就好。"), stop.is_set, again=True)
            except OSError as exc:
                bell.says.emit(f"掃描沒有完成：{exc}")
            bell.done.emit()

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def _ready_to_scan(self) -> None:
        """按下掃描之後，這台電腦的插件資料夾才會算進來。"""
        if self.dirs is None:
            cfg = load_assets_config()
            if not cfg["scan_system_vst3"]:
                cfg["scan_system_vst3"] = True
                save_assets_config(cfg)

    def _show_step(self, text: str) -> None:
        self.note.setText(text)

    def _scanned(self) -> None:
        self._thread = None
        self.scan_btn.setText("掃描這台電腦")
        self.reload()

    def stop(self) -> None:
        self._stop.set()


class SettingsPluginList(PluginList):
    """設定視窗用的：資料夾還沒存檔，所以自己帶著一份。"""

    def __init__(self, config: dict, parent: QWidget | None = None) -> None:
        self.config = config
        super().__init__(None, self._folders(), parent)

    def _folders(self) -> list[Path]:
        out = [get_plugins_dir(), *map(Path, self.config["vst3_extra_dirs"])]
        return out + (get_system_vst3_dirs() if self.config["scan_system_vst3"] else [])

    def _ready_to_scan(self) -> None:
        self.config["scan_system_vst3"] = True
        self.dirs = self._folders()

    def add_folder(self, folder: str) -> None:
        if folder not in self.config["vst3_extra_dirs"]:
            self.config["vst3_extra_dirs"].append(folder)
        self.dirs = self._folders()
        self.reload()


class PluginBrowserDialog(QDialog):
    def __init__(self, kind: str = EFFECT, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PluginBrowser")
        self.setWindowTitle("選一個樂器插件" if kind == INSTRUMENT else "選一個效果插件")
        self.resize(460, 460)
        lay = QVBoxLayout(self)
        self.view = PluginList(kind, None, self)
        self.view.chosen.connect(lambda name: name and self.accept())
        lay.addWidget(self.view, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.view.list.currentItemChanged.connect(lambda *_: self._allow())
        self._allow()

    def _allow(self) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.view.selected is not None)

    @property
    def selected_name(self) -> str | None:
        return self.view.selected

    def done(self, result: int) -> None:
        self.view.stop()
        super().done(result)


def pick_plugin(parent: QWidget | None = None, kind: str = EFFECT) -> str | None:
    dlg = PluginBrowserDialog(kind, parent)
    return dlg.selected_name if dlg.exec() else None
