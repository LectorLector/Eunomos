"""設定：資料夾、聲音輸入輸出、外部插件。

Eunomos 只用自己資料夾裡的東西；電腦上其他地方的插件，要使用者按了掃描才會看。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eunomos import speak
from eunomos.assets.config import (
    get_home_dir,
    load_assets_config,
    save_assets_config,
)
from eunomos.assets.ui_settings import save_ui_setting
from eunomos.console.record_commands import rec_settings
from eunomos.engine.recorder import input_device_names, output_device_names
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.plugin_browser import SettingsPluginList

FOLDERS = (("projects_dir", "專案存在"), ("output_dir", "輸出存在"), ("workspace_dir", "暫存放在"))
DEVICES = (("output", "播放裝置", output_device_names), ("input", "錄音裝置", input_device_names))


class SettingsDialog(QDialog):
    def __init__(self, config_path: Path, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsDialog")
        self.setWindowTitle("設定")
        self.setMinimumWidth(600)
        (theme_manager or ThemeManager(parent=self)).apply_to(self)
        self.config_path = Path(config_path)
        self.config: dict[str, Any] = load_assets_config(self.config_path)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        form = QFormLayout()
        self.language = QComboBox()
        for key, name in speak.LANGUAGES.items():
            self.language.addItem(name, key)
        self.language.setCurrentIndex(self.language.findData(speak.saved_language()))
        self.language.setToolTip("換語言以後，下次打開 Eunomos 就會換")
        form.addRow("語言 Language", self.language)
        lay.addLayout(form)

        lay.addWidget(self._title("資料夾"))
        home = QLabel(f"程式、模型和音源都在 {get_home_dir()}")
        home.setObjectName("SettingsNote")
        home.setWordWrap(True)
        lay.addWidget(home)
        form = QFormLayout()
        self.folders: dict[str, QLineEdit] = {}
        for key, label in FOLDERS:
            edit = QLineEdit(self.config[key])
            pick = QPushButton("選擇…")
            pick.clicked.connect(lambda _=False, e=edit: self._pick_folder(e))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(pick)
            form.addRow(label, row)
            self.folders[key] = edit
        lay.addLayout(form)

        lay.addWidget(self._title("聲音"))
        form = QFormLayout()
        self.devices: dict[str, QComboBox] = {}
        for key, label, names in DEVICES:
            box = QComboBox()
            box.addItem("跟著 Windows", None)
            for name in names():
                box.addItem(name, name)
            now = rec_settings()[key]
            if now and box.findData(now) < 0:
                box.addItem(f"{now}（沒有接上）", now)
            box.setCurrentIndex(max(0, box.findData(now)))
            form.addRow(label, box)
            self.devices[key] = box
        lay.addLayout(form)

        head = QHBoxLayout()
        head.addWidget(self._title("外部插件"))
        head.addStretch(1)
        self.add_btn = QPushButton("加入資料夾…")
        self.add_btn.clicked.connect(self._add_folder)
        head.addWidget(self.add_btn)
        lay.addLayout(head)
        self.plugins = SettingsPluginList(self.config, self)
        lay.addWidget(self.plugins, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        self.save_btn = QPushButton("儲存")
        self.save_btn.setProperty("role", "primary")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self.save)
        row.addWidget(cancel)
        row.addWidget(self.save_btn)
        lay.addLayout(row)

    @staticmethod
    def _title(text: str) -> QLabel:
        t = QLabel(text)
        t.setObjectName("SectionTitle")
        return t

    def _pick_folder(self, edit: QLineEdit) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "選擇資料夾", edit.text())
        if chosen:
            edit.setText(chosen)

    def _add_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "加入插件資料夾")
        if chosen:
            self.plugins.add_folder(chosen)

    def done(self, result: int) -> None:
        self.plugins.stop()
        super().done(result)

    def save(self) -> None:
        for key, edit in self.folders.items():
            path = Path(edit.text().strip() or self.config[key])
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self.plugins.note.setText(f"這個資料夾不能用：{path}（{exc.strerror}）")
                edit.setFocus()
                return
            self.config[key] = str(path)
        save_assets_config(self.config, self.config_path)
        if self.language.currentData() != speak.saved_language():
            speak.save_language(self.language.currentData())
        save_ui_setting("rec", {**rec_settings(), **{k: box.currentData() for k, box in self.devices.items()}})
        self.accept()
