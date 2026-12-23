"""「新增／錄製預設」對話框與 VST3 raw_state 擷取流程。

本機 Windows 環境下在獨立行程打開插件視窗（主視窗不會卡住），使用者調好後關閉視窗，
就把 raw_state 寫成 .bin 檔；雲端虛擬機測試模式（host_kind='fake'）則以確定性狀態資料驗證完整流程與存檔。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eunomos.gui.widgets.fx_dialogs import launch_native_editor


def capture_vst3_preset(out_bin_path: str | Path, preset_name: str, vst3_path: str | Path | None = None) -> Path:
    """替身模式：寫出確定性的假預設檔，用來驗證流程。"""
    dst = Path(out_bin_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"eunomos_preset:{preset_name}:{vst3_path or 'fake'}".encode("utf-8")).digest()
    dst.write_bytes(b"CMDAWBIN" + digest + preset_name.encode("utf-8"))
    return dst


class PresetCaptureDialog(QDialog):
    """新增／錄製 VST3 預設對話框。"""

    def __init__(
        self,
        presets_dir: Path,
        host_kind: str = "fake",
        default_vst3_path: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("新增／錄製 VST3 預設")
        self.resize(520, 220)
        self.presets_dir = Path(presets_dir)
        self.host_kind = host_kind
        self.saved_path: Path | None = None
        self._proc = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如：violins1_legato")
        form.addRow("預設名稱：", self.name_edit)

        vst_row = QHBoxLayout()
        self.vst_edit = QLineEdit(default_vst3_path)
        self.vst_edit.setPlaceholderText("VST3 插件路徑（雲端替身模式可留空）")
        browse_btn = QPushButton("瀏覽…")
        browse_btn.clicked.connect(self._browse_vst3)
        vst_row.addWidget(self.vst_edit)
        vst_row.addWidget(browse_btn)
        form.addRow("VST3 路徑：", vst_row)

        self.dir_label = QLabel(str(self.presets_dir))
        form.addRow("儲存目錄：", self.dir_label)
        layout.addLayout(form)

        self.status_label = QLabel(
            "會打開插件自己的視窗；調好音色後關閉那個視窗，就會存成預設。"
            if host_kind != "fake"
            else "雲端替身模式：按下錄製將模擬插件狀態並驗證 .bin 存檔流程。"
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.capture_btn = QPushButton("打開插件並儲存預設")
        self.capture_btn.clicked.connect(self._do_capture)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(self.capture_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

    def _browse_vst3(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "選擇 VST3 插件", "", "VST3 (*.vst3);;所有檔案 (*)")
        if path:
            self.vst_edit.setText(path)

    def _do_capture(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "缺少預設名稱", "請輸入預設名稱。")
            return
        safe_name = name[:-4] if name.lower().endswith(".bin") else name
        out_path = self.presets_dir / f"{safe_name}.bin"
        vst = self.vst_edit.text().strip()
        if self.host_kind == "fake":
            self.saved_path = capture_vst3_preset(out_path, safe_name, vst or None)
            self.accept()
            return
        if not vst or not Path(vst).exists():
            QMessageBox.warning(self, "找不到插件", "請先選擇 VST3 插件檔。")
            return
        if out_path.exists() and QMessageBox.question(self, "預設已存在", f"要覆蓋 {out_path.name} 嗎？") != QMessageBox.StandardButton.Yes:
            return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._out, self._tmp = out_path, out_path.with_suffix(".bin.tmp")
        self._tmp.unlink(missing_ok=True)
        self._proc = launch_native_editor(vst, "", str(self._tmp))
        self.capture_btn.setEnabled(False)
        self.status_label.setText("插件視窗打開中…調好後關閉插件視窗就會存檔。")
        self._timer.start(300)

    def _poll(self) -> None:
        if self._proc is None or self._proc.is_alive():
            return
        self._timer.stop()
        self._proc = None
        self.capture_btn.setEnabled(True)
        if self._tmp.is_file() and self._tmp.stat().st_size:
            self._tmp.replace(self._out)
            self.saved_path = self._out
            self.accept()
        else:
            self.status_label.setText("插件沒有打開成功，預設沒有存檔。請確認選的是 64 位元 VST3。")

    def done(self, result: int) -> None:
        self._timer.stop()
        if self._proc is not None:  # 取消：關掉還開著的插件視窗
            self._proc.terminate()
            self._proc = None
        super().done(result)
