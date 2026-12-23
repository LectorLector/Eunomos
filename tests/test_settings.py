from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from eunomos.assets.config import load_assets_config
from eunomos.console.record_commands import rec_settings
from eunomos.engine import plugin_scan
from eunomos.gui.settings_dialog import SettingsDialog
from eunomos.gui.widgets import plugin_browser


def test_settings_only_scan_when_asked(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system = tmp_path / "system"
    system.mkdir()
    (system / "Synth.vst3").write_text("x")
    monkeypatch.setattr(plugin_browser, "get_system_vst3_dirs", lambda: [system])
    monkeypatch.setattr(plugin_scan, "_look", lambda path, name, stop: [plugin_scan.Plugin(name, path, "instrument", "某廠")])
    dlg = SettingsDialog(tmp_path / "settings.json")
    qtbot.addWidget(dlg)
    view = dlg.plugins
    assert view.list.count() == 0 and "還沒有找到" in view.note.text()
    view.scan_btn.click()
    qtbot.waitUntil(lambda: not view.scanning, timeout=5000)
    assert [p.name for p in view.plugins] == ["Synth"] and "樂器 1 個" in view.note.text()

    dlg.folders["output_dir"].setText(str(tmp_path / "我的輸出"))
    dlg.devices["output"].addItem("耳機", "耳機")
    dlg.devices["output"].setCurrentIndex(dlg.devices["output"].findData("耳機"))
    dlg.save_btn.click()
    cfg = load_assets_config(tmp_path / "settings.json")
    assert cfg["scan_system_vst3"] and cfg["output_dir"] == str(tmp_path / "我的輸出")
    assert (tmp_path / "我的輸出").is_dir() and rec_settings()["output"] == "耳機"


def test_bad_folder_is_refused(qtbot, tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    dlg = SettingsDialog(tmp_path / "settings.json")
    qtbot.addWidget(dlg)
    dlg.folders["projects_dir"].setText(str(tmp_path / "file" / "sub"))
    dlg.save()
    assert "不能用" in dlg.plugins.note.text() and not (tmp_path / "settings.json").exists()
