"""U3 混音介面測試：效果槽選單、M／S、送出與匯流排條、自動化車道、電平峰值保持、短期 LUFS。"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.engine import plugin_scan
from eunomos.gui.widgets import fx_dialogs as fd
from eunomos.gui.widgets.plugin_browser import PluginBrowserDialog
from eunomos.gui.widgets.mixer_panel import StereoMeterWidget, short_term_lufs
from tests.test_phase3 import _make_mini_project


@pytest.fixture()
def env(qtbot, tmp_path):
    proj = _make_mini_project(tmp_path)
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=s, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.resize(1440, 900)
    win.show()
    win.execute_console_text(f'load "{proj}"')
    QApplication.processEvents()
    tid = s.recipe["tracks"][0]["id"]
    return win, s, tid


def _act(menu, text):
    """選單裡開頭是 text 的項目，分組的子選單也找。"""
    todo = [menu]
    while todo:
        for a in todo.pop(0).actions():
            if a.text().startswith(text):
                return a
            if a.menu() is not None:
                todo.append(a.menu())
    raise AssertionError(f"選單裡沒有 {text}")


def _mouse_lines(win):
    return [ln for ln in win.command_console.console_log.toPlainText().splitlines() if ln.startswith("# 滑鼠 › ")]


def test_fx_slots_via_menus_and_param_dialog(env, monkeypatch):
    win, s, tid = env
    strip = win.track_strips[tid]
    assert strip.plugin_slot_btn is not None and strip.plugin_slot_btn.text() == "+ 插件"
    _act(strip.build_add_menu(0), "COMP").trigger()
    assert [x["kind"] for x in s.fx_slots(tid)] == ["comp"]
    assert f"# 滑鼠 › fx add {tid} comp" in _mouse_lines(win)
    monkeypatch.setattr(fd, "pick_plugin", lambda parent=None: "Some Plug")
    _act(strip.build_add_menu(1), "VST3").trigger()
    sl = s.fx_slots(tid)
    assert sl[1]["kind"] == "vst3" and sl[1]["plugin"] == "Some Plug"
    assert len(strip.slot_buttons) == 3  # 兩個已用槽＋一個空槽
    _act(strip.build_slot_menu(0), "旁通").trigger()
    assert s.fx_slots(tid)[0]["bypass"] is True and strip.slot_buttons[0].property("bypassed") is True
    _act(strip.build_slot_menu(0), "下移").trigger()
    assert [x["kind"] for x in s.fx_slots(tid)] == ["vst3", "comp"]
    strip.edit_slot(1)  # comp：參數表→一次調整＝一條 fx set
    strip._dlg.spins["ratio"].setValue(6.0)
    assert s.fx_slots(tid)[1]["params"]["ratio"] == 6.0 and any("fx set" in ln and "ratio=6" in ln for ln in _mouse_lines(win))
    strip._dlg.close()
    _act(strip.build_slot_menu(1), "移除").trigger()
    assert [x["kind"] for x in s.fx_slots(tid)] == ["vst3"]


def test_plugin_browser_search_and_native_editor_fallback(qtbot, tmp_path, monkeypatch):
    have = [plugin_scan.Plugin("Alpha EQ", "a", "effect"), plugin_scan.Plugin("Beta Verb", "b", "effect"), plugin_scan.Plugin("Keys", "c", "instrument")]
    monkeypatch.setattr(plugin_scan, "known", lambda kind=None, dirs=None: [p for p in have if kind in (None, p.kind)])
    dlg = PluginBrowserDialog("effect")
    qtbot.addWidget(dlg)
    assert dlg.view.list.count() == 3  # 一個標題、兩個效果，樂器不列
    dlg.view.search.setText("verb")
    assert dlg.view.list.count() == 2 and dlg.selected_name == "Beta Verb"
    cmds: list[str] = []
    slot = {"id": "fx1", "kind": "vst3", "plugin": "Beta Verb", "params": {}, "bypass": False}
    pd = fd.FxParamDialog("T", slot, cmds.append, tmp_path, None)
    qtbot.addWidget(pd)
    pd.open_native()  # 找不到插件檔 → 退回參數表並說明
    assert "參數表" in pd.note.text() and not cmds
    pd.free_edit.setText("gain=0.5")
    pd.free_btn.click()
    assert cmds == ["fx set T fx1 gain=0.5"]


def test_mute_solo_buttons_and_solosafe(env):
    win, s, tid = env
    strip = win.track_strips[tid]
    assert strip.mute_btn.isEnabled() and strip.solo_btn.isEnabled()
    strip.mute_btn.click()
    assert s.mix_state()["mute"][tid] is True and strip.mute_btn.isChecked()
    assert f"# 滑鼠 › mute {tid} on" in _mouse_lines(win)
    strip.solo_btn.click()
    assert s.mix_state()["solo"][tid] is True
    _act(strip.build_name_menu(), "獨奏安全").trigger()
    assert s.mix_state()["solo_safe"][tid] is True
    strip.mute_btn.click()
    assert s.mix_state()["mute"][tid] is False and not strip.mute_btn.isChecked()


def test_bus_add_makes_strip_and_send_set(env, monkeypatch):
    win, s, tid = env
    monkeypatch.setattr(fd, "ask_text", lambda *a, **k: "Verb")
    win.mixer_panel.add_bus_btn.click()
    assert list(win.mixer_panel.bus_strips) == ["Verb"] and "# 滑鼠 › bus add Verb" in _mouse_lines(win)
    strip = win.track_strips[tid]
    monkeypatch.setattr(fd, "ask_db", lambda *a, **k: -6.0)
    _act(strip.build_send_menu(), "Verb").trigger()
    assert s.sends(tid)[0]["bus"] == "Verb" and s.sends(tid)[0]["db"] == -6.0
    assert "Verb" in strip.send_btn.text()
    bus = win.mixer_panel.bus_strips["Verb"]
    _act(bus.build_add_menu(0), "REVERB").trigger()  # 匯流排也有效果槽
    assert [x["kind"] for x in s.fx_slots("bus:Verb")] == ["reverb"]
    bus.gain_spin.setValue(-3.0)
    assert next(b for b in s.buses if b["id"] == "Verb")["gain_db"] == -3.0
    _act(strip.build_send_menu(), "關閉送出").trigger()
    assert s.sends(tid) == []


def test_add_track_form(env, qtbot, monkeypatch):
    win, s, _tid = env
    dlg = fd.AddTrackDialog(["strings", "brass"], ["Plug A"])
    qtbot.addWidget(dlg)
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled()
    dlg.id_edit.setText("Harp")
    dlg.group_combo.setCurrentText("orchestra")
    dlg.inst_combo.setCurrentIndex(dlg.inst_combo.findData("harp"))
    assert dlg.command() == "track add Harp orchestra harp"
    monkeypatch.setattr(fd, "ask_new_track", lambda *a, **k: dlg.command())
    win.mixer_panel.add_track_btn.click()
    assert "Harp" in win.track_strips and "# 滑鼠 › track add Harp orchestra harp" in _mouse_lines(win)


def _mouse(c, kind, x, y, btn=Qt.MouseButton.LeftButton):
    p = QPointF(float(x), float(y))
    if kind == QEvent.Type.MouseMove:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), Qt.MouseButton.NoButton, btn, Qt.KeyboardModifier.NoModifier)
    elif kind == QEvent.Type.MouseButtonRelease:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), btn, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    else:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), btn, btn, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(c, ev)


def test_automation_lane_click_drag_delete(env):
    win, s, tid = env
    arr = win.arrangement_view
    c = arr.canvas
    sub = _act(arr.build_context_menu(QPointF(c.HEADER_W + 20, c._ys[0] + 5)), "自動化").menu()
    _act(sub, "volume").trigger()
    i = 0
    assert tid in c._auto and c.auto_hit(c._ys[i] + c.LANE_H + 10) == i
    y = c._ys[i] + c.LANE_H + 28
    x = c._time_to_x(1.0)
    h0 = len(s.history)
    _mouse(c, QEvent.Type.MouseButtonPress, x, y)
    _mouse(c, QEvent.Type.MouseButtonRelease, x, y)
    pts = s.lanes(tid)["volume"]
    assert len(pts) == 1 and abs(pts[0]["t"] - 1.0) < 0.05 and len(s.history) == h0 + 1
    assert s.history[-1].startswith(f"auto pt {tid} volume")
    # 拖曳：中途只預覽，放開才送出一條指令（只動音量）
    px, py = c._time_to_x(pts[0]["t"]), c._auto_y(i, pts[0]["v"])
    _mouse(c, QEvent.Type.MouseButtonPress, px, py)
    _mouse(c, QEvent.Type.MouseMove, px, py - 8)
    _mouse(c, QEvent.Type.MouseMove, px, py - 16)
    assert len(s.history) == h0 + 1
    _mouse(c, QEvent.Type.MouseButtonRelease, px, py - 16)
    assert len(s.history) == h0 + 2 and s.lanes(tid)["volume"][0]["v"] > pts[0]["v"]
    # 右鍵：S 曲線、刪點
    pos = QPointF(px, c._auto_y(i, s.lanes(tid)["volume"][0]["v"]))
    _act(arr.build_context_menu(pos), "改為 S 曲線").trigger()
    assert s.lanes(tid)["volume"][0]["curve"] == "scurve"
    _act(arr.build_context_menu(pos), "刪除此點").trigger()
    assert not s.lanes(tid).get("volume")
    assert c.grab().toImage().width() > 0


def test_meter_peak_hold_decays_and_rms(monkeypatch):
    m = StereoMeterWidget()
    t = [100.0]
    monkeypatch.setattr(m, "_now", lambda: t[0])
    m.set_levels(-6.0, -12.0, rms=(-20.0, -22.0))
    m.set_levels(-30.0, -30.0)
    assert m.peak_hold_db == (-6.0, -12.0) and m.levels_db[0] < -6.0
    t[0] += 1.0
    m.set_levels(-30.0, -30.0)
    assert m.peak_hold_db == (-6.0, -12.0)
    t[0] += 1.0  # 超過 1.5 秒：回到目前電平
    m.set_levels(-30.0, -30.0)
    assert m.peak_hold_db == (-30.0, -30.0)
    m.set_levels(-30.0, -30.0, rms=(-33.0, -33.0))
    assert m.rms_db == (-33.0, -33.0) and m.grab().toImage().width() > 0


def test_short_term_lufs_sine_matches_reference():
    import pyloudnorm as pyln

    sr = 48000
    t = np.arange(3 * sr) / sr
    x = np.tile(0.1 * np.sin(2 * np.pi * 997 * t), (2, 1))
    got = short_term_lufs(x, sr)
    ref = pyln.Meter(sr).integrated_loudness(x.T)
    assert abs(got - ref) < 0.5
    assert abs(got - (-20.0)) < 0.5  # 997 Hz、雙聲道各 -20 dBFS 峰值 → 約 -20 LUFS
    assert short_term_lufs(x[:, : sr // 4], sr) is None
