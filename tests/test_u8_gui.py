"""U8 介面：效果／效果鏈／側鏈／輸出到的選單指令、參數對話、片段右鍵、伸縮後修剪換算、補全。"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from eunomos.gui import terminal_logic as tl
from eunomos.gui.widgets import arrangement_view as av
from tests.test_u3_gui import _act, _mouse_lines, env  # noqa: F401


def _sub(menu, title):
    return _act(menu, title).menu()


def test_mixer_menus_and_fx_dialog(env):  # noqa: F811
    win, s, tid = env
    win.execute_console_text("audio add V\nbus add Band\nbus add All")
    QApplication.processEvents()
    strip, bus = win.track_strips[tid], win.mixer_panel.bus_strips["Band"]
    menu = strip.build_add_menu(0)
    for label in ("濾波", "齒音", "閘門", "飽和"):
        _act(menu, label)
    next(a for a in _sub(menu, "側鏈").actions() if a.text() == "V").trigger()
    assert f"# 滑鼠 › fx add {tid} duck key=V" in _mouse_lines(win)
    _act(_sub(menu, "效果鏈"), "人聲").trigger()
    assert f"# 滑鼠 › fx chain {tid} vocal" in _mouse_lines(win)

    strip.edit_slot(0)
    dlg = strip._dlg
    assert [dlg.key_combo.itemText(i) for i in range(dlg.key_combo.count())].count(tid) == 0 and dlg.key_combo.currentText() == "V"
    assert dlg.spins["low_hz"].text() == "關"
    dlg.spins["low_hz"].setValue(1500)
    assert s.fx_slots(tid)[0]["params"]["low_hz"] == 1500
    other = next(t["id"] for t in s.recipe["tracks"] if t["id"] not in (tid, "V"))
    dlg.key_combo.setCurrentText(other)
    assert f"# 滑鼠 › fx set {tid} fx1 key={other}" in _mouse_lines(win)
    dlg.close()

    _act(_sub(strip.build_send_menu(), "輸出到"), "Band").trigger()
    assert f"# 滑鼠 › route {tid} Band" in _mouse_lines(win) and strip.send_btn.text().startswith("⇒ Band")
    outs = _sub(bus.build_send_menu(), "輸出到")
    assert [a.text() for a in outs.actions()] == ["主混音", "All"]
    _act(outs, "All").trigger()
    assert "# 滑鼠 › route bus:Band All" in _mouse_lines(win) and bus.send_btn.text() == "⇒ All" and not bus.send_btn.isHidden()
    _act(_sub(strip.build_send_menu(), "輸出到"), "主混音").trigger()
    assert f"# 滑鼠 › route {tid} main" in _mouse_lines(win) and strip.send_btn.text() == "送出 —"


def test_clip_menu_and_stretched_trim(env, tmp_path, monkeypatch):  # noqa: F811
    win, s, _tid = env
    t = np.arange(2 * 48000) / 48000
    sf.write(str(tmp_path / "v.wav"), 0.3 * np.sin(2 * np.pi * 450 * t), 48000)
    win.execute_console_text(f'audio add V\nclip import V "{tmp_path / "v.wav"}"\nscale A minor')
    QApplication.processEvents()
    arr = win.arrangement_view
    c = arr.canvas
    clip = lambda: s.audio_clips("V")[0]  # noqa: E731

    def menu():
        i = [ln.track_id for ln in c._lanes].index("V")
        r = c._clip_rect(i, c._lanes[i].clips[0])
        return arr.build_context_menu(r.center())

    seen = []
    monkeypatch.setattr(av, "_ask_tune", lambda p, st, sc: seen.append(sc) or (60.0, sc))
    monkeypatch.setattr(av, "_ask_semitones", lambda p, cur: 2.0)
    monkeypatch.setattr(av, "_ask_text", lambda *a: "2.5s")
    _act(menu(), "修音").trigger()
    assert seen == ["A:minor"] and "# 滑鼠 › clip tune V c1 60 A:minor" in _mouse_lines(win)
    _act(menu(), "檢視音高").trigger()
    notes = arr._notes_dlg.list
    assert "音分" in notes.item(0).text()
    notes.item(0).setCheckState(Qt.CheckState.Checked)
    assert "# 滑鼠 › clip tuneskip V c1 1 on" in _mouse_lines(win) and clip()["tune"]["skip"]
    arr._notes_dlg.close()
    _act(menu(), "移調").trigger()
    _act(menu(), "伸縮").trigger()
    assert "# 滑鼠 › clip stretch V c1 to 2.5s" in _mouse_lines(win)
    assert c.clip_tag(clip()) == "修音 60 +2 ×1.25"
    _act(menu(), "關閉修音").trigger()
    assert "tune" not in clip()

    def trim(mode, t0, t1):
        d = {"kind": "clip", "mode": mode, "i": [ln.track_id for ln in c._lanes].index("V"), "c": clip(), "t0": t0, "t": t1, "alt": True, "src_len": 2.0}
        c._clip_release(d)

    trim("trim_l", 0.0, 0.5)  # 時間軸 0.5 秒＝原檔 0.4 秒
    assert clip()["src_offset_s"] == pytest.approx(0.4) and clip()["length_s"] == pytest.approx(2.0)
    trim("trim_r", 2.5, 1.5)
    trim("trim_r", 1.5, 9.0)  # 拉到底＝原檔剩下的長度 × 倍率
    assert clip()["start"] + clip()["length_s"] == pytest.approx(2.5, abs=1e-5)
    trim("trim_l", 0.5, -9.0)
    assert clip()["src_offset_s"] == pytest.approx(0.0, abs=1e-5)


def test_completion_for_new_commands():
    ctx = tl.TermContext.from_recipe({"tracks": [{"id": "V", "fx": [{"id": "fx1", "kind": "duck"}]}, {"id": "G"}], "buses": [{"id": "A"}]})
    got = lambda text: tl.complete(text, ctx).candidates  # noqa: E731
    assert got("rou") == ["route"] and got("route bus:A ") == ["main", "A"]
    assert got("fx ch") == ["chain"] and "drums" in got("fx chain V ")
    assert got("fx add G duck ") == ["key=V"]
    assert "key=" in got("fx set V fx1 ") and got("fx set V 1 key=") == ["key=G"]
