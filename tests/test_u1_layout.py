"""版面測試：左欄、上列、編曲／混音台、右邊的對話、下面的走帶列；群組色共用、即時電平表、1280×720 不截斷。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.widgets.mixer_panel import StereoMeterWidget, db_to_fill
from tests.test_phase3 import _make_mini_project


@pytest.fixture()
def win(qtbot, tmp_path):
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    w = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(w)
    w.resize(1440, 900)
    w.show()
    w.execute_console_text(f'load "{proj}"')
    QApplication.processEvents()
    return w


@pytest.fixture()
def rendered(win):
    res = win.execute_console_text("run")
    assert res and all(r.ok for r in res)
    assert win.realtime_engine.n_samples > 0
    QApplication.processEvents()
    return win


def _top_in(widget, win) -> int:
    return widget.mapTo(win, widget.rect().topLeft()).y()


def _box(widget, win):
    return QRect(widget.mapTo(win, QPoint(0, 0)), widget.size())


def test_layout_rail_header_center_chat_and_bottom_bar(win):
    arr, mix, chat, bar = (_box(w, win) for w in (win.arrangement_view, win.mixer_panel, win.chat, win.transport_bar))
    head = _box(win.transport_bar.header, win)
    assert win.arrangement_view.isVisible() and win.mixer_panel.isVisible() and win.chat.isVisible()
    # 編曲在上、混音台在下；走帶列在最底下；對話在右邊
    assert head.bottom() <= arr.top() and arr.bottom() <= mix.top() + 1 and mix.bottom() <= bar.top() + 1
    assert bar.height() == 92 and bar.width() >= win.centralWidget().width() - 58
    assert chat.width() == 372 and chat.left() >= arr.right() and chat.bottom() <= bar.top() + 1
    assert _box(win.transport_bar.rail, win).right() <= arr.left()
    assert win.track_strips and all(s.width() == 122 for s in win.track_strips.values())
    # 指令模式：終端機在對話區裡
    assert win.chat.isAncestorOf(win.command_console) and not win.command_console.isVisible()
    win.chat.set_mode("command")
    assert win.command_console.isVisible()
    win.chat.set_mode("talk")
    assert not win.command_console.isVisible()


def test_views_switch_in_the_centre(win):
    assert not win.master_panel.isVisible()
    win.show_view("mix")
    assert win.mixer_panel.isVisible() and win.master_panel.isVisible() and not win.arrangement_view.isVisible()
    win.show_view("roll")
    QApplication.processEvents()
    assert win.editor_host.isVisible() and len(win._open_piano_rolls) == 1
    win.show_view("steps")
    QApplication.processEvents()
    assert len(win._open_piano_rolls) == 1
    win.show_view("arrange")
    assert win.arrangement_view.isVisible() and win.mixer_panel.isVisible() and not win.editor_host.isVisible()


def test_master_strip_fixed_outside_scroll_area(win):
    mix = win.mixer_panel
    assert not mix.strip_scroll.isAncestorOf(mix.master_strip)
    assert mix.isAncestorOf(mix.master_strip)
    assert all(mix.strip_scroll.isAncestorOf(s) for s in mix.track_strips.values())
    # 軌數多時橫向捲動，母帶條位置不動
    x0 = mix.master_strip.mapTo(win, mix.master_strip.rect().topLeft()).x()
    bar = mix.strip_scroll.horizontalScrollBar()
    win.resize(1180, 800)
    QApplication.processEvents()
    x1 = mix.master_strip.mapTo(win, mix.master_strip.rect().topLeft()).x()
    assert bar.maximum() > 0, "11 軌在 1180 寬下應該需要橫向捲動"
    bar.setValue(bar.maximum())
    QApplication.processEvents()
    assert mix.master_strip.mapTo(win, mix.master_strip.rect().topLeft()).x() == x1
    assert x1 <= x0
    ms = mix.master_strip
    assert "dBTP" in ms.ceiling_label.text() and "dBTP" in ms.tp_label.text()
    # U3：新增軌道／匯流排、M／S、空效果槽都已啟用（舊斷言檢查的是 U1 的停用占位）
    assert mix.add_track_btn.isEnabled() and mix.add_bus_btn.isEnabled()
    s0 = next(iter(mix.track_strips.values()))
    assert s0.mute_btn.isEnabled() and s0.solo_btn.isEnabled()
    assert s0.plugin_slot_btn.isEnabled()
    assert s0.eq_slot_btn.text().startswith("EQ")


def test_group_color_shared_between_mixer_arrangement_terminal_piano_roll(win):
    tm = win.theme_manager
    arr = win.arrangement_view
    canvas = arr.canvas
    canvas.set_scroll(0, 0)
    img = canvas.grab().toImage()
    tracks = win.session.recipe["tracks"]
    assert len(tracks) >= 3
    for i, tr in enumerate(tracks):
        tid, grp0 = str(tr["id"]), str(tr.get("group", "other")).lower()
        grp = f"{grp0}/{tid}"  # 群組色依「群組/軌道」決定：泛稱群組（orchestra）改看軌道名
        want = tm.group_color(grp)
        strip = win.track_strips[tid]
        assert strip.stripe.property("group") == tm.group_key(grp)
        got_strip = strip.stripe.grab().toImage().pixelColor(2, 1)
        assert got_strip.name() == want.name(), (tid, got_strip.name(), want.name())
        lane = arr.get_lane(tid)
        assert tm.group_color(f"{lane.group_name}/{lane.track_id}").name() == want.name()
        y = canvas.RULER_H + i * canvas.LANE_H + canvas.LANE_H // 2
        assert img.pixelColor(1, y).name() == want.name(), (tid, img.pixelColor(1, y).name(), want.name())
        assert win.command_console.ctx.key_for_track(tid) == tm.group_key(grp)
    # 不同群組色不同
    assert len({tm.group_color(f"{t.get('group', 'other')}/{t['id']}").name() for t in tracks}) >= 3
    # 鋼琴捲簾拿同一個函式
    dlg = win.open_piano_roll(str(tracks[0]["id"]))
    assert dlg is not None
    assert dlg.piano_roll.canvas._theme is tm
    dlg.close()


def test_stereo_meter_scale_and_clip_hold(qtbot, monkeypatch):
    assert db_to_fill(0.0) == 1.0 and db_to_fill(-48.0) == 0.0
    assert db_to_fill(-6.0) == pytest.approx(0.75) and db_to_fill(-12.0) == pytest.approx(0.5)
    assert db_to_fill(-24.0) == pytest.approx(0.25)
    m = StereoMeterWidget()
    qtbot.addWidget(m)
    now = {"t": 1000.0}
    import eunomos.gui.widgets.mixer_panel as mp

    monkeypatch.setattr(mp.time, "monotonic", lambda: now["t"])
    m.set_levels(-20.0, -18.0)
    assert not m.clip_active
    m.set_levels(0.0, -3.0)  # 削峰
    assert m.clip_active
    now["t"] += 1.9
    m.set_levels(-30.0, -30.0)
    assert m.clip_active, "削峰燈要保持 2 秒"
    now["t"] += 0.2
    assert not m.clip_active
    # 回落不是瞬間
    assert m.levels_db[0] > -30.0


def test_meters_follow_playhead_with_null_backend(rendered):
    win = rendered
    eng = win.realtime_engine
    strips = win.track_strips
    assert not eng.is_playing
    # 停止時電平表在底
    win._refresh_transport_and_peaks()
    assert all(max(s.meter.levels_db) <= -100 for s in strips.values())

    eng.play()
    assert eng.is_playing
    # 找每軌最響的位置
    tid0 = next(iter(strips))
    idx0 = list(eng._track_ids).index(tid0)
    loud = int(np.argmax(np.max(np.abs(eng._proc_stems[idx0]), axis=0)))
    eng.seek(loud / eng.sample_rate + 0.02)
    win._refresh_transport_and_peaks()
    want = eng.peek_levels(0.05)
    got = strips[tid0].meter.levels_db
    assert got[0] > -60 or got[1] > -60, got
    assert got == pytest.approx(want["tracks"][tid0], abs=1e-6)
    assert win.mixer_panel.master_strip.meter.levels_db == pytest.approx(want["master"], abs=1e-6)
    assert max(win.mixer_panel.master_strip.meter.levels_db) > -60

    # 播放頭移到曲尾（沒聲音）：電平回落、不再停在原值
    first = strips[tid0].meter.levels_db
    eng.seek(eng.duration_s)
    for _ in range(80):
        win._refresh_transport_and_peaks()
    assert max(strips[tid0].meter.levels_db) < max(first)

    # 暫停後回落到底
    eng.pause()
    for _ in range(100):
        win._refresh_transport_and_peaks()
    assert win.mixer_panel.meters_at_floor()


def test_transport_bar_content(rendered):
    win = rendered
    tb = win.transport_bar
    win._refresh_transport_and_peaks()
    assert tb.time_label.text() == "00:00.00"
    assert tb.total_label.text().startswith("/ 00:0") or tb.total_label.text().startswith("/ 0")
    assert tb.sig_value.text() == "4/4"
    assert tb.bar_value.text() == "1.1.0"
    assert float(tb.bpm_value.text()) == pytest.approx(120.0, abs=0.2)
    win.realtime_engine.seek(1.0)  # 120 BPM：第 1 秒 = 第 1 小節第 3 拍
    win._refresh_transport_and_peaks()
    assert tb.time_label.text() == "00:01.00"
    assert tb.bar_value.text() == "1.3.0"
    # 播放鍵：播放中亮 accent、再按一次暫停
    win.play_btn.click()
    assert win.realtime_engine.is_playing
    win._refresh_transport_and_peaks()
    assert win.play_btn.property("playing") is True
    win.play_btn.click()
    assert not win.realtime_engine.is_playing
    win._refresh_transport_and_peaks()
    assert win.play_btn.property("playing") is False
    # U6：打開專案後循環鍵與錄音鍵可用
    assert tb.loop_btn.isEnabled() and tb.loop_btn.toolTip() and tb.rec_btn.isEnabled()
    # 原有按鈕仍在選單中，objectName 不變
    assert tb.load_btn.objectName() == "LoadProjectBtn" and tb.import_wav_btn.objectName() == "ImportWavBtn"
    assert tb.preset_btn.objectName() == "CapturePresetBtn" and tb.wizard_btn.objectName() == "AssetWizardBtn"


def test_theme_button_runs_command_layer(win):
    before = win.theme_manager.effective_mode
    win.transport_bar.theme_btn.click()
    after = win.theme_manager.effective_mode
    assert after != before
    assert f"theme {after}" in win.console_log.toPlainText()
    assert "滑鼠" in win.console_log.toPlainText()
    assert ("淺色" if after == "light" else "深色") in win.transport_bar.theme_btn.toolTip()


@pytest.mark.parametrize("language", ["zh", "en"])
def test_no_clipped_text_at_1280x720(tmp_path, language):
    """U1.7：1280×720 下沒有文字被截斷（子行程用真實字型量；見 tests/_u1_clip_check.py）。"""
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    if sys.platform == "win32":
        env.pop("QT_QPA_PLATFORM", None)  # 用原生平台才有真實字型
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("_u1_clip_check.py")), language],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600,
    )
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
    assert line, f"檢查腳本沒有輸出結果：\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
    res = json.loads(line[len("RESULT_JSON "):])
    assert res["size"] == [1280, 720], f"版面最小尺寸撐大視窗：{res['size']}"
    assert res["han"] == [], "英文畫面上還有中文"
    for key in ("empty", "dark", "light", "roll"):
        assert res[key] == [], f"{key}（平台 {res['platform']}）:\n" + "\n".join(res[key])
