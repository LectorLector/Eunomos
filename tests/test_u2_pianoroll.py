"""U2 鋼琴捲簾編輯 GUI 測試：滑鼠 → 指令（回顯 `# 滑鼠 ›`）→ 專案狀態；重播；5000 音符繪製時間。"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from tests.test_phase3 import _make_mini_project

TRK = "Violin_Lead_Long"


# ───────────────────────── 輔助 ─────────────────────────
def _mouse(c, kind, x, y, mods=Qt.KeyboardModifier.NoModifier, button=Qt.MouseButton.LeftButton):
    p = QPointF(float(x), float(y))
    if kind == QEvent.Type.MouseMove:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), Qt.MouseButton.NoButton, button, mods)
    elif kind == QEvent.Type.MouseButtonRelease:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), button, Qt.MouseButton.NoButton, mods)
    else:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), button, button, mods)
    QApplication.sendEvent(c, ev)


def xy(c, tick, pitch):
    return c._tick_to_x(tick), c._pitch_to_y(pitch) + c._row_h / 2


def drag(c, a, b, mods=Qt.KeyboardModifier.NoModifier, steps=5, button=Qt.MouseButton.LeftButton):
    """從 a=(tick,pitch) 拖到 b=(tick,pitch)：一次 press、多次 move、一次 release。"""
    x0, y0 = xy(c, *a)
    x1, y1 = xy(c, *b)
    _mouse(c, QEvent.Type.MouseButtonPress, x0, y0, mods, button)
    for i in range(1, steps + 1):
        _mouse(c, QEvent.Type.MouseMove, x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps, mods, button)
    _mouse(c, QEvent.Type.MouseButtonRelease, x1, y1, mods, button)


def click(c, tick, pitch, **kw):
    drag(c, (tick, pitch), (tick, pitch), steps=0, **kw)


def notes_of(session, track=TRK):
    return [(n.id, n.start, n.dur, n.pitch, n.vel) for n in session.notes(track)]


def mouse_lines(win):
    return [ln for ln in win.command_console.console_log.toPlainText().splitlines() if ln.startswith("# 滑鼠 › ")]


@pytest.fixture()
def env(qtbot, tmp_path):
    proj = _make_mini_project(tmp_path)
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=s, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.resize(1440, 900)
    win.show()
    win.execute_console_text(f'load "{proj}"')
    dlg = win.open_piano_roll(TRK)
    assert dlg is not None
    QApplication.processEvents()
    pr = dlg.piano_roll
    c = pr.canvas
    c.setFocus()
    h0 = len(s.history)
    return win, s, pr, c, h0, proj


def new_cmds(s, h0):
    return s.history[h0:]


# ───────────────────────── 測試 ─────────────────────────
def test_draw_note_by_click_echoes_command(env):
    win, s, pr, c, h0, _ = env
    assert not c._readonly and c.note_count() == 1
    click(c, 1925, 72)
    assert new_cmds(s, h0) == ["note add Violin_Lead_Long 2.1 C5 1/8 80"]
    assert (2, 1920, 240, 72, 80) in notes_of(s)
    assert "# 滑鼠 › note add Violin_Lead_Long 2.1 C5 1/8 80" in mouse_lines(win)
    assert c.note_count() == 2 and c.selected_ids() == [2]  # 新音符被選取，視圖已刷新


def test_draw_note_drag_sets_length_and_snap_off(env):
    win, s, pr, c, h0, _ = env
    drag(c, (1920, 70), (2400, 70))  # 拖一拍（1/16 吸附）
    assert new_cmds(s, h0) == ["note add Violin_Lead_Long 2.1 A#4 1/4 80"]
    pr.snap_check.setChecked(False)
    h1 = len(s.history)
    drag(c, (3000, 70), (3000 + 100, 70))
    cmd = s.history[h1:]
    assert len(cmd) == 1 and cmd[0].startswith("note add Violin_Lead_Long 2.3.")  # 無吸附：任意 tick
    pr.snap_check.setChecked(True)


def test_drag_move_commits_single_command(env):
    win, s, pr, c, h0, _ = env
    drag(c, (600, 76), (1080, 78))
    assert new_cmds(s, h0) == ["note move Violin_Lead_Long 1 +1 +2"]
    assert notes_of(s) == [(1, 720, 960, 78, 100)]
    # Alt＝不吸附
    h1 = len(s.history)
    drag(c, (900, 78), (900 + 60, 78), mods=Qt.KeyboardModifier.AltModifier)
    assert s.history[h1:] == ["note move Violin_Lead_Long 1 +0.125 +0"]
    assert notes_of(s)[0][1] == 780


def test_drag_preview_does_not_touch_project(env):
    win, s, pr, c, h0, _ = env
    x0, y0 = xy(c, 600, 76)
    _mouse(c, QEvent.Type.MouseButtonPress, x0, y0)
    _mouse(c, QEvent.Type.MouseMove, x0 + 60, y0 - 24)
    assert c._preview and len(s.history) == h0 and notes_of(s)[0][1] == 240  # 拖曳中只在本地預覽
    _mouse(c, QEvent.Type.MouseButtonRelease, x0 + 60, y0 - 24)
    assert len(s.history) == h0 + 1


def test_resize_by_right_edge(env):
    win, s, pr, c, h0, _ = env
    drag(c, (1199, 76), (1680, 76))
    assert new_cmds(s, h0) == ["note len Violin_Lead_Long 1 1/2."]
    assert notes_of(s) == [(1, 240, 1440, 76, 100)]


def test_delete_by_key_and_right_click(env):
    win, s, pr, c, h0, _ = env
    click(c, 600, 76)
    assert c.selected_ids() == [1]
    from PySide6.QtTest import QTest

    QTest.keyClick(c, Qt.Key.Key_Delete)
    assert new_cmds(s, h0) == ["note del Violin_Lead_Long 1"]
    assert notes_of(s) == []
    win.execute_console_text("undo")
    assert notes_of(s) == [(1, 240, 960, 76, 100)] and c.note_count() == 1
    h1 = len(s.history)
    drag(c, (600, 76), (600, 76), button=Qt.MouseButton.RightButton, steps=0)  # 右鍵刪除
    assert s.history[h1:] == ["note del Violin_Lead_Long 1"]


def test_select_rubber_band_shift_and_select_all(env):
    win, s, pr, c, h0, _ = env
    for t in (1920, 2400, 2880):
        win.execute_console_text(f"note add {TRK} {s.edit_model.format_position(t)} C5 1/8 80")
    h1 = len(s.history)
    pr.tool_select_btn.click()
    drag(c, (1800, 74), (2500, 70))  # 框選前兩個新音符
    assert c.selected_ids() == [2, 3]
    click(c, 2900, 72, mods=Qt.KeyboardModifier.ShiftModifier)  # Shift 加選
    assert c.selected_ids() == [2, 3, 4]
    from PySide6.QtTest import QTest

    c.set_selection([])
    QTest.keyClick(c, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert c.selected_ids() == [1, 2, 3, 4]
    assert len(s.history) == h1  # 選取不產生指令
    # 多選一起移動 → 多 id 形式
    drag(c, (1920, 72), (2400, 72))
    assert s.history[-1] == "note move Violin_Lead_Long 1 2 3 4 +1 +0"


def test_velocity_lane_drag_multi_select(env):
    win, s, pr, c, h0, _ = env
    win.execute_console_text(f"note add {TRK} 2.1 C5 1/8 90")
    h1 = len(s.history)
    c.set_selection([1, 2])
    x = c._tick_to_x(240) + 1.5
    y = c.height() - 4 - (c.VEL_H - 14) * 40 / 127.0
    _mouse(c, QEvent.Type.MouseButtonPress, x, c.height() - 4 - (c.VEL_H - 14) * 100 / 127.0)
    _mouse(c, QEvent.Type.MouseMove, x, y + 4)
    assert len(s.history) == h1
    _mouse(c, QEvent.Type.MouseMove, x, y)
    _mouse(c, QEvent.Type.MouseButtonRelease, x, y)
    v = c._vel_from_y(y)
    assert s.history[h1:] == [f"note vel Violin_Lead_Long 1 2 {v}"]
    assert all(n[4] == v for n in notes_of(s))


def test_quantize_button_selection_and_whole_track(env):
    win, s, pr, c, h0, _ = env
    for t in (1930, 2410, 2900):  # 與 1/16 格線差 10、10、20 tick
        win.execute_console_text(f"note add {TRK} {s.edit_model.format_position(t)} C5 1/8 80")
    pr.grid_combo.setCurrentText("1/16")
    c.set_selection([2])
    h1 = len(s.history)
    pr.quant_btn.click()
    assert s.history[h1:] == ["quantize Violin_Lead_Long 1/16 range 2.1.10-2.1.11"]
    starts = {i: st for i, st, *_ in notes_of(s)}
    assert starts[2] == 1920 and starts[3] == 2410 and starts[4] == 2900  # 只動被選取的
    c.set_selection([])
    pr.quant_strength.setValue(50)
    pr.quant_btn.click()
    assert s.history[-1] == "quantize Violin_Lead_Long 1/16 50%"
    starts = {i: st for i, st, *_ in notes_of(s)}
    assert starts[3] == 2405 and starts[4] == 2890  # 強度 50%：各自向格線走一半
    pr.quant_strength.setValue(100)
    pr.quant_btn.click()
    assert {i: st for i, st, *_ in notes_of(s)}[4] == 2880 and notes_of(s)[2][1] == 2400


def test_scale_selector_dims_rows(env):
    win, s, pr, c, h0, _ = env
    assert not c.dimmed_pitch(61)
    pr.scale_root_combo.setCurrentText("C")
    pr.scale_mode_combo.setCurrentText("大調")
    assert s.scale == ("C", "major")
    assert s.history[-1] == "scale C major"
    assert "# 滑鼠 › scale C major" in mouse_lines(win)
    assert c.dimmed_pitch(61) and c.dimmed_pitch(70) and not c.dimmed_pitch(60) and not c.dimmed_pitch(67)
    img = c.grab().toImage()
    y_in = int(c._pitch_to_y(62) + 3)
    y_out = int(c._pitch_to_y(61) + 3)
    xx = int(c._tick_to_x(5000))
    assert img.pixelColor(xx, y_in) != img.pixelColor(xx, y_out)  # 調外列的底色不同（變暗）
    win.execute_console_text("scale off")
    assert not c.dimmed_pitch(61) and pr.scale_mode_combo.currentData() == "off"
    h1 = len(s.history)
    pr.scale_mode_combo.setCurrentText("小調")
    pr.scale_mode_combo.setCurrentText("不限")
    assert s.scale is None and len(s.history) == h1 + 2


def test_chord_tool_adds_chord(env):
    win, s, pr, c, h0, _ = env
    pr.tool_chord_btn.click()
    pr.chord_combo.setCurrentText("maj7")
    click(c, 1920, 72)
    assert new_cmds(s, h0) == ["chord Violin_Lead_Long 2.1 C5 maj7 1/8 80"]
    added = [n for n in notes_of(s) if n[1] == 1920]
    assert sorted(n[3] for n in added) == [72, 76, 79, 83]
    assert len(c.selected_ids()) == 4
    pr.tool_draw_btn.click()


def test_ghost_notes_toggle(env):
    win, s, pr, c, h0, _ = env
    assert not c._ghosts
    pr.ghost_check.setChecked(True)
    assert c._ghosts and all(len(g) == 4 for g in c._ghosts)
    groups = {g[0] for g in c._ghosts}
    assert any(g.endswith("/Piano") or "Piano" in g for g in groups) or len(groups) > 1
    assert not c.grab().isNull()
    pr.ghost_check.setChecked(False)


def test_copy_paste_at_playhead_and_mouse(env):
    win, s, pr, c, h0, _ = env
    from PySide6.QtTest import QTest

    click(c, 600, 76)
    QTest.keyClick(c, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    c._mouse_pos = None
    c.set_playhead_s(2.0)  # 120 BPM → 第 5 拍 = tick 1920
    QTest.keyClick(c, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    assert s.history[h0:] == ["note copy Violin_Lead_Long 1 to 2.1"]
    assert (2, 1920, 960, 76, 100) in notes_of(s)
    assert c.selected_ids() == [2]
    # 滑鼠位置貼上（吸附到格線）
    c._mouse_pos = xy(c, 3600, 70)
    c.paste_at(c._snap(c._x_to_tick(c._mouse_pos[0])))
    assert (3, 3600, 960, 76, 100) in notes_of(s)
    # 來源被改動後貼上 → 以 note add 重建剪貼簿內容
    win.execute_console_text("note del Violin_Lead_Long 1")
    c.paste_at(7680)
    assert s.history[-1].startswith("note add Violin_Lead_Long 5.1 E5 ")
    assert any(n[1] == 7680 and n[3] == 76 for n in notes_of(s))


def test_undo_in_terminal_updates_roll(env):
    win, s, pr, c, h0, _ = env
    click(c, 1925, 72)
    assert c.note_count() == 2
    win.execute_console_text("undo")
    assert c.note_count() == 1 and c.selected_ids() == []
    win.execute_console_text(f"note add {TRK} 3.1 E4 1/4 70")
    assert c.note_count() == 2
    # 終端機輸入式的編輯（source=typed）同樣刷新
    win.execute_console_text(f"note del {TRK} 1")
    assert c.note_count() == 1


def test_dialog_close_detaches_callback(env):
    win, s, pr, c, h0, _ = env
    n = len(s.on_edit_changed)
    win._open_piano_rolls[0].close()
    assert len(s.on_edit_changed) == n - 1


def test_replay_mouse_commands_yields_same_midi(env, tmp_path):
    win, s, pr, c, h0, proj = env
    pr.snap_check.setChecked(False)
    for t, p in ((1920, 72), (2500, 69), (3300, 74)):  # 加 3 音
        click(c, t, p)
    pr.snap_check.setChecked(True)
    ids = [n[0] for n in notes_of(s)]
    click(c, 600, 76)  # 刪 1 音（原音符）
    from PySide6.QtTest import QTest

    QTest.keyClick(c, Qt.Key.Key_Delete)
    drag(c, (2510, 69), (2990, 71))  # 移 1 音
    pr.tool_select_btn.click()
    c.select_all()
    pr.quant_btn.click()  # 量化
    cmds = new_cmds(s, h0)
    assert [x.split()[0] for x in cmds] == ["note", "note", "note", "note", "note", "quantize"]
    assert [ln[len("# 滑鼠 › "):] for ln in mouse_lines(win)][-len(cmds):] == cmds  # 回顯與歷史一致
    final = {k: [(n.start, n.dur, n.pitch, n.vel) for n in s.notes(k)] for k in s.edit_model.keys()}
    assert ids and len(final[TRK]) == 3

    proj2 = _make_mini_project(tmp_path / "replay")
    s2 = ConsoleSession(workspace_dir=tmp_path / "ws2", host_kind="fake")
    assert s2.execute_script(f'load "{proj2}"')[0].ok
    s2.execute_script("\n".join(cmds))
    final2 = {k: [(n.start, n.dur, n.pitch, n.vel) for n in s2.notes(k)] for k in s2.edit_model.keys()}
    assert final2 == final


def test_5000_notes_paint_under_16ms(qtbot, tmp_path):
    from eunomos.gui.theme import ThemeManager
    from eunomos.gui.widgets.piano_roll import PianoRollWidget

    tm = ThemeManager()
    w = PianoRollWidget(theme_manager=tm)
    qtbot.addWidget(w)
    w.resize(1200, 640)
    w.show()
    tpb = 480
    notes = []
    for i in range(5000):
        s = i * 96
        notes.append((s, s + 90 + (i % 5) * 60, 48 + (i * 7) % 40, 40 + i % 80, i + 1))
    end = notes[-1][1]
    bars = [(b * 1920, b + 1, 1920, 480) for b in range(end // 1920 + 3)]
    c = w.canvas
    c.set_content(notes, tpb=tpb, bars=bars, tmap=None, end_tick=end + 1920)
    assert c.note_count() == 5000
    c.center_on_notes()
    img = QImage(c.size(), QImage.Format.Format_ARGB32_Premultiplied)

    def frame() -> float:
        t0 = time.perf_counter()
        c.render(img)
        return (time.perf_counter() - t0) * 1000.0

    frame()  # 暖機
    times = []
    for i in range(30):  # 捲動
        c.set_scroll(sx=i * 900)
        times.append(frame())
    for z in (20, 40, 80, 160, 320, 160, 80, 40, 20, 8):  # 縮放（含全曲縮到最小：視窗內約 5000 音符）
        c.set_zoom(z)
        c.set_scroll(sx=0)
        times.append(frame())
        c.set_selection(list(range(1, 400, 3)))
        times.append(frame())
        c.set_selection([])
    mean = statistics.mean(times)
    print(f"piano roll 5000 notes: mean {mean:.2f} ms, max {max(times):.2f} ms")
    assert mean < 16.0
    assert statistics.median(times) < 16.0
