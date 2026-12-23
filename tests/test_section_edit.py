"""單獨編輯一段：打開那一段、外面動不到、在捲簾請 AI 改、鎖住的音、循環這一段。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, Qt

from .test_u2_pianoroll import TRK, _mouse, click, drag, env, mouse_lines, notes_of, xy  # noqa: F401


@pytest.fixture()
def roll(env):  # noqa: F811
    win, s = env[0], env[1]
    s.recipe["sections"] = [{"name": "開頭", "bar_start": 1, "bar_end": 1}, {"name": "中間", "bar_start": 2, "bar_end": 2}]
    dlg = win.open_piano_roll(TRK)
    return s, win, dlg.piano_roll


def test_open_one_section_only(roll):
    s, win, pr = roll
    c = pr.canvas
    assert [pr.where_combo.itemText(i)[:2] for i in range(3)] == ["整首", "開頭", "中間"]
    win.execute_console_text(f"note add {TRK} 2.1 C5 1 90")
    win.execute_console_text(f"note add {TRK} 3.1 E5 1 90")
    pr.open_section(1)
    a, b = s.edit_model.bar_to_tick(2), s.edit_model.bar_to_tick(3)
    assert c._span == (a, b) and c._sx <= a * c._ppt and c._sx + c._grid_w() >= b * c._ppt - 1
    before = notes_of(s)
    click(c, 100, 60)  # 別段：點不出音，也刪不掉
    assert notes_of(s) == before
    c.set_selection(c._by_id)
    c.setFocus()
    c.set_selection(set())
    c.cmd_tool("push", "9")
    outside = [n for n in before if not a <= n[1] < b]
    assert [n for n in notes_of(s) if not a <= n[1] < b] == outside and notes_of(s) != before
    pr.open_section(-1)
    assert c._span is None


def test_drawn_note_is_locked_and_marked(roll):
    s, win, pr = roll
    pr.open_section(1)
    c = pr.canvas
    a = s.edit_model.bar_to_tick(2)
    n0 = len(notes_of(s))
    win.execute_console_text(f"note add {TRK} 2.1 C5 1 100", source="mouse")
    assert len(notes_of(s)) == n0 + 1 and len(c._own) == 1
    c.set_selection(c._own)
    assert pr.lock_btn.text() == "解開"
    pr.lock_btn.click()
    assert not c._own and a <= next(n for n in notes_of(s) if n[3] == 72)[1]


def test_ask_sends_the_place(roll):
    s, win, pr = roll
    c, sent = pr.canvas, []
    pr.asked.disconnect()
    pr.asked.connect(lambda script, said: sent.append((script, said)))
    assert not pr.redo_btn.isEnabled()  # 還沒選地方
    pr.open_section(1)
    pr.redo_btn.click()
    pr.ask_edit.setText('往上走 "一點"')
    pr.ask_btn.click()
    for at in ("1.1", "1.3"):
        win.execute_console_text(f"note add {TRK} {at} C5 1 90")
    ids = sorted(n[0] for n in notes_of(s))[:2]
    pr.open_section(-1)
    c.set_selection(ids)
    pr.redo_btn.click()
    pr.band_check.setChecked(True)
    pr.redo_btn.click()
    assert sent[0] == (f"song redo {TRK} 2-2\nrun", "")
    assert sent[1] == (f'song ask {TRK} 2-2 "往上走 一點"\nrun', "往上走 一點")
    assert sent[2][0].startswith(f"song redo {TRK} ids {ids[0]},{ids[1]}")
    assert sent[3][0].startswith("song redo all 1-")


def test_pick_bars_on_the_ruler(roll):
    s, win, pr = roll
    c = pr.canvas
    m, shift = s.edit_model, Qt.KeyboardModifier.ShiftModifier
    x0, x1 = c._tick_to_x(m.bar_to_tick(1) + 60), c._tick_to_x(m.bar_to_tick(2) + 60)
    _mouse(c, QEvent.Type.MouseButtonPress, x0, 5, shift)
    _mouse(c, QEvent.Type.MouseMove, x1, 5, shift)
    _mouse(c, QEvent.Type.MouseButtonRelease, x1, 5, shift)
    assert c.picked_bars() == (m.bar_to_tick(1), m.bar_to_tick(3)) and pr.scope() == "1-2"
    assert pr.scope_label.text() == "第 1～2 小節"


def test_loop_and_window(roll):
    s, win, pr = roll
    win.open_piano_roll(TRK, 1)
    pr = win._open_piano_rolls[-1].piano_roll
    assert pr._section == 1
    pr.loop_check.click()
    assert s.loop_range == (2, 2)
    pr.loop_check.click()
    assert s.loop_range is None
    pr.set_busy(True)
    assert not pr.redo_btn.isEnabled() and not pr.ask_edit.isEnabled()
    pr.set_busy(False)
    win.open_piano_roll(TRK)
    assert win._open_piano_rolls[-1].piano_roll._section == 1  # 換一軌還在同一段
    assert not win.grab().isNull()

