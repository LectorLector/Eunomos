"""U2 編曲視圖編輯 GUI 測試：滑鼠 → 一條指令 → 專案狀態；復原歷史；自動存檔計時器。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.widgets import arrangement_view as av
from tests.test_phase3 import _make_mini_project


def _mouse(c, kind, x, y, mods=Qt.KeyboardModifier.NoModifier):
    p = QPointF(float(x), float(y))
    btn = Qt.MouseButton.LeftButton
    if kind == QEvent.Type.MouseMove:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), Qt.MouseButton.NoButton, btn, mods)
    elif kind == QEvent.Type.MouseButtonRelease:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), btn, Qt.MouseButton.NoButton, mods)
    else:
        ev = QMouseEvent(kind, p, c.mapToGlobal(p), btn, btn, mods)
    QApplication.sendEvent(c, ev)


def _drag(c, x0, x1, y, mods=Qt.KeyboardModifier.NoModifier):
    _mouse(c, QEvent.Type.MouseButtonPress, x0, y, mods)
    for i in range(1, 5):
        _mouse(c, QEvent.Type.MouseMove, x0 + (x1 - x0) * i / 4, y, mods)
    _mouse(c, QEvent.Type.MouseButtonRelease, x1, y, mods)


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
    return win, s, win.arrangement_view, win.arrangement_view.canvas


def _mouse_lines(win):
    return [ln for ln in win.command_console.console_log.toPlainText().splitlines() if ln.startswith("# 滑鼠 › ")]


def test_section_drag_commits_one_command(env):
    win, s, arr, c = env
    sec = s.sections[0]
    a = int(sec["bar_start"])
    h0 = len(s.history)
    y = c._scroll_y + 6  # 尺標上排：移動段落
    x0 = c._time_to_x(c.bar_start_s(a)) + 4
    x1 = c._time_to_x(c.bar_start_s(a + 2)) + 4
    _drag(c, x0, x1, y)
    assert s.history[h0:] == [f"section move {sec['name']} {a + 2}"]
    assert next(x for x in s.sections if x["name"] == sec["name"])["bar_start"] == a + 2
    assert f"# 滑鼠 › section move {sec['name']} {a + 2}" in _mouse_lines(win)


def test_loop_shift_drag_sets_range_and_shades(env):
    win, s, arr, c = env
    h0 = len(s.history)
    y = c._scroll_y + 6
    _drag(c, c._time_to_x(c.bar_start_s(2)) + 4, c._time_to_x(c.bar_start_s(4)) + 4, y, Qt.KeyboardModifier.ShiftModifier)
    assert s.history[h0:] == ["loop 2-4"] and s.loop_range == (2, 4)
    assert c._loop == (2, 4)  # 視圖已由 on_edit_changed 刷新
    assert c.grab().toImage().width() > 0  # 繪製（含循環底色）不出錯


def test_track_add_via_context_menu(env, monkeypatch):
    win, s, arr, c = env
    monkeypatch.setattr(av, "_ask_text", lambda *a, **k: "Harp orchestra harp")
    menu = arr.build_context_menu(QPointF(c.HEADER_W + 20, c.RULER_H + 5))
    h0 = len(s.history)
    next(a for a in menu.actions() if a.text() == "新增軌道…").trigger()
    assert s.history[h0:] == ["track add Harp orchestra harp"]
    assert "Harp" in arr.lane_ids
    assert any(t["id"] == "Harp" for t in s.recipe["tracks"])


def test_history_click_undoes_to_that_point(env):
    win, s, arr, c = env
    n0 = len(s.undo_entries)
    win.execute_console_text("loop 1-2", source="mouse")
    win.execute_console_text("loop 3-4", source="mouse")
    lw = win.history_list
    assert lw.count() == len(s.undo_entries) + 1 and lw.item(lw.count() - 1).text().endswith("loop 3-4")
    win._on_history_clicked(lw.item(n0 + 1))  # 第一條 loop 之後
    assert s.loop_range == (1, 2) and len(s.undo_entries) == n0 + 1
    win._on_history_clicked(lw.item(n0))
    assert s.loop_range is None and len(s.undo_entries) == n0
    assert lw.count() == n0 + 1


def test_autosave_timer_only_when_dirty(env, monkeypatch):
    win, s, arr, c = env
    calls = []
    monkeypatch.setattr(s, "autosave", lambda reason="manual": calls.append(reason))
    assert win.autosave_timer.interval() == 120_000
    win.autosave_timer.timeout.emit()
    assert calls == []
    win.execute_console_text("note add Violin_Lead_Long 2.1 C5 1/8 80", source="mouse")
    assert s.edit_dirty
    win.autosave_timer.timeout.emit()
    assert calls == ["timer"]
