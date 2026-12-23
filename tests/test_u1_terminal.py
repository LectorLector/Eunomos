"""U1 終端機測試（pytest-qt，offscreen）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.terminal_logic import (
    History,
    TermContext,
    complete,
    group_key_by_rule,
    known_verbs,
    palette_filter,
    tokenize_spans,
)
from tests.test_phase3 import _make_mini_project


@pytest.fixture()
def win(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("EUNOMOS_CONFIG_DIR", str(tmp_path / "cfg"))
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    w = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(w)
    w.show()
    w.execute_console_text(f'load "{proj}"')
    w._proj = proj
    return w


def _type(qtbot, term, text):
    qtbot.keyClicks(term.console_input, text)


def _key(qtbot, term, key, mod=Qt.KeyboardModifier.NoModifier):
    qtbot.keyClick(term.console_input, key, mod)


def _line_formats(doc_block):
    return {
        (f.start, f.length): (f.format.foreground().color().name(), int(f.format.fontWeight()))
        for f in doc_block.layout().formats()
    }


def _fg(fmt) -> str:
    return fmt[0]


def test_verbs_derived_from_parser():
    from eunomos.console.parser import VALID_OPS

    assert set(known_verbs()) == set(VALID_OPS)


def test_group_rule():
    assert group_key_by_rule("Piano") == "keys"
    assert group_key_by_rule("cello") == "strings"
    assert group_key_by_rule("brass") == "winds"
    assert group_key_by_rule("timpani") == "perc"


def test_spans_for_sample_line(win):
    term = win.command_console
    line = 'set extra_db Violin_Lead_Long -3.5 "D:\\Music\\x"'
    spans = {(s.kind, line[s.start : s.end]) for s in tokenize_spans(line, term.ctx)}
    assert ("verb", "set") in spans
    assert ("track", "Violin_Lead_Long") in spans
    assert ("num", "-3.5") in spans
    assert ("str", '"D:\\Music\\x"') in spans


def test_live_input_coloring_uses_theme_colors(qtbot, win):
    term = win.command_console
    term.console_input.setPlainText("set pan Violin_Lead_Long 0.25")
    fm = _line_formats(term.console_input.document().firstBlock())
    colors = {k: _fg(v) for k, v in fm.items()}
    key = term.ctx.key_for_track("Violin_Lead_Long")
    assert QColor(term.color("group_" + key)).name() in colors.values()
    assert QColor(term.color("num")).name() in colors.values()
    verb_fmt = fm[(0, 3)]
    assert verb_fmt[1] >= 700


def test_history_echo_and_result_lines_colored(qtbot, win):
    term = win.command_console
    term.echo_typed("set wet Piano 0.2")
    term.append_log("[OK] 完成 3.96 s")
    term.append_log("[ERR] 壞了")
    blocks = []
    b = term.console_log.document().begin()
    while b.isValid():
        blocks.append(b)
        b = b.next()
    texts = [x.text() for x in blocks]
    i_echo = texts.index("Eunomos › set wet Piano 0.2")
    fm = _line_formats(blocks[i_echo])
    assert QColor(term.color("accent")).name() in {_fg(v) for v in fm.values()}
    i_ok = [i for i, t in enumerate(texts) if t.startswith("  ✓ 完成")][0]
    assert QColor(term.color("ok")).name() in {_fg(v) for v in _line_formats(blocks[i_ok]).values()}
    i_err = [i for i, t in enumerate(texts) if t.startswith("  ✗ 壞了")][0]
    assert QColor(term.color("clip")).name() in {_fg(v) for v in _line_formats(blocks[i_err]).values()}


def test_recolors_when_theme_changes(qtbot, win):
    term = win.command_console
    win.execute_console_text("theme dark")
    dark_accent = term.color("accent")
    win.execute_console_text("theme light")
    assert term.color("accent") != dark_accent
    assert term.color("term") == win.theme_manager.tokens["colors"]["term"]


def test_tab_completion_and_ghost(qtbot, win):
    term = win.command_console
    ids = [t["id"] for t in win.session.recipe["tracks"]]
    assert "Violin_Lead_Long" in ids
    # 動詞
    comp = complete("ru", term.ctx)
    assert comp.candidates == ["run"]
    # 軌名＋行內灰字
    _type(qtbot, term, "set wet Vio")
    assert term.console_input.ghost == "lin_Lead_Long"
    assert "個符合" in term.hint_label.text()
    _key(qtbot, term, Qt.Key.Key_Tab)
    assert term.console_input.toPlainText() == "set wet Violin_Lead_Long"
    assert term.console_input.ghost == ""


def test_tab_cycles_candidates(qtbot, win):
    term = win.command_console
    _type(qtbot, term, "set wet Strings_")
    n = len(complete("set wet Strings_", term.ctx).candidates)
    assert n >= 2
    _key(qtbot, term, Qt.Key.Key_Tab)
    first = term.console_input.toPlainText()
    _key(qtbot, term, Qt.Key.Key_Tab)
    second = term.console_input.toPlainText()
    assert first != second
    assert second.startswith("set wet Strings_")


def test_group_param_and_verb_completion(win):
    ctx = win.command_console.ctx
    assert "orchestra" in complete("set group ", ctx).candidates
    assert "tp_target" in complete("set master ", ctx).candidates
    assert {"master", "review", "wav", "stems"} <= set(complete("export ", ctx).candidates)
    assert "theme" in complete("th", ctx).candidates


def test_path_completion_after_load(tmp_path):
    (tmp_path / "AlphaProj").mkdir()
    (tmp_path / "Alpha Two").mkdir()
    (tmp_path / "beta.txt").write_text("x", encoding="utf-8")
    ctx = TermContext()
    comp = complete(f'load "{tmp_path}{"\\" if "\\" in str(tmp_path) else "/"}Al', ctx)
    names = [Path(c.strip('"').rstrip("\\/")).name for c in comp.candidates]
    assert "AlphaProj" in names and "Alpha Two" in names
    comp2 = complete(f"import_wav {tmp_path}{'\\' if '\\' in str(tmp_path) else '/'}be", ctx)
    assert any(c.endswith("beta.txt") for c in comp2.candidates)


def test_history_up_down_and_persistence(qtbot, win, tmp_path):
    term = win.command_console
    hist_file = Path(win.session.workspace_dir) / "terminal_history.txt"
    for cmd in ("status", "history", "check_nothing_here"):
        term.console_input.setPlainText(cmd)
        term.submit()
    assert hist_file.is_file()
    _type(qtbot, term, "dra")
    _key(qtbot, term, Qt.Key.Key_Up)
    assert term.console_input.toPlainText() == "check_nothing_here"
    _key(qtbot, term, Qt.Key.Key_Up)
    assert term.console_input.toPlainText() == "history"
    _key(qtbot, term, Qt.Key.Key_Down)
    assert term.console_input.toPlainText() == "check_nothing_here"
    _key(qtbot, term, Qt.Key.Key_Down)
    assert term.console_input.toPlainText() == "dra"  # 回到草稿
    h2 = History(hist_file)
    assert h2.items[-3:] == ["status", "history", "check_nothing_here"]


def test_history_keeps_last_500(tmp_path):
    p = tmp_path / "h.txt"
    h = History(p)
    for i in range(520):
        h.add(f"status {i}")
    assert len(History(p).items) == 500
    assert History(p).items[-1] == "status 519"


def test_ctrl_r_reverse_search(qtbot, win):
    term = win.command_console
    for cmd in ("status", "set pan Piano 0.1", "history", "set pan Flute_Echo 0.2"):
        term.history.add(cmd)
    _key(qtbot, term, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    _type(qtbot, term, "pan")
    assert term.console_input.toPlainText() == "set pan Flute_Echo 0.2"
    _key(qtbot, term, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    assert term.console_input.toPlainText() == "set pan Piano 0.1"
    _key(qtbot, term, Qt.Key.Key_Return)
    assert term.console_input.toPlainText() == "set pan Piano 0.1"
    assert term._rs_active is False
    # Esc 還原
    term.console_input.setPlainText("keep")
    _key(qtbot, term, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    _type(qtbot, term, "status")
    assert term.console_input.toPlainText() == "status"
    _key(qtbot, term, Qt.Key.Key_Escape)
    assert term.console_input.toPlainText() == "keep"


def test_palette_fuzzy_and_insert(qtbot, win):
    res = palette_filter("mstrtp")
    assert res and "tp_target" in res[0][0] or any("tp_target" in t for t, _ in res)
    term = win.command_console
    _key(qtbot, term, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    pal = term.palette
    assert pal is not None and pal.isVisible()
    qtbot.keyClicks(pal.filter_edit, "wet")
    assert pal.list.count() >= 1
    assert pal.list.item(0).data(Qt.ItemDataRole.UserRole).startswith("set wet")
    qtbot.keyClick(pal.filter_edit, Qt.Key.Key_Return)
    assert term.console_input.toPlainText().startswith("set wet <軌>")
    assert term.console_input.textCursor().selectedText() == "<軌>"


def test_mouse_echo_then_undo_restores(qtbot, win):
    term = win.command_console
    strip = win.track_strips["Violin_Lead_Long"]
    before = float(win.session.recipe["tracks"][5]["mix"]["extra_db"])
    strip.gain_spin.setValue(before + 4.0)
    log = term.console_log.toPlainText()
    assert "# 滑鼠 › set extra_db Violin_Lead_Long" in log
    assert float(win.session.recipe["tracks"][5]["mix"]["extra_db"]) == pytest.approx(before + 4.0)
    # 在終端機打 undo
    term.console_input.setPlainText("undo")
    _key(qtbot, term, Qt.Key.Key_Return)
    assert "Eunomos › undo" in term.console_log.toPlainText()
    assert float(win.session.recipe["tracks"][5]["mix"]["extra_db"]) == pytest.approx(before)


def test_group_gain_and_master_mode_echo(qtbot, win):
    win.group_spins["orchestra"].setValue(-2.0)
    assert "# 滑鼠 › set group orchestra" in win.command_console.console_log.toPlainText()


def test_typed_multiline_paste_runs_as_script(qtbot, win):
    term = win.command_console
    term.console_input.setPlainText("set pan Piano 0.3\nset wet Piano 0.1")
    _key(qtbot, term, Qt.Key.Key_Return)
    assert win.session.history[-2].startswith("set pan Piano 0.3")
    assert win.session.history[-1].startswith("set wet Piano 0.1")


def test_ctrl_c_cancels_running_task(qtbot, win):
    term = win.command_console
    worker = win.run_command_async("run")
    assert worker is not None and win.is_task_running()
    assert term.busy and term.progress_active
    qtbot.keyClick(term.console_input, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert worker.cancel_event.is_set()
    assert "^C" in term.console_log.toPlainText()
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)
    assert term.progress_active is False
    assert term.busy is False


def test_progress_line_updates_in_place(qtbot, win):
    term = win.command_console
    term.show_progress(10, 100, "分軌")
    term.show_progress(60, 100, "混音")
    text = term.console_log.toPlainText()
    assert text.count("▸") == 1 and "60%" in text and "混音" in text
    term.append_line("其他訊息")
    assert term.console_log.toPlainText().rstrip().endswith("混音")  # 進度行永遠在最下面
    term.end_progress()
    assert "▸" not in term.console_log.toPlainText()


def test_legacy_attributes(win):
    assert win.console_input is win.command_console.console_input
    assert win.console_log is win.command_console.console_log
    for n in ("console_run_btn", "undo_btn", "check_btn"):
        assert getattr(win, n) is not None
    assert win.command_console.objectName() == "CommandConsole"
