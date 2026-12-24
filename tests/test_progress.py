"""進度條：從頭到尾只有一條，只往前走。"""

from __future__ import annotations

import re

import pytest
from PySide6.QtWidgets import QPushButton

from eunomos.gui.main_window import ScriptProgress
from eunomos.gui.widgets.chat_panel import ChatPanel
from eunomos.gui.widgets.flow_cards import AUTO

from .test_flow import quiet  # noqa: F401
from .test_song import do, session  # noqa: F401

STEPS = [[0, 33, 67], [0, 20, 40, 60, 80], [0], [1, 30, 60, 61, 85, 88, 100]]


@pytest.mark.parametrize("script", [AUTO, "song fresh\n" + AUTO, "song write\nbalance\nrun", "run"])
def test_the_bar_only_moves_forward_and_ends_full(script):
    t, seen = ScriptProgress(script), []
    n = len(script.splitlines())
    for k, steps in enumerate(([[0]] * n + STEPS)[-n:]):
        t.line(k)
        seen += [t.at(x) for x in steps]
    assert seen == sorted(seen) and seen[-1] == 100 and seen[0] < 5


def test_one_sentence_that_starts_several_jobs_does_not_jump_back():
    t = ScriptProgress('ai "再熱鬧一點"')
    seen = [t.at(x) for x in (0, 50, 100, 1, 60, 85, 100)]
    assert seen == sorted(seen) and len(set(seen)) >= 5 and seen[2] < 80


def test_asking_shows_no_percentage_and_says_nothing_is_written_yet(session, quiet, monkeypatch):  # noqa: F811
    from eunomos.ai.talk import Talk

    monkeypatch.setattr(Talk, "ask", lambda self, *a, **k: "用在哪裡？")
    seen = []
    session.stage_progress_cb = lambda stage, cur, total, text: seen.append(total)
    chat = ChatPanel(session)
    chat.show_results([do(session, "song start 下雨天的便利商店")])
    assert seen and set(seen) == {0}
    assert any("還沒開始寫" in w.text() for w in chat.findChildren(type(chat.progress_text)))


def test_every_version_moves_the_bar_a_little(session):  # noqa: F811
    seen = []
    session.stage_progress_cb = lambda stage, cur, total, text: seen.append((cur / total, text))
    session._steps = (1, 4)
    session._song_says("正在寫「開頭」")
    for _ in range(40):
        session._song_says("")
    session._steps = (2, 4)
    session._song_says("正在寫「結尾」")
    bar = [a for a, _ in seen]
    session._song_says("正在打開音樂模型")
    session._song_says("")
    assert seen.pop()[1] == "正在寫「結尾」" and seen.pop()
    assert bar == sorted(bar) and bar[1] > bar[0] and {t for _, t in seen[:-1]} == {"正在寫「開頭」"} and seen[-1] == (0.5, "正在寫「結尾」")


def test_a_long_step_keeps_counting(session, quiet):  # noqa: F811
    chat = ChatPanel(session)
    chat.set_busy(True)
    chat.show_progress(40, 100, "正在寫「開頭」，第 1 段，共 4 段")
    a = chat.progress_text.text()
    chat._since -= 75
    chat._tick()
    assert re.search(r"1:1\d$", chat.progress_text.text()) and chat.progress_text.text() != a
    chat.show_progress(0, 0, "正在聽你說的話")
    assert chat.progress_bar.maximum() == 0
    chat.set_busy(False)
    assert not chat._clock.isActive()


def _breaks(session, monkeypatch, times):
    """讓音樂模型在寫第二段的時候沒有回應幾次。"""
    from eunomos.ai.amt import MusicModelError

    real, left = type(session)._write_section, [times]

    def write(self, composer, song, theme, parts, i, some):
        if i == 1 and left[0]:
            left[0] -= 1
            raise MusicModelError("音樂模型沒有正確回應")
        return real(self, composer, song, theme, parts, i, some)

    monkeypatch.setattr(type(session), "_write_section", write)


def test_one_silent_answer_does_not_stop_the_song(session, quiet, monkeypatch):  # noqa: F811
    _breaks(session, monkeypatch, 1)
    do(session, "song auto")
    do(session, "song write")
    assert session.unwritten() == []


def test_a_half_written_song_offers_to_go_on_first(session, quiet, monkeypatch):  # noqa: F811
    _breaks(session, monkeypatch, 2)
    chat = ChatPanel(session)
    chat.show_results([do(session, "song auto"), do(session, "song write")])
    first = lambda: [(b.text(), b.property("role")) for b in chat._actions.findChildren(QPushButton)][0]
    assert session.unwritten() and first() == ("接著寫", "ton")
    do(session, "song write rest")
    assert session.unwritten() == []
    chat.show_results([do(session, "song write 1")])
    assert first() == ("就用這個", "ton")
    chat.show_results([do(session, "song take 1 1")])
    assert first()[0] != "就用這個"


def test_replies_are_short_and_use_the_names_on_screen(session, quiet):  # noqa: F811
    chat = ChatPanel(session)
    do(session, "song auto")
    do(session, "song write")
    t = session.recipe["tracks"][0]
    r = type("R", (), {"op": "phrase", "ok": True, "message": f"把 {t['id']} 往左移", "data": {}})()
    assert t["id"] not in chat._plain(r) and "往左移" in chat._plain(r)
    b = type("R", (), {"op": "balance", "ok": True, "message": "整首混音調好了。甲。乙", "data": {"did": ["甲", "乙"]}})()
    assert chat._plain(b) == "整首混音調好了。"


def test_answered_buttons_go_away(session, quiet):  # noqa: F811
    chat = ChatPanel(session)
    chat._offer([("甲", "x", "ton")])
    old = chat._actions
    chat._offer([("乙", "y", "ton")])
    assert old.isHidden() and not chat._actions.isHidden()
