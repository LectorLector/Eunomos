"""全部用預設：一路按主要的按鈕，就會有一個寫好的新專案。用假模型。"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QPushButton

from eunomos.console.executor import ConsoleExecutionError
from eunomos.gui.widgets.chat_panel import HELLO, PROMPT, PROMPTS, ChatPanel
from eunomos.gui.widgets.flow_cards import AUTO, PageCard, PlanCard
from eunomos.gui.widgets.fx_dialogs import free_name
from eunomos.gui.widgets.hum_dialog import HumDialog

from .test_flow import fast, quiet, talked  # noqa: F401
from .test_song import do, session, snap  # noqa: F401

NOTES = "hum notes 60:1 62:1 64:1 67:1 64:1 62:1 60:2"


def projects(s):
    return sorted(p.name for p in s.projects_dir.iterdir() if (p / "recipe.json").exists() or any(p.glob("*.json"))) if s.projects_dir.is_dir() else []


def write(s, script):
    for line in script.splitlines():
        if line.split()[0] in ("song", "hum"):
            do(s, line)


def main_button(chat):
    """畫面上最顯眼、按得到的那一個。"""
    here = [w for w in [*chat._cards, chat._actions] if w is not None and w.isEnabled()]
    found = [b for w in here for b in w.findChildren(QPushButton) if b.property("role") == "ton" and b.isEnabled()]
    assert len(found) == 1  # 主要的按鈕只有一個，不用猜
    return found[0]


def test_nothing_filled_in_still_makes_one_song(session):  # noqa: F811
    write(session, f"song fresh\n{AUTO}")
    assert len(projects(session)) == 1 and any(snap(session).values()) and not session.unwritten()


def test_a_hummed_tune_is_written_without_any_question(session, quiet):  # noqa: F811
    sent = []
    d = HumDialog(session, lambda s: sent.append(s))
    do(session, NOTES)
    d.refresh()
    d.grow_btn.click()
    assert sent == [f"hum tune\n{AUTO}"]
    write(session, sent[0])
    assert len(projects(session)) == 1 and any(snap(session).values())
    assert session.recipe["ui"]["song"]["hum"]
    d.set_joining(True)
    d.grow_btn.click()
    assert sent[-1] == "hum tune"
    d.close()


@pytest.mark.parametrize("way", ["ask", "page", "plan", "back"])
def test_the_main_button_never_goes_in_a_circle(session, quiet, way):  # noqa: F811
    """使用者 2026-12 遇到的：自己的旋律、整頁空白，一直回到同一頁，還多出一個空的專案。"""
    chat = ChatPanel(session)
    sent = []
    chat.command_requested.connect(sent.append)

    def go(line):
        chat.show_results([do(session, line)])

    if way == "ask":
        go("song start 下雨天的便利商店")
        if chat._step != "ask":
            pytest.skip("這次沒有問題要問")
    else:
        do(session, NOTES)
        go("hum tune")
        assert isinstance(chat._cards[0], PageCard)
    if way in ("plan", "back"):
        go("song tune 1")
        assert isinstance(chat._cards[0], PlanCard)
    if way == "back":
        go("song back")
        go("song tune 1")
        assert len(projects(session)) == 1
        go("song back")
    main_button(chat).click()
    assert sent[-1].endswith("song write\nbalance\nrun")
    write(session, sent[-1])
    assert len(projects(session)) == 1 and any(snap(session).values())


def test_after_the_song_is_written_no_old_step_comes_back(session, quiet):  # noqa: F811
    chat = ChatPanel(session)
    do(session, NOTES)
    chat.show_results([do(session, x) for x in f"hum tune\n{AUTO}".splitlines() if x.split()[0] in ("song", "hum")])
    assert not chat._cards and chat._step == ""
    assert "整首再寫一版" in [b.text() for b in chat._actions.findChildren(QPushButton)]


def test_another_tune_replaces_the_unwritten_plan(session):  # noqa: F811
    talked(session)
    do(session, "song tunes")
    do(session, "song tune 1")
    home, plan = session.recipe_path, session.recipe["ui"]["song"]["plan"]
    do(session, "song back")
    do(session, "song tune 2")
    assert session.recipe_path == home and session.recipe["ui"]["song"]["plan"] != plan
    t = session.flow.tunes[1]
    assert session.song.bpm == round(t.bpm) or session.song.bpm == t.bpm
    do(session, "song write")
    assert any(snap(session).values())
    do(session, "song back")
    do(session, "song tune 1")
    assert session.recipe_path != home and len(projects(session)) == 2  # 寫好的歌留著


def test_a_new_song_does_not_inherit_the_old_talk(session):  # noqa: F811
    talked(session)
    do(session, "song fresh")
    assert session.flow is None and session.kept_ideas()
    with pytest.raises(ConsoleExecutionError):
        do(session, "song page")


def test_no_examples_on_the_first_screen():
    assert "例如" not in "".join([HELLO, PROMPT, *PROMPTS.values()]) and len(HELLO) < 30


def test_a_new_project_already_has_a_free_name(tmp_path):
    a = free_name(str(tmp_path))
    (tmp_path / a).mkdir()
    b = free_name(str(tmp_path))
    assert a and b != a
