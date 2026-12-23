"""把聊到一半的想法存起來、留好幾份、之後打開接著做。"""

from __future__ import annotations

import pytest

from eunomos.console.executor import ConsoleExecutionError

from .test_flow import fast, planned, talked  # noqa: F401
from .test_song import do, session  # noqa: F401


def test_keep_and_open_at_any_step(session):  # noqa: F811
    s = session
    do(s, "song start 下雨天的便利商店")
    log = list(s.flow.talk.log)
    do(s, "song keep 雨夜")  # 才聊一句也能存
    do(s, "song start 森林裡的火車")
    do(s, "song tunes")
    do(s, "song keep")
    named = s.flow.name
    do(s, "song keep 火車二")
    assert set(s.kept_ideas()) == {"雨夜", named, "火車二"}
    r = do(s, "song open 雨夜")
    assert s.flow.talk.log[: len(log)] == log and not s.flow.tunes and r.data["flow"] in ("ask", "page")
    do(s, "song open 火車二")
    assert s.flow.step == "tunes" and len(s.flow.tunes) == 3
    text = (s.projects_dir / "想法" / "火車二.txt").read_text(encoding="utf-8")
    assert "森林裡的火車" in text and "旋律 3" in text and "音名" in text
    with pytest.raises(ConsoleExecutionError, match="沒有存過"):
        do(s, "song open 沒這個")


def test_a_kept_idea_follows_every_step(session):  # noqa: F811
    s = session
    talked(s)
    do(s, "song keep 店")
    do(s, 'song page 氣氛 "冷"')
    do(s, "song start 別的")
    do(s, "song open 店")
    assert s.flow.talk.page["氣氛"] == ["冷"]


def test_starting_over_never_loses_the_old_talk(session):  # noqa: F811
    s = session
    do(s, "song start 下雨天的便利商店")
    do(s, "song start 下雨天的便利商店")
    do(s, "song start 森林")
    assert len(s.kept_ideas()) == 2  # 名字一樣也不互相蓋掉


def test_saved_song_has_readable_notes_and_the_idea_can_make_another(session):  # noqa: F811
    s = session
    planned(s)
    do(s, "song keep 店")
    do(s, "save")
    first = s.recipe_path.parent
    text = (first / "這首歌的筆記.txt").read_text(encoding="utf-8")
    assert "下雨天的便利商店" in text and "段落安排" in text and s.song.sections[0].name in text
    do(s, "song open 店")
    assert s.flow.step == "tunes" and len(s.flow.tunes) == 3
    do(s, "song tune 1")
    assert s.recipe_path.parent != first
