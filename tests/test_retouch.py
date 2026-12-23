"""微調：只重寫幾小節或幾個音、換版本、用說的改，以及手動改過的音會留著。"""

from __future__ import annotations

import pytest

from eunomos.console.parser import parse_command_line

from .test_song import Fake, do, session, snap  # noqa: F401


@pytest.fixture
def written(session):  # noqa: F811
    do(session, 'song new "下雨天的便利商店"')
    do(session, "song pick 2")
    do(session, "song write")
    return session


def tonal(s):
    return next(t["id"] for t in s.recipe["tracks"] if t.get("sound") != "drums" and s.notes(t["id"]))


def places(s, t):
    return [(n.start, n.pitch, n.dur, n.vel) for n in s.notes(t)]


def bad(s, line):
    with pytest.raises(Exception) as e:
        s.execute_command(parse_command_line(line))
    return str(e.value)


def test_redo_changes_only_those_bars(written):
    s, t = written, tonal(written)
    bar, before = s.song.beats * 480, snap(s)
    r = do(s, f"song redo {t} 3-4")
    after = snap(s)
    for k in before:
        keep = [n for n in before[k] if k != t or not 2 * bar <= n[0] < 4 * bar]
        assert [n for n in after[k] if k != t or not 2 * bar <= n[0] < 4 * bar] == keep
    new = [n for n in after[t] if 2 * bar <= n[0] < 4 * bar]
    assert new and new != [n for n in before[t] if 2 * bar <= n[0] < 4 * bar]
    assert all(n[0] + n[2] <= 4 * bar + 40 for n in new)
    assert r.data["redo"]["chosen"] == 1
    do(s, "undo")
    assert snap(s) == before


def test_swap_goes_round_and_comes_back(written):
    s, t = written, tonal(written)
    n = do(s, f"song redo {t} 2-3").data["redo"]["versions"]
    assert s.redo_versions == (1, n) and n > 1
    first = snap(s)
    seen = [first]
    for _ in range(n - 1):
        do(s, "song swap")
        assert snap(s) not in seen
        seen.append(snap(s))
    do(s, "song swap 1")
    assert snap(s) == first


def test_redo_named_notes_keeps_the_rest(written):
    s, t = written, tonal(written)
    ids = [n.id for n in s.notes(t)][4:8]
    others = [p for n, p in zip(s.notes(t), places(s, t)) if n.id not in ids]
    do(s, f"song redo {t} ids {','.join(map(str, ids))}")
    assert set(others) <= set(places(s, t))
    assert not {n.id for n in s.notes(t)} & set(ids)


def test_redo_everyone(written):
    s = written
    do(s, "song redo all 2-3")
    assert s.recipe["ui"]["redo"]["tracks"] and any(snap(s).values())


def test_hand_edits_survive_a_rewrite(written):
    s, t = written, tonal(written)
    bar = s.song.beats
    do(s, f"note add {t} 2.1 C5 1 111")
    do(s, f"note add {t} 2.2 E5 1 112")
    mine = [p for p in places(s, t) if p[3] in (111, 112)]
    r = do(s, "song write 1")
    assert "你自己改過的 2 個音都留著" in r.message
    assert [p for p in places(s, t) if p[3] in (111, 112)] == mine
    here = [n for n in s.notes(t) if n.start == bar * 480 and n.pitch == 72]
    assert len(here) == 1 and here[0].own  # 沒有被再疊一次
    if len(s.versions(1)) > 1:
        do(s, "song take 1")
        assert [p for p in places(s, t) if p[3] in (111, 112)] == mine
    do(s, f"song redo {t} 1-3")
    assert set(mine) <= set(places(s, t))


def sure(s, t) -> None:
    """假模型寫的歌每次不同，先放幾個一定在的音。"""
    for at in ("3.1", "3.2", "4.1", "4.2"):
        do(s, f"note add {t} {at} C5 0.5 80")
    do(s, f"note unlock {t} all")


def test_own_notes_are_saved_and_can_be_let_go(written):
    s, t = written, tonal(written)
    nid = do(s, f"note add {t} 2.1 C5 1 111").data["ids"][0]
    do(s, "save")
    do(s, f'load "{s.recipe_path.parent}"')
    assert [n.vel for n in s.notes(t) if n.own] == [111]
    nid = next(n.id for n in s.notes(t) if n.own)
    do(s, f"note unlock {t} ids {nid}")
    assert not any(n.own for n in s.notes(t))
    do(s, f"note lock {t} range 1.1-3.1")
    assert sum(n.own for n in s.notes(t)) == len([n for n in s.notes(t) if n.start < 2 * s.song.beats * 480])
    before = places(s, t)
    do(s, "undo")
    assert places(s, t) == before and not any(n.own for n in s.notes(t))


def test_whole_track_tools_do_not_lock(written):
    s, t = written, tonal(written)
    do(s, f"note accent {t} all 2")
    assert not any(n.own for n in s.notes(t))
    ids = [n.id for n in s.notes(t)][:3]
    do(s, f"note push {t} ids {','.join(map(str, ids))} -9")
    assert sum(n.own for n in s.notes(t)) == 3


@pytest.mark.parametrize("said,answer,check", [
    ("輕一點", {"do": "softer", "amount": 2}, lambda a, b: all(y[3] <= x[3] for x, y in zip(a, b)) and a != b),
    ("高八度", {"do": "climb", "amount": 0}, lambda a, b: [y[1] - x[1] for x, y in zip(a, b)] == [12] * len(a)),
    ("這幾個音刪掉", {"do": "rewrite", "amount": 0}, lambda a, b: not b),
    ("漸強", {"do": "louder", "amount": 0}, lambda a, b: b[-1][3] >= b[0][3] * 1.5
     and [y[3] for y in b] == sorted(y[3] for y in b) and b[0][3] < sum(x[3] for x in a) / len(a) < b[-1][3]),  # 從原本的力度算起
])
def test_ask_does_what_was_said_only_there(written, said, answer, check):
    s, t = written, tonal(written)
    sure(s, t)
    bar = s.song.beats * 480
    where = lambda: [n for n in places(s, t) if 2 * bar <= n[0] < 4 * bar]  # noqa: E731
    out = lambda: [n for n in places(s, t) if not 2 * bar <= n[0] < 4 * bar]  # noqa: E731
    here, rest = where(), out()
    Fake.answers = [{"actions": [answer], "say": ""}]
    do(s, f'song ask {t} 3-4 "{said}"')
    assert check(here, where()) and out() == rest
    assert not any(n.own for n in s.notes(t))  # AI 改的不算親手改的


def test_ask_can_rewrite_and_then_shape(written):
    s, t = written, tonal(written)
    sure(s, t)
    Fake.answers = [{"actions": [{"do": "busier", "amount": 0}, {"do": "legato", "amount": 0}], "say": ""}]
    r = do(s, f'song ask {t} 3-4 "熱鬧一點，連起來"')
    assert r.data["steps"][0] == f"song redo {t} 3-4 busier" and len(r.data["steps"]) == 2 and r.data["redo"]


def test_question_changes_nothing(written):
    s, t = written, tonal(written)
    before = snap(s)
    Fake.answers = [{"actions": [{"do": "talk", "amount": 0}], "say": "這裡是主題的結尾。"}]
    r = do(s, f'song ask {t} 3-4 "這裡是什麼"')
    assert r.data["say"] == "這裡是主題的結尾。" and snap(s) == before


def test_works_on_a_project_nobody_planned(session):  # noqa: F811
    s = session
    do(s, "new mine")
    do(s, "track add Lead sound flute")
    do(s, "track add Low sound cello")
    for b in range(1, 7):
        for k, (p, q) in enumerate((("C5", "C3"), ("E5", "G3"), ("G5", "E3"), ("A5", "C3")), 1):
            do(s, f"note add Lead {b}.{k} {p} 1")
            do(s, f"note add Low {b}.{k} {q} 1")
    for t in ("Lead", "Low"):
        do(s, f"note unlock {t} all")
    low = places(s, "Low")
    do(s, "song redo Lead 3-4")
    assert places(s, "Low") == low and [n for n in places(s, "Lead") if 3840 <= n[0] < 7680]
    assert "一次最多" in bad(s, "song redo Lead 1-40")
    assert "song" not in s.recipe["ui"]


def test_what_cannot_be_done_says_so(written):
    s, t = written, tonal(written)
    assert "還沒有請 AI 改過" in bad(s, "song swap")
    assert "song redo" in bad(s, f"song redo {t} 2-3 louder")
