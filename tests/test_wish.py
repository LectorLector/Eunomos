"""使用者自己填的欄位，以及打字、彈奏的旋律。"""

from __future__ import annotations

import pytest

from eunomos.ai.plan import PlanError
from eunomos.ai.wish import Wish

from .test_song import Fake, do, session, snap  # noqa: F401


def test_fields_accept_choices_and_typed_values():
    w = Wish()
    assert not w
    for name, text in (("bpm", "92 拍"), ("beats", "3/4"), ("key", "db 多利安"), ("style", "爵士"), ("length", "2:30"),
                       ("with", "鋼琴、cello"), ("curve", "1:2,3,5:4"), ("turn", "2")):
        w.set(name, text)
    assert (w.bpm, w.beats, w.root, w.mode, w.seconds, w.players) == (92, 3, "C#", "dorian", 150, ["piano", "cello"])
    assert w.curve == [(1, 2.0), (3, 1.0), (5, 4.0)] and w.turn == 2
    w.set("bpm", "輕快")
    assert w.bpm is None and w.pace == "moving"
    w.set("length", "2 分鐘半")
    assert w.seconds == 150
    for name in ("bpm", "beats", "key", "style", "length", "with", "curve", "turn"):
        w.set(name, "auto")
    assert not w


@pytest.mark.parametrize("name,text", [("bpm", "很快"), ("bpm", "900"), ("key", "H"), ("with", "電鋸"), ("only", "鼓組"), ("length", "很久"), ("sky", "1")])
def test_nonsense_is_refused_with_a_reason(name, text):
    with pytest.raises(PlanError):
        Wish().set(name, text)


def test_a_sentence_gives_its_numbers():
    w = Wish.heard("90 拍的 D 小調華爾滋，3/4，大概 2 分鐘半")
    assert (w.bpm, w.root, w.mode, w.beats, w.seconds) == (90, "D", "minor", 3, 150)
    assert not Wish.heard("雨停之後的舊港口，1990 年的夏天，A 級的晚上")


def test_filled_fields_win_over_the_model(session):  # noqa: F811
    for line in ("bpm 77", "beats 5", "key E 利底安", "style 爵士", "only piano,cello", "length 1:00", "bold 9"):
        do(session, f"song want {line}")
    do(session, "song new 清晨的市場，120 拍")
    assert "爵士" in Fake.asked[-1] and "77" in Fake.asked[-1]
    do(session, "song pick 1")
    s = session.song
    assert (s.bpm, s.beats, s.root, s.mode, s.palette, s.adventurous) == (77, 5, "E", "lydian", ["piano", "cello"], 0.9)
    assert 45 <= s.bars * 5 * 60 / 77 <= 90  # 主題至少六小節，會比指定的長一點
    do(session, "song want clear")
    assert not session.wish


def test_own_picture_and_drawn_curve(session):  # noqa: F811
    do(session, "hum notes A3:1 C4:0.5 E4:0.5 -:1 D4:1")
    assert [(n.start, n.dur, n.pitch) for n in session.hummed.notes] == [(0, 1, 57), (1, .5, 60), (1.5, .5, 64), (3, 1, 62)]
    do(session, "hum bpm 80")
    do(session, "hum key A dorian")
    assert [n.pitch for n in session.hummed.notes] == [57, 60, 64, 62] and session.hummed.mode == "dorian"
    for line in ("curve 1:1,3:2,5:2,2:1", "turn 3", "lead clarinet", "length 90"):
        do(session, f"song want {line}")
    do(session, 'hum mine "外婆家的後門，風把門簾吹起來"')
    s = session.song
    assert s.image == "外婆家的後門，風把門簾吹起來" and (s.bpm, s.root, s.mode) == (80, "A", "dorian")
    assert [x.energy for x in s.sections] == [1, 3, 5, 2] and s.sections[2].relation == "contrast" and s.sections[2].move
    theme = next(x for x in s.sections if x.relation == "theme")
    assert theme.lead == "clarinet"
    k = s.sections.index(theme)
    do(session, f"song write {k + 1}")
    at = s.start_bar(k) * s.beats * 480
    sung = [n.pitch for n in session.notes("Clarinet") if n.start >= at][:4]
    assert [p - sung[0] for p in sung] == [0, 3, 7, 5]


def test_played_notes_are_tidied(session):  # noqa: F811
    do(session, "song want bpm 60")
    do(session, "song want beats 4")
    do(session, "song want key C major")
    do(session, "hum played C4@0-0.46 E4@0.54-0.97 G4@1.02-1.9")
    assert [(n.start, n.dur, n.pitch) for n in session.hummed.notes] == [(0, .5, 60), (.5, .5, 64), (1, 1, 67)]
