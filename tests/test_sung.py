"""使用者的旋律怎麼用在整首歌：短的當動機發展，長的每一句都用上。"""

import pytest

from eunomos.ai.hum import placed
from eunomos.ai.plan import Section, Song
from eunomos.ai.sung import share, spans, statements

from .test_song import do, session  # noqa: F401

UPS = [57, 60, 62, 64, 62, 60, 59]


def _song(*relations):
    secs = [Section(f"第{i}段", 6, 3 if r != "fragment" else 2, ["piano", "cello"], "piano", r, move=2) for i, r in enumerate(relations)]
    return Song("x", "x", 100, 4, "A", "minor", ["piano", "cello"], [], secs)


def _long(count):
    items = []
    for k in range(count):
        items += [(p + k % 3, .5) for p in UPS] + [(57, 2.5), (None, 2)]
    return placed(items, 100, 4, ("A", "minor"))


@pytest.mark.parametrize("count,relations", [
    (3, ("fragment", "theme", "develop", "return")), (8, ("theme", "develop", "contrast", "return")), (4, ("theme",)), (30, ("theme", "develop")),
    (8, ("theme", "return")),
])
def test_every_phrase_is_used_once_and_in_order(count, relations):
    m, song = _long(count), _song(*relations)
    assert len(m.phrases) == count
    head, lines = share(song, m)
    song.check()
    got = [n.pitch for n in head] + [n.pitch for i in sorted(lines) for n in lines[i]]
    assert got == [n.pitch for n in m.notes]
    for i, line in lines.items():
        s = song.sections[i]
        assert s.move == 0 and s.relation != "return" and max(n.end for n in line) <= s.bars * 4
    if relations[-1] == "return" and len(relations) > 2:
        assert song.sections[-1].relation == "return" and len(song.sections) - 1 not in lines


def test_short_tune_is_a_motive_everywhere():
    song = _song("theme", "develop", "fragment", "contrast", "return")
    m = placed([(p, .5) for p in UPS], 100, 4, ("A", "minor"))
    head, lines = share(song, m)
    assert head == m.notes and not lines
    for s in song.sections[1:]:
        s.bars = 12
        got = statements(head, song, s, 0)
        assert all(n.pitch % 12 in song.scale(s) for n in got) and all(n.end <= s.bars * 4 for n in got)
        blocks = spans(got)
        assert [a // 16 for a, _ in blocks if a % 16 < 1] == ([0] if s.relation == "contrast" else [0, 1, 2])  # 每四小節回來一次
    dev = statements(head, song, song.sections[1], 0)
    assert len({tuple(n.pitch for n in dev if 16 * k <= n.start < 16 * k + 16) for k in range(3)}) == 3  # 每次樣子不同


def test_short_hum_keeps_coming_back(session):  # noqa: F811
    do(session, "hum notes " + " ".join(f"{p}:0.5" for p in UPS))
    do(session, "hum song 走路回家")
    do(session, "song pick 1")
    do(session, "song write all")
    song = session.song
    for i, s in enumerate(song.sections):
        if s.relation == "contrast":
            continue
        a = song.start_bar(i) * song.beats
        starts = [n.start / 480 - a for t in session.recipe["tracks"] for n in session.notes(t["id"])]
        assert any(-0.1 < x < 0.1 for x in starts)


def test_long_hum_is_sung_through_the_song(session):  # noqa: F811
    words = " ".join(" ".join(f"{p + k}:0.5" for p in UPS) + " 57:2.5 -:2" for k in range(5))
    do(session, f"hum notes {words}")
    do(session, "hum bpm 100")
    assert "分成 5 句" in do(session, "hum key A minor").message
    want = [n.pitch for n in session.hummed.notes]
    do(session, "hum song 走路回家")
    do(session, "song pick 1")
    do(session, "song write all")
    song, state = session.song, session.recipe["ui"]["song"]
    k = next(i for i, x in enumerate(song.sections) if x.relation == "theme")
    parts = [(k, state["hum"])] + [(int(i) - 1, x) for i, x in state["lines"].items()]
    assert [r[2] for _, x in parts for r in x] == want
    for i, rows in parts:  # 寫好的歌裡，那一段的主角真的唱了這幾句
        at = song.start_bar(i) * song.beats
        here = [(n.start / 480 - at, n.pitch % 12) for t in session.recipe["tracks"] for n in session.notes(t["id"])]
        lost = [r for r in rows if not any(abs(r[0] - t) < 0.12 and r[2] % 12 == p for t, p in here)]  # 演奏時會有一點點前後
        assert not lost, (i, song.sections[i], lost)


def test_long_silence_after_the_users_phrase_is_a_fault():
    from eunomos.ai.compose import _give_way, _silence
    from eunomos.ai.score import Note

    line = [Note(0, 1, 60, 0), Note(1, 1, 62, 0), Note(12, 1, 64, 0)]
    assert _silence(line, 16) == 10 and _silence(line, 8) == 0
    kept = _give_way([Note(2, 4, 65, 0), Note(5, 1, 67, 0), Note(5, 1, 40, 42)], [Note(4, 2, 60, 0)])
    assert kept == [Note(2, 2, 65, 0), Note(5, 1, 40, 42)]  # 長音收短、同時起的拿掉，別的樂器不動
