"""「帶我做」：使用者的動作怎麼變成音符與計畫。"""

from __future__ import annotations

import random

import pytest

from eunomos.ai import guide
from eunomos.ai.plan import ROOTS, SCALES
from eunomos.ai.score import Note

SEED = [Note(0, 1, 62, 0), Note(1, 0.5, 65, 0), Note(1.5, 0.5, 64, 0), Note(2, 1, 69, 0)]


def test_tapping_gives_the_pulse():
    assert guide.tempo([0, 0.7]) is None
    assert guide.tempo([0, 0.75, 1.5, 2.25, 4.5, 5.25]) == 80  # 漏了兩下也不影響
    assert 44 <= guide.tempo([i * 0.2 for i in range(9)]) <= 176


@pytest.mark.parametrize("mode", list(SCALES))
def test_everything_stays_in_the_chosen_key(mode):
    inside = {(ROOTS.index("D") + i) % 12 for i in SCALES[mode]}
    assert {p % 12 for p in guide.ladder("D", mode)} <= inside
    seed = [Note(i, 1, p, 0) for i, p in enumerate(guide.ladder("D", mode)[:4])]
    for how, _ in guide.GROWTHS:
        for k in range(6):
            out = guide.grow(seed, how, "D", mode, 4, random.Random(k))
            assert out and {n.pitch % 12 for n in out} <= inside
    assert {n.pitch % 12 for n in guide.taste_of("D", mode, random.Random(3))} <= inside


def test_growths_keep_the_seed_recognisable():
    rng = random.Random(1)
    up = guide.grow(SEED, "higher", "D", "dorian", 4, rng)
    assert [n.start for n in up] == [n.start for n in SEED] and all(a.pitch > b.pitch for a, b in zip(up, SEED))
    assert [n.pitch for n in guide.grow(SEED, "back", "D", "dorian", 4, rng)] == [69, 64, 65, 62]
    assert guide.span(guide.grow(SEED, "slow", "D", "dorian", 4, rng), 4) == 2
    home = guide.grow(SEED, "home", "D", "dorian", 4, rng)
    assert home[-1].pitch % 12 == 2 and home[-1].end == 4
    whole = guide.join([SEED, guide.grow(SEED, "slow", "D", "dorian", 4, rng), home], 4)
    assert [n.start for n in whole if n.start in (0, 4, 12)] == [0, 4, 12]


def test_a_drawn_line_becomes_a_tune():
    m = guide.from_line([(i / 40, i / 40) for i in range(20)] + [(i / 40, 1 - i / 40) for i in range(30, 40)], 90, 4, ("C", "major"))
    p = [n.pitch for n in m.notes]
    assert p[0] == min(p) and max(p) > p[0] and m.bars == 1
    assert any(b.start > a.end for a, b in zip(m.notes, m.notes[1:]))  # 筆離開紙的地方是休息
    assert guide.from_line([], 90, 4, ("C", "major")) is None


def test_the_drawn_curve_becomes_scenes():
    line = [0.1] * 20 + [0.5] * 20 + [0.95] * 15 + [0.2] * 25
    parts = guide.scenes(line)
    assert [e for e, _ in parts] == [1, 3, 5, 2] and [n for _, n in parts] == [20, 20, 15, 25]
    assert guide.scene_at(parts, 0.6) == 3
    assert 4 <= len(guide.scenes([0.5] * 80)) <= 7
    assert 4 <= len(guide.scenes([random.Random(5).random() for _ in range(80)])) <= 7
