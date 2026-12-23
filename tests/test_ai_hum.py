"""哼歌輸入：用合成的人聲（滑音、抖音、整體偏音、拍子飄）檢查能不能還原旋律。"""

import numpy as np
import pytest

from eunomos.ai import hum

SR = 48000


def sing(notes, bpm, detune=0.0, wobble=0.0, seed=1):
    """notes：[(拍, 長度拍, 音高)]。每個音獨立起音，帶抖音與諧波。"""
    r = np.random.default_rng(seed)
    beat = 60.0 / bpm
    x = np.zeros(int((max(s + d for s, d, _ in notes) * beat + 1.0) * SR), dtype=np.float32)
    for s, d, p in notes:
        n = int(d * beat * 0.92 * SR)
        a = int((s * beat + 0.3 + r.normal(0, wobble)) * SR)
        t = np.arange(n) / SR
        m = p + detune + 0.15 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.3, 0, 1) - 0.8 * np.exp(-t / 0.025)
        ph = 2 * np.pi * np.cumsum(440 * 2 ** ((m - 69) / 12)) / SR
        env = np.minimum(1, np.minimum(t / 0.03, (t[-1] - t) / 0.05))
        x[a:a + n] += (0.3 * env * sum(np.sin(k * ph) / k**1.5 for k in range(1, 6))).astype(np.float32)
    return x[None]


TUNE = [(0, 1, 57), (1, 0.5, 60), (1.5, 0.5, 62), (2, 1.5, 64), (3.5, 0.5, 62), (4, 1, 60), (5, 1, 59), (6, 2, 57)]


@pytest.mark.parametrize("detune,wobble", [(0.0, 0.0), (0.35, 0.015), (-0.3, 0.02)])
def test_hum_becomes_the_tune(detune, wobble):
    m = hum.tidy(hum.listen(sing(TUNE, 92, detune, wobble), SR), bpm=92)
    assert [n.pitch for n in m.notes] == [p for *_, p in TUNE]
    assert [n.start for n in m.notes] == [s for s, *_ in TUNE]
    assert (m.root, m.mode) == ("A", "minor")
    assert m.detune == pytest.approx(detune, abs=0.12)


def test_tempo_is_guessed():
    m = hum.tidy(hum.listen(sing(TUNE, 92, 0.2, 0.01), SR))
    assert m.bpm == pytest.approx(92, abs=4)


def test_repeated_pitch_is_two_notes():
    m = hum.tidy(hum.listen(sing([(0, 1, 60), (1, 1, 60), (2, 1, 64), (3, 1, 67)], 90), SR), bpm=90)
    assert [n.pitch for n in m.notes] == [60, 60, 64, 67]


def test_transpose_moves_key_too():
    m = hum.tidy(hum.listen(sing(TUNE, 92), SR), bpm=92).transpose(3)
    assert m.notes[0].pitch == 60 and m.root == "C"
    assert all(60 <= n.pitch <= 93 for n in m.into_range(60, 93).notes)


def test_silence_is_refused():
    with pytest.raises(hum.HumError):
        hum.listen(np.zeros((1, SR)), SR)


LONG = [[0, 2, 4, 5, 4, 2, 0], [4, 5, 7, 9, 7, 5, 4], [7, 5, 4, 2, 4, 2, 0], [0, 4, 7, 9, 7, 4, 0]]


def test_drifting_pitch_and_uneven_phrases():
    """音高慢慢往下飄將近一個半音，每一句快慢不同：音、分句和拍子都要對。"""
    raw, t = [], 0.3
    for k, (steps, bpm) in enumerate(zip(LONG, (96, 108, 90, 116))):
        for i, s in enumerate(steps):
            size = 60 / bpm * (0.5 if i < 6 else 2)
            raw.append(hum.RawNote(t, t + size * 0.92, 57 + s + 0.3 - 0.8 * len(raw) / 27))
            t += size
        t += 0.7
    m = hum.tidy(raw)
    assert (m.root, m.mode) == ("A", "major")
    assert [n.pitch for n in m.notes] == [57 + s for p in LONG for s in p]
    assert [len(p) for p in m.phrases] == [7] * 4 and m.uneven
    for p in m.phrases:  # 每一句都從小節開頭起，前六個音各半拍
        a = p[0].start
        assert a % m.beats == 0 and [n.start - a for n in p] == [0, .5, 1, 1.5, 2, 2.5, 3]


def test_steady_singing_keeps_its_own_rests():
    m = hum.tidy(hum.listen(sing([*TUNE, *((s + 10, d, p) for s, d, p in TUNE)], 92), SR), bpm=92)
    assert not m.uneven and [n.start for n in m.notes[8:]] == [s + 10 for s, *_ in TUNE]
    assert [len(p) for p in m.phrases] == [8, 8]


def test_scoop_is_not_a_note():
    raw = [hum.RawNote(0, .4, 60), hum.RawNote(.5, .6, 62.1), hum.RawNote(.61, 1, 64), hum.RawNote(1.1, 1.5, 62)]
    assert [round(n.pitch) for n in hum._no_scoops(raw)] == [60, 64, 62]
