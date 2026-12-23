"""鋼琴獨奏：安排、兩隻手一拍一拍寫、不合格的兩小節重寫，還有重寫一段、換版本、使用者的旋律。"""

import re

import pytest

from eunomos.ai import recital, solo
from eunomos.ai.hands import HANDS, JOBS, SPOTS
from eunomos.ai.hum import placed
from eunomos.ai.plan import PlanError, Section, Song
from eunomos.ai.score import Note
from eunomos.ai.wish import Wish

from .test_song import Fake, do, session, snap  # noqa: F401


@pytest.fixture
def quick(session, monkeypatch):  # noqa: F811
    monkeypatch.setattr(solo, "PICKS", 2)
    monkeypatch.setattr(solo, "TRIES", 2)
    real = solo.Soloist._phrases
    monkeypatch.setattr(solo.Soloist, "_phrases", lambda self, t0, past, count, seed, busy: real(self, t0, past, 4, seed, busy))
    return session


def test_every_job_has_hands_for_both_sides():
    for job in JOBS:
        if job == "收尾":
            continue
        for right, sings in ((True, job in ("主題", "慢下來唱", "高潮")), (False, job == "換個唱法")):
            assert [h for h in HANDS.values() if h.right == right and job in h.jobs and bool(h.sings) == sings], job
    assert all(x in SPOTS for h in HANDS.values() for x in h.rhythm)


def test_asking_for_a_piano_solo():
    assert Wish.heard("寫一首炫技的鋼琴獨奏").solo and Wish.heard("a Piano Solo, please").solo
    assert not Wish.heard("鋼琴和大提琴，安靜一點").solo
    w = Wish()
    w.set("solo", "piano")
    assert w.words() == ["鋼琴獨奏"] and bool(w)
    w.set("with", "cello")
    assert not w.solo and not w.over(Wish.heard("鋼琴獨奏")).solo
    with pytest.raises(PlanError):
        w.set("solo", "tuba")


def test_hands_are_split_again():
    g = solo.split_hands([Note(0, 1, 40, 0), Note(0, 1, 52, 0), Note(0, 1, 76, 0), Note(1, 1, 80, 0), Note(2, 1, 35, 0)])
    assert [n.pitch for n in g[solo.L]] == [40, 52, 35] and [n.pitch for n in g[solo.R]] == [76, 80]


def test_faults_are_found():
    s = solo.Soloist.__new__(solo.Soloist)
    s.song = Song("x", "x", 120, 4, "C", "major", ["piano"], [], [Section("a", 2, 5, ["piano"], "piano", "develop", job="推進")])
    s.home, s.steps = recital.degrees(s.song)
    s.right, s.left, s.now = HANDS["往上衝"], HANDS["左手往上接"], [0, 0, 0, 0]
    s.out = {solo.R: [Note(k / 4, .25, 72 + (k % 2), solo.R) for k in range(32)], solo.L: [Note(k, .25, 71 if k % 2 else 73, solo.L) for k in range(8)]}
    words = " ".join(m for _, m in s._faults(s.song.sections[0], [], 0.0, 0, False))
    assert "右手兩小節一樣" in words and "右手一直轉彎" in words and "兩手" in words and "重拍合不上和聲" in words
    s.out = {solo.R: [], solo.L: [Note(0, 1, 36, solo.L)]}
    assert "空了" in " ".join(m for _, m in s._faults(s.song.sections[0], [], 0.0, 9, False))


class Same:
    """每次都給一樣答案的語言模型：選項挑第一個，名字都叫一樣。"""

    def ask(self, _prompt, schema, _seed=0, *_a, **_k):
        return {k: v["enum"][0] if "enum" in v else "塔頂\n\n塔頂的燈" for k, v in schema["properties"].items()}


def test_plans_differ_even_when_the_model_repeats_itself():
    songs = [recital.arrange(Same(), {"title": "x", "image": "y"}, recital.sound(Same(), "炫技", "y", seed), seed)[0] for seed in range(24)]
    assert len({(s.root, s.bpm) for s in songs}) > 12
    assert len({tuple(x.job for x in s.sections) for s in songs}) > 1
    for s in songs:
        jobs = [x.job for x in s.sections]
        assert 34 <= s.bars <= 40 and jobs[0] == "開場" and jobs[-1] == "收尾" and "慢下來唱" in jobs
        assert all(b in JOBS[a].then for a, b in zip(jobs, jobs[1:])) and all(jobs.count(j) <= JOBS[j].most for j in jobs)
        assert not any(c.isspace() for x in s.sections for c in x.name)


def test_whole_solo_then_one_section(quick):
    do(quick, 'song new "寫一首炫技的鋼琴獨奏"')
    do(quick, "song pick 1")
    song = quick.song
    assert song.palette == ["piano"] and [s.job for s in song.sections][:2] == ["開場", "主題"] and song.sections[-1].job == "收尾"
    assert 34 <= song.bars <= 40 and "慢下來唱" in [s.job for s in song.sections]
    do(quick, "song write all")
    full, tempo = snap(quick)["Piano"], quick.edit_model.tempo_events()
    assert len(full) > song.bars * 6 and max(n[3] for n in full) - min(n[3] for n in full) > 20
    slow = next(i for i, s in enumerate(song.sections) if s.job == "慢下來唱")
    a = song.start_bar(slow) * 4 * 480
    assert min(b for t, b in tempo if a <= t < a + 1920 * 6) < 0.8 * song.bpm
    b = a + song.sections[slow].bars * 1920
    do(quick, f"song write {slow + 1}")
    again = snap(quick)["Piano"]
    assert again != full and [n for n in again if not a <= n[0] < b] == [n for n in full if not a <= n[0] < b]
    assert len(quick.versions(slow + 1)) == 2
    do(quick, f"song take {slow + 1} 2")
    assert snap(quick)["Piano"] == full
    with pytest.raises(Exception, match="鋼琴獨奏"):
        do(quick, "song set complexity 9")
    do(quick, "song add cello 2")
    do(quick, "song write 2 cello")
    assert snap(quick)["Cello"] and snap(quick)["Piano"] == full


def test_long_solo_and_other_beats(quick):
    for line in ("solo piano", "length 2:00", "bpm 120"):
        do(quick, f"song want {line}")
    do(quick, 'song mine "火車穿過平原"')
    s = quick.song
    assert s.bpm == 120 and 95 <= sum(x.bars * 4 * 60 / 120 / x.speed for x in s.sections) <= 135
    do(quick, "song want beats 3")
    assert "只會四拍子" in do(quick, 'song mine "火車穿過平原"').message
    assert quick.song.palette == ["piano"] and not any(x.solo for x in quick.song.sections)


@pytest.mark.parametrize("count", [1, 5, 12, 30])
def test_hummed_tune_is_the_solo(quick, count):
    items = " ".join(" ".join(f"{p + k % 5}:0.5" for p in (57, 60, 62, 64, 62, 60, 59)) + " 57:2.5 -:2" for k in range(count))
    do(quick, f"hum notes {items}")
    do(quick, "hum bpm 120")
    do(quick, "hum key A minor")
    want = [n.pitch % 12 for n in quick.hummed.notes]
    do(quick, 'hum song "鋼琴獨奏"')
    do(quick, "song pick 1")
    st = quick.recipe["ui"]["song"]
    rows = st["hum"] + [r for i in sorted(st.get("lines") or {}, key=int) for r in st["lines"][i]]
    assert [r[2] % 12 for r in rows] == want
    k = next(i for i, s in enumerate(quick.song.sections) if s.job == "主題")
    do(quick, f"song write {k + 1}")
    at = quick.song.start_bar(k) * 4
    here = [(n.start / 480 - at, n.pitch % 12) for n in quick.notes("Piano")]
    assert all(any(abs(r[0] - t) < .13 and r[2] % 12 == p for t, p in here) for r in st["hum"])


def test_long_hum_grows_the_plan():
    song = Song("x", "x", 120, 4, "A", "minor", ["piano"], [], [
        Section(j, JOBS[j].bars[0], 4, ["piano"], "piano", JOBS[j].relation, job=j) for j in ("開場", "主題", "慢下來唱", "推進", "衝到頂", "高潮", "灑下來", "收尾")])
    m = placed([(57 + k % 7, 1.0) for k in range(4 * 70)], 120, 4, ("A", "minor"))
    head, lines = recital.share(song, m)
    song.check()
    assert len(head) + sum(map(len, lines.values())) == len(m.notes)
    assert all(max(n.end for n in x) <= song.sections[i].bars * 4 for i, x in lines.items())
