"""AI 作曲的完整流程，用假模型：語言模型照 schema 隨機填，音樂模型從可選項目裡隨機挑。"""

from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import soundfile as sf

from eunomos.ai.amt import DUR0, MusicModel
from eunomos.ai.idea import LanguageModel
from eunomos.console import ConsoleSession, song_commands
from eunomos.console.parser import parse_command_line

from .test_ai_hum import SR, TUNE, sing


def _fill(schema, rng, name=""):
    if "enum" in schema:
        return rng.choice(schema["enum"])
    kind = schema["type"]
    if kind == "object":
        return {k: _fill(v, rng, k) for k, v in schema["properties"].items()}
    if kind == "array":
        n = rng.randint(schema["minItems"], schema["maxItems"])
        items = [_fill(schema["items"], rng) for _ in range(n)]
        return list(dict.fromkeys(items)) if isinstance(items[0], str) else items
    if kind == "integer":
        return rng.randint(schema["minimum"], schema["maximum"])
    return f"{name}{rng.randint(1, 999)}"


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # 同一條連線一直用，不然 Windows 的連接埠會用光
    disable_nagle_algorithm = True
    wbufsize = -1
    answers: list = []
    asked: list = []

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/completion":
            rng = random.Random(d["seed"] * 31 + len(d["prompt"]))
            bias = {t: b for t, b in d["logit_bias"]}
            times = sorted(t for t in bias if t < DUR0)
            lens = [t for t in bias if DUR0 <= t < DUR0 + 1000]
            notes = [t for t in bias if t >= DUR0 + 1000]
            picks = [p for p in ([rng.choice(times[:4])] if times else [], [rng.choice(lens)] if lens else [],
                                 [rng.choice(notes)] if notes else []) if p]
            out = {"completion_probabilities": [
                {"id": p[0], "prob": 0.5, "top_probs": [{"id": t, "prob": 0.4} for t in notes]} for p in picks[: d["n_predict"]]]}
        else:
            Fake.asked.append(d["messages"][-1]["content"])
            answer = Fake.answers.pop(0) if Fake.answers else _fill(
                d["response_format"]["json_schema"]["schema"], random.Random(d["seed"]))
            out = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        body = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def session(tmp_path: Path, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    Fake.answers, Fake.asked = [], []
    s = ConsoleSession(workspace_dir=tmp_path / "ws", projects_dir=tmp_path / "projects", host_kind="fake")
    monkeypatch.setattr(song_commands, "MUSIC_SLOTS", 2)
    monkeypatch.setattr(song_commands, "TRIES", 1)
    monkeypatch.setattr(s.runtime, "music", lambda: MusicModel(url))
    monkeypatch.setattr(s.runtime, "language", lambda: LanguageModel(url))
    yield s
    srv.shutdown()


def do(s, line):
    r = s.execute_command(parse_command_line(line))
    assert r.ok, r.message
    return r


def snap(s):
    return {t["id"]: [(n.start, n.pitch, n.dur, n.vel) for n in s.notes(t["id"])] for t in s.recipe["tracks"]}


def test_whole_song_then_change_one_section(session):
    assert len(do(session, 'song new "下雨天的便利商店"').data["ideas"]) == 3
    do(session, "song pick 2")
    song = session.song
    assert [x["bar_end"] - x["bar_start"] + 1 for x in session.recipe["sections"]] == [x.bars for x in song.sections]
    assert not any(snap(session).values())
    do(session, "song write")
    full = snap(session)
    assert any(full.values())
    bar = song.beats * 480
    a, b = song.start_bar(1) * bar, (song.start_bar(1) + song.sections[1].bars) * bar

    def split(d):
        return ({k: [n for n in v if a <= n[0] < b] for k, v in d.items()}, {k: [n for n in v if not a <= n[0] < b] for k, v in d.items()})

    do(session, "song write 2")
    here, others = split(snap(session))
    assert here != split(full)[0] and others == split(full)[1]
    do(session, "undo")
    assert snap(session) == full
    do(session, "undo")
    assert not any(snap(session).values())


def test_other_versions_are_kept_and_taste_is_learned(session):
    do(session, "song new x")
    do(session, "song pick 1")
    do(session, "song write 1")
    first, before = snap(session), dict(session.taste.weights)
    assert len(session.versions(1)) >= 2
    do(session, "song take 1 2")
    assert snap(session) != first and session.taste.weights != before
    do(session, "song take 1 1")
    assert snap(session) == first


def test_project_reopens_with_plan(session, tmp_path):
    do(session, "song new x")
    path = Path(do(session, "song pick 1").data["recipe_path"])
    do(session, "song write 1")
    do(session, "save")
    before = snap(session)
    edited = next(path.parent.glob("recipe_edit_*.json"))
    again = ConsoleSession(workspace_dir=tmp_path / "ws2", host_kind="fake")
    do(again, f'load "{edited}"')
    assert again.song.title == session.song.title and snap(again) == before


def test_rewriting_one_instrument_leaves_others(session):
    do(session, "song new x")
    do(session, "song pick 3")
    do(session, "song write 1")
    before = snap(session)
    do(session, "song add marimba 1")
    do(session, "song write 1 marimba")
    after = snap(session)
    assert after.pop("Marimba") and all(after[k] == v for k, v in before.items() if k != "Marimba")


def test_hum_grows_into_a_song(session, tmp_path):
    sf.write(tmp_path / "hum.wav", sing(TUNE, 92, 0.3, 0.01)[0], SR)
    assert "A 小調" in do(session, f'hum "{tmp_path / "hum.wav"}"').message
    do(session, "hum bpm 92")
    do(session, "hum move -3")
    assert [n.pitch for n in session.hummed.notes] == [p - 3 for *_, p in TUNE]
    do(session, "hum bpm 184")
    assert session.hummed.root == "F#" and session.hummed.notes[0].pitch == 54  # 重新整理時保留移調
    do(session, "hum bpm 92")
    do(session, "hum song 安靜的夜晚")
    do(session, "song pick 1")
    song = session.song
    assert (song.bpm, song.root, song.mode) == (92, "F#", "minor")
    k = next(i for i, x in enumerate(song.sections) if x.relation == "theme")
    do(session, f"song write {k + 1}")
    lead = song.sections[k].lead.title()
    at = song.start_bar(k) * song.beats * 480
    sung = [n.pitch for n in session.notes(lead) if n.start >= at][: len(TUNE)]
    shift = sung[0] - 54
    assert shift % 12 == 0 and sung == [p - 3 + shift for *_, p in TUNE]


def test_a_sentence_becomes_undoable_commands(session):
    do(session, "song new x")
    do(session, "song pick 1")
    do(session, "song write 1")
    tid = session.recipe["tracks"][0]["id"]
    before = json.dumps(session.recipe, sort_keys=True)

    def act(**k):
        return {"do": "talk", "section": "全部", "track": "無", "sound": "無", "how": "無", "amount": 0, "text": "", **k}

    Fake.answers = [{"say": "好", "actions": [act(do="volume", track=tid, amount=3), act(do="faster", amount=10)]}]
    r = do(session, "ai 第一軌大聲一點，整首快一成")
    assert r.data["steps"][0] == f"set extra_db {tid} 3.0" and r.data["steps"][1].startswith("tempo set 1.1")
    assert tid in Fake.asked[-1]
    for _ in range(2):
        do(session, "undo")
    assert json.dumps(session.recipe, sort_keys=True) == before


def test_ai_does_not_touch_a_loaded_song_it_did_not_write(session):
    do(session, "new demo classical")
    Fake.answers = [{"say": "", "actions": [{"do": "write", "section": "全部", "track": "無", "sound": "無", "how": "無", "amount": 0, "text": ""}]}]
    with pytest.raises(Exception, match="不是 Eunomos 寫的歌"):
        session.execute_command(parse_command_line("ai 重寫"))


def test_every_planned_instrument_gets_to_play(monkeypatch):
    """模型只想用一件樂器時，計畫裡的其他人過幾秒也要輪得到。"""
    from eunomos.ai import amt

    asked = []

    def stubborn(self, link, prompt, times, durations, notes, part, step, slot):
        t = min((x for x in times if x > (asked[-1][0] if asked else -1)), default=part.end)  # 每次往前走一格
        choices = notes(t, amt.DUR0 + 20)
        pick = max(choices, key=lambda n: choices[n] + (4.0 if (n - amt.NOTE0) // 128 == 0 else 0.0))  # 鋼琴永遠多 4 分
        asked.append((t, (pick - amt.NOTE0) // 128))
        return [t, amt.DUR0 + 20, pick], -1.0

    monkeypatch.setattr(amt.MusicModel, "_event", stubborn)
    voices = {0: amt.Voice((60, 62, 64)), 46: amt.Voice((72, 74)), 42: amt.Voice((48, 50))}
    part = amt.Part(0, 1200, voices, {t: 0.0 for t in range(0, 1200, 50)}, [20])
    w = amt.MusicModel("http://127.0.0.1:1").write(part, [], [])
    assert {e.program for e in w.events} == {0, 46, 42}
    assert sum(e.program == 0 for e in w.events) > len(w.events) / 2


def test_players_drift_but_stay_in_their_bar_and_can_be_read_back() -> None:
    from eunomos.ai.instruments import INSTRUMENTS
    from eunomos.ai.perform import loosen, on_grid, perform
    from eunomos.ai.plan import Section, Song
    from eunomos.ai.score import Note

    song = Song("試", "圖", 120.0, 4, "C", "minor", ["piano", "cello", "drums"], [], 0.3, 0.7)
    song.sections = [Section("一", 4, 3, ["piano", "cello", "drums"], "cello", "theme", "", "", 0)]
    p, c = INSTRUMENTS["piano"].program, INSTRUMENTS["cello"].program
    notes = sorted([Note(float(b), 1.0, 48 + b % 5, c) for b in range(16)] + [Note(b * 2.0, 2.0, x, p) for b in range(8) for x in (60, 63, 67)]
                   + [Note(float(b), 0.5, 36, 128) for b in range(16)])
    straight = perform(song, [notes])
    human = loosen(song, straight)
    assert human == loosen(song, straight) and len(human) == len(straight)
    late = [(b.start - a.start) * 500 for a, b in zip(sorted(straight, key=lambda n: (n.program, n.pitch, n.start)), sorted(human, key=lambda n: (n.program, n.pitch, n.start)))]
    assert 0 <= min(late) and 8 < max(late) <= 25.1 and len({round(x) for x in late}) > 5
    assert [n for n in human if n.program == 128] == [n for n in straight if n.program == 128]
    assert sorted((round(on_grid(n.start, 120.0), 3), n.pitch, n.program) for n in human) == sorted((n.start, n.pitch, n.program) for n in straight)


def test_drummer_plays_last_with_two_hands_and_keeps_going() -> None:
    from collections import Counter

    from eunomos.ai.amt import LIMB
    from eunomos.ai.compose import Composer, Take
    from eunomos.ai.instruments import DRUMS, INSTRUMENTS
    from eunomos.ai.plan import Section, Song
    from eunomos.ai.score import Note

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Fake.answers, Fake.asked = [], []
    song = Song("試", "圖", 120.0, 4, "C", "minor", ["piano", "cello", "drums"], [], 0.3, 0.7)
    song.sections = [Section("一", 8, 4, ["piano", "cello", "drums"], "cello", "theme", "", "", 0)]
    cello = INSTRUMENTS["cello"].program
    theme = Take([Note(float(b), 1.0, 48 + (b * 5) % 7, cello) for b in range(32)], cello, 0)
    try:
        takes = Composer(MusicModel(f"http://127.0.0.1:{srv.server_port}"), 2).with_counter(song, 0, theme, [], 2, 1)
    finally:
        srv.shutdown()
    assert len(takes) == 2
    for t in takes:
        hits = [n for n in t.notes if n.program == DRUMS]
        assert {int(n.start // 4) for n in hits} == set(range(8))
        assert max(Counter((n.start, LIMB[n.pitch]) for n in hits).values()) == 1
        assert {n.program for n in t.notes} == {INSTRUMENTS[k].program for k in song.palette}
