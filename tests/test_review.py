"""交付前檢查找到的毛病，每一個都留一個測試，免得再犯。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from eunomos.assets.config import resolve_vst3_plugin
from eunomos.console import ConsoleExecutionError, ConsoleSession
from eunomos.console.parser import parse_command_line as P

from .test_song import do, session, snap  # noqa: F401


@pytest.fixture
def s(tmp_path: Path) -> ConsoleSession:
    s = ConsoleSession(workspace_dir=tmp_path / "ws", projects_dir=tmp_path / "projects", host_kind="fake")
    do(s, "new one")
    do(s, "track sound Piano piano") if any(t["id"] == "Piano" for t in s.recipe["tracks"]) else None
    s.tid = next(t["id"] for t in s.recipe["tracks"] if t["instrument_type"] == "sound")
    do(s, f"note add {s.tid} 1.1 C4 1/4")
    return s


def test_leaving_a_project_saves_it_first(s, tmp_path) -> None:
    do(s, f"set extra_db {s.tid} -9")
    assert s.unsaved and "已經先存好" in do(s, f'load "{tmp_path / "projects" / "one"}"').message
    assert len(s.notes(s.tid)) == 1 and not s.unsaved
    do(s, f"set extra_db {s.tid} -3")
    do(s, "new two")
    do(s, f'load "{tmp_path / "projects" / "one"}"')
    assert next(t for t in s.recipe["tracks"] if t["id"] == s.tid)["mix"]["extra_db"] == -3
    do(s, "undo") if s.undo_entries else None
    assert not s.unsaved


def test_mixing_counts_as_a_change_and_old_autosaves_stay_quiet(s) -> None:
    do(s, "save")
    assert not s.needs_autosave
    do(s, f"set extra_db {s.tid} -6")
    assert s.needs_autosave
    d = s.autosave("timer")
    assert not s.needs_autosave and s.unsaved and json.loads((d / "meta.json").read_text(encoding="utf-8"))["unsaved"]


def test_newest_version_survives_copying(s, tmp_path) -> None:
    src = tmp_path / "projects" / "one"
    do(s, "save")
    do(s, f"note add {s.tid} 2.1 D4 1/4")
    do(s, "save")
    copy = tmp_path / "copy"
    shutil.copytree(src, copy)
    os.utime(copy / "recipe.json", (4e9, 4e9))  # 複製之後，檔案時間不可靠
    (copy / "recipe_edit_9.json").write_text("{壞掉", encoding="utf-8")
    do(s, f'load "{copy}"')
    assert len(s.notes(s.tid)) == 2


def test_strangers_project_cannot_reach_outside(s, tmp_path) -> None:
    evil = tmp_path / "evil.vst3"
    evil.write_bytes(b"x")
    vst = tmp_path / "vst"
    vst.mkdir()
    (vst / "Good.vst3").write_bytes(b"x")
    assert resolve_vst3_plugin(str(evil), {}, [vst]) is None and resolve_vst3_plugin("../evil.vst3", {}, [vst]) is None
    assert resolve_vst3_plugin(str(vst / "Good.vst3"), {}, [vst]) and resolve_vst3_plugin("good", {}, [vst])
    assert resolve_vst3_plugin("mine", {"mine": str(evil)}, [vst])
    p = tmp_path / "projects" / "one" / "recipe.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["project"]["name"] = "../../../pwn"
    p.write_text(json.dumps(rec), encoding="utf-8")
    do(s, f'load "{p}"')
    out = Path(do(s, "run").data["version_dir"])
    assert out.resolve().is_relative_to(tmp_path) and list(out.glob("*.wav")) and not list(tmp_path.parent.glob("pwn*"))
    rec["tracks"][0].update(audio_path="\\\\server\\share\\x.wav")
    p.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ConsoleExecutionError, match="網路"):
        do(s, f'load "{p}"')


def test_tempo_change_keeps_mix_moves_in_their_bars(s, tmp_path) -> None:
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros((48000 * 3, 2)), 48000)
    do(s, f'import_wav "{wav}" voice')
    do(s, f"auto pt {s.tid} volume 8 -6")
    do(s, "clip move voice c1 5.1")
    do(s, "tempo set 1.1 60")
    t = {t["id"]: t for t in s.recipe["tracks"]}
    assert t[s.tid]["lanes"]["volume"][0]["t"] == pytest.approx(16) and t["voice"]["clips"][0]["start"] == pytest.approx(16)
    do(s, "undo")
    assert {t["id"]: t for t in s.recipe["tracks"]}["voice"]["clips"][0]["start"] == pytest.approx(8)


def test_imported_recording_is_copied_and_whole(s, tmp_path) -> None:
    wav = tmp_path / "長錄音.wav"
    sf.write(str(wav), np.full((48000 * 30, 1), 0.1), 48000)
    do(s, f'import_wav "{wav}"')
    wav.unlink()
    r = do(s, "run")
    dur = sf.info(str(next(Path(r.data["version_dir"]).glob("*.wav")))).duration
    assert dur >= 29.5


def test_midi_files_with_odd_clocks(tmp_path) -> None:
    from eunomos.engine.midi_io import open_midi

    m = mido.MidiFile(ticks_per_beat=480)
    m.tracks.append(mido.MidiTrack([mido.Message("note_on", note=60, velocity=80), mido.Message("note_off", note=60, time=480)]))
    m.save(str(tmp_path / "a.mid"))
    b = bytearray((tmp_path / "a.mid").read_bytes())
    b[12:14] = b"\0\0"
    (tmp_path / "b.mid").write_bytes(b)
    with pytest.raises(ValueError, match="影片格數"):
        open_midi(tmp_path / "b.mid")


def test_sections_follow_their_music_when_bars_move(session) -> None:  # noqa: F811
    do(session, 'song new "雨"')
    do(session, "song pick 1")
    do(session, "song write")
    song = session.song
    before = [session._read_part(session.edit_model, session.recipe, song, i) for i in range(len(song.sections))]
    do(session, "bars insert 1 4")
    song = session.song
    assert song.start_bar(0) == 4 and [x["bar_start"] - 1 for x in session.recipe["sections"]] == [song.start_bar(i) for i in range(len(song.sections))]
    after = [session._read_part(session.edit_model, session.recipe, song, i) for i in range(len(song.sections))]
    assert [[(n.start, n.pitch) for n in p] for p in after] == [[(n.start, n.pitch) for n in p] for p in before]
    gone = song.start_bar(0) + 1, song.start_bar(1)
    do(session, f"bars del {gone[0]}-{gone[1]}")
    left = session.song
    assert [x.name for x in left.sections] == [x.name for x in song.sections[1:]] and left.start_bar(0) == 4
    others = {k: [n for n in v if not 0 <= n[0] / 480 / left.beats - left.start_bar(1) < left.sections[1].bars] for k, v in snap(session).items()}
    do(session, "song take 2") if len(session.versions(2)) > 1 else do(session, "song write 2")
    now = {k: [n for n in v if not 0 <= n[0] / 480 / left.beats - left.start_bar(1) < left.sections[1].bars] for k, v in snap(session).items()}
    assert now == others


def test_moving_the_song_moves_everything(session) -> None:  # noqa: F811
    do(session, 'song new "雨"')
    do(session, "song pick 1")
    do(session, "song write")
    root = session.recipe["ui"]["scale"]["root"]
    k = session.chosen_version(1)
    notes = {n.pitch for n in session._stored_notes(session._load_takes()[k], session.recipe["ui"]["song"]) if n.program != 128}
    do(session, "song move +5")
    assert session.recipe["ui"]["scale"]["root"] != root
    moved = {n.pitch for n in session._stored_notes(session._load_takes()[k], session.recipe["ui"]["song"]) if n.program != 128}
    assert moved == {p + 5 for p in notes}
    do(session, "undo")
    assert session.recipe["ui"]["scale"]["root"] == root


def test_broken_versions_file_is_not_overwritten(session) -> None:  # noqa: F811
    do(session, 'song new "雨"')
    do(session, "song pick 1")
    do(session, "song write")
    p = session._takes_path()
    p.write_text("{", encoding="utf-8")
    with pytest.raises(ConsoleExecutionError, match="版本檔壞了"):
        do(session, "song write 1")
    assert p.read_text(encoding="utf-8") == "{"


def test_stopping_keeps_what_is_done_and_a_failed_sentence_changes_nothing(session, monkeypatch) -> None:  # noqa: F811
    import threading

    do(session, 'song new "雨"')
    do(session, "song pick 1")
    real, stop, seen = session._write_section, threading.Event(), []

    def write(*a, **k):
        if seen:
            stop.set()
            session._check_cancel()
        seen.append(1)
        return real(*a, **k)

    session.cancel_event = stop
    monkeypatch.setattr(session, "_write_section", write)
    r = do(session, "song write")
    assert "前面寫好的都留著" in r.message and session.versions(1) and not session.versions(2) and any(snap(session).values())
    session.cancel_event = None
    full, depth = snap(session), len(session.undo_entries)
    monkeypatch.setattr(session, "_plan_commands", lambda *_a: (["song move +2", "song write 99"], []))
    with pytest.raises(ConsoleExecutionError):
        session.execute_command(P('ai "升高一點再寫"'))
    assert snap(session) == full and len(session.undo_entries) == depth


def test_names_with_spaces_and_hash_work_in_the_mixer(s) -> None:
    from eunomos.console.parser import quote

    for name in ("右手 旋律", "#1_Bass"):
        assert P(f"set pan {quote(name)} 0.2").args[1] == name


def test_song_breathes(session) -> None:  # noqa: F811
    from eunomos.engine import controls

    do(session, 'song new "雨"')
    do(session, "song pick 1")
    base = session.song.bpm
    do(session, "song write")
    m = session.edit_model
    curve = m.tempo_events()
    assert len(curve) > 5 and curve[-1][1] < base * 0.9 and max(b for _, b in curve) < base * 1.04  # 最後慢下來，平常只差一點點
    from eunomos.ai.perform import PEDALED, SWELL

    for t in session.recipe["tracks"]:
        used = set(controls.used(session.edit_model, t["id"]))
        assert not session.notes(t["id"]) or used == ({11} if t["sound"] in SWELL else {64} if t["sound"] in PEDALED else set())
    do(session, f"tempo set 1.1 {base * 0.5 + 40:g}")
    slower = session.edit_model.tempo_events()
    assert len(slower) == len(curve) and session.main_bpm() == pytest.approx(base * 0.5 + 40)
    do(session, "song write 1")  # 改過的速度，重寫以後還在
    assert session.main_bpm() == pytest.approx(base * 0.5 + 40) and session.edit_model.tempo_events()[-1][1] < session.main_bpm()
    do(session, "tempo set 3.1 99")
    mine = session.edit_model.tempo_events()
    do(session, "song write 1")
    assert session.edit_model.tempo_events() == mine  # 使用者自己畫的速度不動


def _line(starts, program=0, pitch=60):
    from eunomos.ai.score import Note

    return [Note(float(s), 0.5, pitch + i % 5, program) for i, s in enumerate(starts)]


def test_dull_music_is_sent_back() -> None:
    from eunomos.ai.instruments import DRUMS
    from eunomos.ai.score import Note, examine

    bass = [Note(b * 4.0 + k, 1.0, 40 + b % 3, 32) for b in range(8) for k in (0, 2)]
    square = examine(_line(range(32)) + bass, 0, 4, 0, 8)
    assert "旋律每個音都踩在拍子上" in square.faults and "旋律的節奏一直一樣" in square.faults
    free = [b * 4 + x for b in range(8) for x in ((0, 1.5, 2.5) if b % 2 else (0.5, 1, 2.5, 3.5) if b % 3 else (1, 1.5, 3))]
    good = examine(_line(free) + bass, 0, 4, 0, 8)
    assert not {"旋律每個音都踩在拍子上", "旋律的節奏一直一樣", "旋律中間不見了", "聽不出拍子"} & set(good.faults)
    assert "旋律中間不見了" in examine(_line([x for x in free if x < 16]) + bass, 0, 4, 0, 8).faults
    loop = [Note(b * 4.0 + k, 0.25, 36, DRUMS) for b in range(8) for k in (0, 1.5)]
    assert "鼓一直重複同一小節" in examine(_line(free) + bass + loop, 0, 4, 0, 8).faults


def test_long_theme_and_return_keep_singing(session) -> None:  # noqa: F811
    from eunomos.ai.compose import Composer, Take
    from eunomos.ai.plan import Section, Song
    from eunomos.ai.score import Note, lead_line

    theme = Take([Note(float(b * 4 + k), 0.5, 60 + (b * k) % 7, 0) for b in range(8) for k in (0, 1.5, 3)], 0, 1)
    song = Song("x", "", 100, 4, "C", "major", ["piano", "cello"], sections=[
        Section("a", 14, 3, ["piano", "cello"], "piano", "theme"), Section("b", 12, 3, ["piano", "cello"], "piano", "return")])
    c = Composer(session.runtime.music(), 2)
    long = c.section(song, 0, theme, [], 2, 1)
    assert all(max(n.start for n in lead_line(t.notes, 0)) > 44 for t in long)
    back = c.section(song, 1, theme, [], 2, 1)
    tune = [(n.start, n.pitch) for n in theme.notes]
    for t in back:
        got = [(n.start, n.pitch) for n in lead_line(t.notes, 0)]
        assert got[:3] == tune[:3] and got[:len(tune)] != tune


def test_long_notes_swell_and_the_pedal_follows_the_harmony() -> None:
    from eunomos.ai.instruments import INSTRUMENTS
    from eunomos.ai.perform import Played, pedals, swells

    cello = INSTRUMENTS["cello"].program
    v = dict(swells([Played(0.0, 4.0, 48, cello, 80), Played(4.0, 1.0, 50, cello, 80)])[cello])
    top = max(v, key=v.get)
    assert 1.5 < top < 3 and v[top] > max(v[0.0], v[max(t for t in v if t < 4)]) + 10 and v[4.0] > v[0.0]  # 連著的音不重新起音
    p = pedals([Played(0.0, 1.0, 36, 0, 80), Played(1.0, 1.0, 64, 0, 70), Played(2.0, 1.0, 41, 0, 80), Played(8.0, 1.0, 43, 0, 80)], 4)[0]
    down = [t for t, x in p if x]
    assert [round(t) for t in down] == [0, 2, 8] and p[-1][1] == 0 and all(a[1] != b[1] for a, b in zip(p, p[1:]))


def test_save_as_and_rename(s, tmp_path) -> None:
    do(s, "save as 第二版 慢")
    new = tmp_path / "projects" / "第二版 慢"
    assert s.recipe["project"]["name"] == "第二版 慢" and s.recipe_path.parent == new and not s.unsaved
    do(s, f"note add {s.tid} 2.1 D4 1/4")
    do(s, "save")
    do(s, f'load "{tmp_path / "projects" / "one"}"')
    assert s.recipe["project"]["name"] == "one" and not s.notes(s.tid)  # 原本的那一份停在上次存檔
    do(s, f'load "{new}"')
    assert len(s.notes(s.tid)) == 2
    do(s, "rename 夏天")
    assert s.recipe["project"]["name"] == "夏天"
    do(s, "undo")
    assert s.recipe["project"]["name"] == "第二版 慢"


def test_export_folder_holds_only_music(s) -> None:
    r = do(s, "export master")
    d = Path(r.data["version_dir"])
    assert str(d) in r.message and {p.suffix for p in d.iterdir()} <= {".wav", ".mp3", ""} and (d / "細節").is_dir()


def test_recording_keeps_bend_and_modulation(s) -> None:
    from eunomos.engine import controls
    from eunomos.engine.recorder import Recorder

    r = Recorder(48000, 0)
    for k in range(6):
        r.on_out(10.0 + k * 0.5, k * 24000, 24000)
    for ev in ((10.1, 0x90, 60, 90), (10.3, 0xE0, 0, 96), (10.5, 0xB0, 1, 70), (10.6, 0xB0, 64, 127), (11.0, 0x80, 60, 0), (11.2, 0xB0, 64, 0)):
        r.on_midi(ev)
    r.end_u = 6 * 24000
    s.execute_script("\n".join(s.finish_midi_recording(r, s.tid)))
    m = s.edit_model
    assert controls.points(m, s.tid, "bend")[0][1] == 4096 and controls.points(m, s.tid, 1)[0][1] == 70 and 64 not in controls.used(m, s.tid)


def test_melody_can_start_before_the_bar() -> None:
    from eunomos.ai.hum import placed

    m = placed([(60, 0.75), (60, 0.25), (62, 1), (60, 1)], 100, 3).begin(3)
    assert [n.start for n in m.notes] == [2.0, 2.75, 3.0, 4.0] and m.bars == 2 and m.begin(1).notes[0].start == 0


def test_window_after_export(s, tmp_path, qtbot) -> None:
    from PySide6.QtWidgets import QPushButton

    from eunomos.gui.main_window import EunomosMainWindow
    from eunomos.gui.realtime_mixer import NullAudioBackend

    win = EunomosMainWindow(session=s, config_path=tmp_path / "c.json", audio_backend=NullAudioBackend())
    qtbot.addWidget(win)
    win.execute_console_text(f"set extra_db {s.tid} -4", source="mouse")
    assert "•" in win.project_badge.text()
    win.execute_console_text("save", source="mouse")
    assert "•" not in win.project_badge.text()
    seen = []
    win.chat.folder_requested.disconnect()
    win.chat.folder_requested.connect(seen.append)
    win.execute_console_text("export midi", source="mouse")
    win.chat.findChild(QPushButton, "OpenFolderBtn").click()
    assert seen and Path(seen[0]).is_dir()


def test_simplified_slips_become_traditional() -> None:
    from eunomos.ai.traditional import traditional

    assert traditional({"title": "雪落琴弦间", "arc": ["敲击以后，在台上", 3]}) == {"title": "雪落琴弦間", "arc": ["敲擊以后，在台上", 3]}
    assert traditional("打开间奏", keep="载入「间奏」") == "打開间奏"


def _roll(s, tmp_path, qtbot):
    from eunomos.gui import EunomosMainWindow
    from eunomos.gui.realtime_mixer import NullAudioBackend

    win = EunomosMainWindow(session=s, config_path=tmp_path / "c.json", audio_backend=NullAudioBackend())
    qtbot.addWidget(win)
    win._save_quietly = lambda: None
    dlg = win.open_piano_roll(s.recipe["tracks"][0]["id"])
    win.resize(1300, 800)
    win.show()
    return win, dlg.piano_roll


def test_notes_drawn_while_sound_is_made_show_at_once_and_get_played(s, tmp_path, qtbot) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    win, roll = _roll(s, tmp_path, qtbot)
    c, seen = roll.canvas, []
    before, real = c.note_count(), s._cmd_render if hasattr(s, "_cmd_render") else None
    render, busy = s.execute_script, {}

    def slow(text):
        if text == "render":
            busy["go"].wait(10)
        return render(text)

    import threading

    busy["go"] = threading.Event()
    s.execute_script = slow
    roll.heard.connect(lambda p, v: seen.append((p, v)))
    win.run_command_async("render", source="mouse")
    qtbot.waitUntil(lambda: s._held_events is not None)
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(c.KEY_W + 200, c.RULER_H + 20))
    assert c.note_count() == before + 1 and len(seen) == 2 and seen[0][1] > 0 and seen[1][1] == 0
    busy["go"].set()
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=60000)
    assert real is None or not s.stems_stale


def test_edits_wait_while_the_song_is_being_written(s, tmp_path, qtbot) -> None:
    import threading

    win, roll = _roll(s, tmp_path, qtbot)
    go, run = threading.Event(), s.execute_script
    s.execute_script = lambda text: go.wait(10) and [] if text == "song write" else run(text)
    win.run_command_async("song write")
    n = roll.canvas.note_count()
    assert roll.canvas.cmd_add_note(0, 60, 240) == [] and roll.canvas.note_count() == n
    assert roll.hint_label.text().startswith("沒有改到")
    go.set()
    qtbot.waitUntil(lambda: not win.is_task_running())
    assert roll.canvas.cmd_add_note(0, 60, 240)
    assert roll.hint_label.text().startswith("在空白處")


def test_notes_changed_during_playing_make_the_sound_stale(s) -> None:
    do(s, "render")
    assert not s.stems_stale
    import eunomos.console.executor as X

    real = X.render_stems_cached
    tid = s.recipe["tracks"][0]["id"]

    def busy(**kw):
        out = real(**kw)
        s._note_rev += 1  # 途中有人改了音符
        return out

    X.render_stems_cached = busy
    try:
        s.execute_command(P(f"note add {tid} 1.1 C5 1/4"))
        do(s, "render")
    finally:
        X.render_stems_cached = real
    assert s.stems_stale


def test_a_rescued_song_is_in_the_recent_list(s, qtbot, tmp_path) -> None:
    from eunomos.gui.main_window import EunomosMainWindow
    from eunomos.gui.realtime_mixer import NullAudioBackend

    where = s.recipe_path.parent
    s.autosave("timer")
    later = ConsoleSession(workspace_dir=s.workspace_dir, projects_dir=tmp_path / "projects", host_kind="fake")
    win = EunomosMainWindow(session=later, config_path=tmp_path / "c.json", audio_backend=NullAudioBackend())
    qtbot.addWidget(win)
    assert win.offer_autosave_restore(ask=lambda text: True)
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["recent_projects"] == [str(where.resolve())]


def _quiet_song(players: list[list[str]], leads: list[str]):
    from eunomos.ai.plan import Section, Song

    return Song("測試", "x", 50.0, 4, "C", "major", sorted({k for p in players for k in p}), [],
                [Section(str(i), 4, 2, p, k, "theme" if i == 0 else "return") for i, (p, k) in enumerate(zip(players, leads))])


def test_blown_phrase_ends_ring_and_repeat_the_same_way():
    """吹的樂器一句唱完會慢慢放掉；重算一次，長短不變。鋼琴不受影響。"""
    from eunomos.ai.instruments import INSTRUMENTS
    from eunomos.ai.perform import perform
    from eunomos.ai.score import Note

    for key, longer in (("harmonica", True), ("piano", False)):
        p = INSTRUMENTS[key].program
        song = _quiet_song([[key]], [key])
        once = perform(song, [[Note(0.0, 0.5, 72, p), Note(0.5, 0.5, 74, p), Note(5.0, 0.5, 72, p), Note(12.0, 1.0, 72, p)]])
        ends = {n.start: n.dur for n in once}
        assert (ends[0.5] > 1.0) is longer and ends[0.0] <= 0.5
        again = perform(song, [[Note(n.start, n.dur, n.pitch, p) for n in once]])
        assert {n.start: n.dur for n in again} == ends


def test_singer_steps_back_when_it_accompanies():
    from eunomos.ai.instruments import INSTRUMENTS
    from eunomos.ai.perform import perform
    from eunomos.ai.score import Note

    h, g = INSTRUMENTS["harmonica"].program, INSTRUMENTS["nylon_guitar"].program
    song = _quiet_song([["harmonica", "nylon_guitar"], ["nylon_guitar", "harmonica"]], ["harmonica", "nylon_guitar"])
    tune = [Note(float(i), 1.0, 72, h) for i in range(8)] + [Note(float(i), 1.0, 60, g) for i in range(8)]
    out = [n for n in perform(song, [tune, tune]) if n.program == h]
    lead, back = [[n.vel for n in out if a <= n.start < a + 16] for a in (0, 16)]
    assert min(lead) > max(back) + 5


def test_swells_count_seconds_not_beats():
    """慢歌的一拍也是長音：要有起音、有放掉。快歌的一拍很短，不用。"""
    from eunomos.ai.instruments import INSTRUMENTS
    from eunomos.ai.perform import Played, swells

    p = INSTRUMENTS["harmonica"].program
    note = [Played(0.0, 1.0, 72, p, 70)]
    slow, fast = [v for _, v in swells(note, 50.0)[p]], swells(note, 180.0)[p]
    assert len(fast) == 1
    assert slow[0] < max(slow) - 15 and slow[-1] < max(slow) - 15


def test_reed_melody_sits_further_back():
    import numpy as np

    from eunomos.engine.auto_mix import REEDY, Part, decide

    sr = 44100
    t = np.arange(sr * 6) / sr
    y = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2)
    notes = [(float(i), 1.0, 69, 80) for i in range(6)]
    gain = [decide([Part("a", y, notes, lead_share=1.0, reedy=r), Part("b", y * 0.5, notes, lead_share=0.0)], sr)[0]["a"]["gain"] for r in (False, True)]
    assert abs(gain[0] - gain[1] - REEDY) < 0.11


def test_dry_blown_instrument_is_put_in_the_same_room():
    """左右一樣、又亮又乾的吹奏聲要多一點空間；本來就寬的、不是吹的，不動。"""
    import numpy as np

    from eunomos.engine.auto_mix import Part, decide

    sr = 44100
    t = np.arange(sr * 6) / sr
    saw = sum(np.sin(2 * np.pi * 440 * k * t) / k for k in range(1, 15)) * 0.1
    wide = np.stack([saw, np.roll(saw, 37)])
    notes = [(float(i), 1.0, 69, 80) for i in range(6)]
    wet = [decide([Part("a", y, notes, lead_share=1.0, blown=b)], sr)[0]["a"]["wet"] for y, b in ((np.stack([saw] * 2), True), (wide, True), (np.stack([saw] * 2), False))]
    assert wet[0] > wet[1] * 1.5 and wet[1] == wet[2]
