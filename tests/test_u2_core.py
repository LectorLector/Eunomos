"""U2 核心（無 GUI）測試：編輯指令、undo、位置／音名解析、速度地圖、MIDI 寫回、重播、快取、自動存檔。"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from fractions import Fraction
from pathlib import Path

import mido
import pytest

from eunomos.console import ConsoleSession
from eunomos.console.executor import ConsoleExecutionError
from eunomos.console.parser import CommandSyntaxError, parse_command_line
from eunomos.engine.midi_edit import (
    EditError,
    EditModel,
    EditSyntaxError,
    parse_length_quarters,
    parse_pitch,
    pitch_name,
)
from eunomos.engine.midi_io import load_midi
from eunomos.gui.terminal_logic import PALETTE, TermContext, complete, known_verbs
from tests.test_phase3 import _make_mini_project

VIOLIN = "Violin_Lead_Long"


def _sha1(p: Path) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def _session(tmp_path: Path, name: str = "ws") -> tuple[ConsoleSession, Path]:
    proj = _make_mini_project(tmp_path) if not (tmp_path / "demo_proj").exists() else tmp_path / "demo_proj"
    s = ConsoleSession(workspace_dir=tmp_path / name, host_kind="fake")
    r = s.execute_script(f'load "{proj}"')
    assert r[0].ok
    return s, proj


def _snap(s: ConsoleSession):
    m = s.edit_model
    return (
        copy.deepcopy(s.recipe),
        m.content_hash(),
        tuple((k, tuple(m.notes(k))) for k in m.keys()),
        tuple(m.tempo_events()),
        tuple(m.timesig_events()),
    )


def _all_notes(s: ConsoleSession) -> dict[str, list[tuple]]:
    m = s.edit_model
    return {k: [(n.id, n.start, n.dur, n.pitch, n.vel) for n in m.notes(k)] for k in m.keys()}


def _loaded_notes(midi: Path) -> dict[str, list[tuple]]:
    tracks, _, _ = load_midi(midi)
    return {k: v["notes"] for k, v in tracks.items()}


def _make_rit_project(tmp_path: Path) -> Path:
    """在迷你專案的 MIDI 上加入固定值的漸慢（密集速度事件）。"""
    proj = _make_mini_project(tmp_path)
    mp = proj / "arrangement.mid"
    mid = mido.MidiFile(str(mp))
    conductor = mid.tracks[0]
    # 重建速度軌：tick 0 為 120 BPM；第 2 小節起每 120 tick 一個事件，BPM 由 120 線性降到 60，之後維持
    evs = [(0, mido.bpm2tempo(120))]
    t = 1920
    for i in range(1, 61):
        evs.append((t, mido.bpm2tempo(120 - i)))
        t += 120
    evs.append((t + 2000, mido.bpm2tempo(60)))
    track = mido.MidiTrack()
    prev = 0
    for tk, tp in evs:
        track.append(mido.MetaMessage("set_tempo", tempo=tp, time=tk - prev))
        prev = tk
    mid.tracks[0] = track
    mid.save(str(mp))
    return proj


# ───────────────────────────── 解析 ─────────────────────────────
def test_pitch_length_and_position_parsing(tmp_path):
    assert parse_pitch("C4") == 60 and parse_pitch("F#3") == 54 and parse_pitch("Bb5") == 82
    assert parse_pitch("bb5") == 82 and parse_pitch("60") == 60 and parse_pitch("C-1") == 0
    assert pitch_name(60) == "C4" and pitch_name(54) == "F#3"
    for bad in ("H4", "128", "C", "C10"):
        with pytest.raises(EditSyntaxError):
            parse_pitch(bad)
    assert parse_length_quarters("1/8") == Fraction(1, 2)
    assert parse_length_quarters("1/16t") == Fraction(1, 6)
    assert parse_length_quarters("1/4.") == Fraction(3, 2)
    assert parse_length_quarters("0.5") == Fraction(1, 2) and parse_length_quarters("2") == 2
    with pytest.raises(EditSyntaxError):
        parse_length_quarters("abc")

    m = EditModel(480)
    assert m.parse_position("1.1") == 0 and m.parse_position("2") == 1920
    assert m.parse_position("1.3.120") == 960 + 120 and m.parse_position("3.2") == 3840 + 480
    for bad in ("1.5", "1.1.480", "0.1", "x", "1.1.1.1"):
        with pytest.raises(EditSyntaxError):
            m.parse_position(bad)
    assert m.format_position(960 + 120) == "1.3.120" and m.format_position(1920) == "2.1"
    # 拍號變化：第 2 小節起 3/4
    m.set_timesig(m.bar_to_tick(2), 3, 4)
    assert m.bar_to_tick(3) == 1920 + 1440
    assert m.parse_position("3.1") == 3360
    assert m.locate(3360) == (3, 1, 0)
    with pytest.raises(EditSyntaxError):
        m.parse_position("2.4")
    m.set_timesig(m.bar_to_tick(4), 6, 8)
    assert m.parse_position("4.6") == m.bar_to_tick(4) + 5 * 240


def test_parser_keeps_sharp_in_note_names_and_inline_comments():
    c = parse_command_line("note add Violin 1.1 F#3 1/8 # comment")
    assert c is not None and c.args == ("add", "Violin", "1.1", "F#3", "1/8")
    assert parse_command_line("# whole line") is None
    with pytest.raises(CommandSyntaxError):
        parse_command_line("note")
    with pytest.raises(CommandSyntaxError):
        parse_command_line("chord Piano 1.1")


# ───────────────────────────── 指令＋undo ─────────────────────────────
EDIT_SCRIPT = [
    f"note add {VIOLIN} 1.2.50 C5 1/8 80",
    f"note move {VIOLIN} 2 +0.5 -2",
    f"note len {VIOLIN} 2 1/4",
    f"note vel {VIOLIN} 2 100",
    f"note copy {VIOLIN} 2 to 1.4",
    f"quantize {VIOLIN} 1/16 80%",
    f"note del {VIOLIN} 3",
    f"note del {VIOLIN} range 1.1-1.4 70-80",
    f"chord {VIOLIN} 1.1 C4 maj 1/2",
    "section add 前奏 90",
    "section move 前奏 91",
    "section rename 前奏 序曲",
    "section del 序曲",
    "tempo set 1.3 90",
    "tempo del 1.3",
    "timesig set 2 3/4",
    "loop 2-5",
    "loop off",
    "scale D dorian",
    "scale off",
    "track add NewStr orchestra violin",
    "note add NewStr 1.1 G3 1 70",
    "track rename NewStr NewStr2",
    "track group NewStr2 other",
    "track del NewStr2",
]


def test_every_edit_command_changes_state_and_undoes(tmp_path):
    s, _ = _session(tmp_path)
    seen = []
    s.on_edit_changed.append(lambda kind, raw: seen.append((kind, raw)))
    for line in EDIT_SCRIPT:
        before = _snap(s)
        r = s.execute_script(line)[0]
        assert r.ok, line
        after = _snap(s)
        assert after != before, f"{line} 沒有改變任何東西"
        u = s.execute_script("undo")[0]
        assert u.ok
        assert _snap(s) == before, f"undo 沒還原：{line}"
        s.execute_script(line)
    assert s.history == EDIT_SCRIPT
    assert [k for k, _ in seen].count("undo") == len(EDIT_SCRIPT)
    assert len(seen) == 3 * len(EDIT_SCRIPT)

    # 逐步用獨立 session 驗證關鍵數值
    s2, _ = _session(tmp_path, "ws2")
    s2.execute_script(f"note add {VIOLIN} 1.2.50 C5 1/8 80")
    note = s2.notes(VIOLIN)[-1] if s2.notes(VIOLIN)[-1].id == 2 else next(x for x in s2.notes(VIOLIN) if x.id == 2)
    assert (note.start, note.dur, note.pitch, note.vel) == (530, 240, 72, 80)
    s2.execute_script(f"note move {VIOLIN} 2 +0.5 -2")
    note = next(x for x in s2.notes(VIOLIN) if x.id == 2)
    assert (note.start, note.pitch) == (770, 70)
    r = s2.execute_script(f"note copy {VIOLIN} 2 to 1.4")[0]
    assert r.data["ids"] == [3]
    assert next(x for x in s2.notes(VIOLIN) if x.id == 3).start == 1440
    r = s2.execute_script(f"chord {VIOLIN} 2.1 C4 maj7 1")[0]
    assert sorted(x.pitch for x in s2.notes(VIOLIN) if x.id in r.data["ids"]) == [60, 64, 67, 71]
    s2.execute_script(f"quantize {VIOLIN} 1/16 100")
    assert next(x for x in s2.notes(VIOLIN) if x.id == 2).start == 720
    s2.execute_script("section add 副歌 90\nloop 3-4\nscale Bb minor")
    assert s2.sections[-1] == {"name": "副歌", "bar_start": 90, "bar_end": 90}
    assert s2.loop_range == (3, 4) and s2.scale == ("A#", "minor")
    assert s2.scale_pitch_classes() == frozenset({10, 0, 1, 3, 5, 6, 8})
    assert s2.recipe["ui"]["loop"] == {"start_bar": 3, "end_bar": 4}


def test_edit_errors_do_not_change_state(tmp_path):
    s, _ = _session(tmp_path)
    s.execute_script(f"note add {VIOLIN} 1.1 C4 1")
    before = _snap(s)
    bad = [
        f"note del {VIOLIN} 99",
        f"note add {VIOLIN} 1.9 C4 1",
        f"note move {VIOLIN} 1 -10 +0",
        "note add Nope 1.1 C4 1",
        "section del 不存在",
        "tempo del 1.3",
        "track del Nope",
        "track rename Piano Flute_Echo",
        "track sound Piano kazoo",
        "scale C weird",
    ]
    for line in bad:
        with pytest.raises((ConsoleExecutionError, CommandSyntaxError)):
            s.execute_script(line)
    assert _snap(s) == before
    assert s.history == [f"note add {VIOLIN} 1.1 C4 1"]


# ───────────────────────────── 速度地圖 ─────────────────────────────
def test_tempo_set_keeps_ritardando_and_prefix_seconds(tmp_path):
    proj = _make_rit_project(tmp_path)
    orig_midi = proj / "arrangement.mid"
    h0 = _sha1(orig_midi)
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    s.execute_script(f'load "{proj}"')
    m0 = s.edit_model
    ev0 = [(t, tp) for t, tp, _ in m0.tempo]
    assert len(ev0) > 60
    tmap0 = m0.tempo_map()
    bar5 = m0.parse_position("5.1.60")  # 不在原事件格線上，避免取代任何原事件
    assert bar5 == 7740 and all(t != bar5 for t, _ in ev0)

    s.execute_script("tempo set 5.1.60 90")
    s.execute_script("save")
    new_path = s.midi_path
    assert new_path.name == "arrangement_edit_1.mid" and new_path != orig_midi
    assert _sha1(orig_midi) == h0  # 原檔不變

    _, _, tmap1 = load_midi(new_path)
    # 第 5 小節之前每個 tick 的秒數不變
    for tick in list(range(0, bar5, 37)) + [bar5 - 1, bar5]:
        assert tmap1.tick_to_seconds(tick) == pytest.approx(tmap0.tick_to_seconds(tick), abs=1e-12)
    ev1 = list(tmap1.events)
    new_ev = (bar5, mido.bpm2tempo(90))
    assert new_ev in ev1
    # 原本的事件只有「剛好在 5.1 的那一個」可被取代，其餘全部保留且順序不變
    kept0 = [e for e in ev0 if e[0] != bar5]
    assert [e for e in ev1 if e != new_ev] == kept0
    # 原本事件之間（5.1 之後第一個原事件起）的相對秒數結構不變
    after0 = [e for e in ev0 if e[0] > bar5]
    for (ta, _), (tb, _) in zip(after0[1:], after0[2:]):
        d0 = tmap0.tick_to_seconds(tb) - tmap0.tick_to_seconds(ta)
        d1 = tmap1.tick_to_seconds(tb) - tmap1.tick_to_seconds(ta)
        assert d1 == pytest.approx(d0, abs=1e-9)
    # 模型的速度地圖與重新讀取的一致
    assert tuple(s.edit_model.tempo_map().events) == tmap1.events

    # tempo del 還原後與原圖完全相同
    s.execute_script("tempo del 5.1.60")
    assert tuple(s.edit_model.tempo_map().events) == tmap0.events


# ───────────────────────────── MIDI 寫回 ─────────────────────────────
@pytest.mark.parametrize("rit", [False, True])
def test_midi_roundtrip_identical(tmp_path, rit):
    proj = _make_rit_project(tmp_path) if rit else _make_mini_project(tmp_path)
    orig = proj / "arrangement.mid"
    tr0, len0, tm0 = load_midi(orig)
    model = EditModel.from_midi(orig)
    out = model.to_midi(tmp_path / "rt.mid")
    tr1, len1, tm1 = load_midi(out)
    assert {k: v["notes"] for k, v in tr0.items()} == {k: v["notes"] for k, v in tr1.items()}
    assert {k: v["cc1"] for k, v in tr0.items()} == {k: v["cc1"] for k, v in tr1.items()}
    assert tm0.events == tm1.events and len0 == len1
    # 再讀一次模型：內容雜湊相同
    assert EditModel.from_midi(out).content_hash() == model.content_hash()


def test_non_note_events_survive(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
    t0.append(mido.MetaMessage("marker", text="A", time=480))
    mid.tracks.append(t0)
    t1 = mido.MidiTrack()
    t1.append(mido.MetaMessage("track_name", name="Lead", time=0))
    t1.append(mido.Message("control_change", control=1, value=40, time=0))
    t1.append(mido.Message("note_on", note=60, velocity=90, time=0))
    t1.append(mido.Message("control_change", control=1, value=90, time=240))
    t1.append(mido.Message("note_off", note=60, velocity=0, time=240))
    t1.append(mido.Message("pitchwheel", pitch=100, time=0))
    mid.tracks.append(t1)
    p = tmp_path / "a.mid"
    mid.save(str(p))
    m = EditModel.from_midi(p, {"Lead": ["Lead"]})
    m.add_note("Lead", 960, 64, 480, 70)
    out = m.to_midi(tmp_path / "b.mid")
    back = mido.MidiFile(str(out))
    kinds = [[x.type for x in tr] for tr in back.tracks]
    assert "marker" in kinds[0] and "time_signature" in kinds[0]
    assert kinds[1].count("control_change") == 2 and "pitchwheel" in kinds[1]
    tr, _, _ = load_midi(out)
    assert [(n[2], n[3]) for n in tr["Lead"]["notes"]] == [(60, 90), (64, 70)]
    assert tr["Lead"]["cc1"] == load_midi(p)[0]["Lead"]["cc1"]


def test_note_ids_stable_and_sorted(tmp_path):
    s, _ = _session(tmp_path)
    piano = s.notes("Piano")  # 兩個來源軌共用一組 id
    assert [n.id for n in piano] == [1, 2, 3]
    assert [(n.start, n.pitch) for n in piano] == [(0, 48), (0, 72), (960, 76)]
    r = s.execute_script("note add Piano 1.4 C4 1/4")[0]
    assert r.data["ids"] == [4]
    assert [n.id for n in s.notes("Piano")][-1] == 4
    # 前綴與大小寫都可定位軌道
    assert s.execute_script("note vel violin 1 55")[0].ok
    assert s.notes(VIOLIN)[0].vel == 55


# ───────────────────────────── 重播 ─────────────────────────────
def test_replay_gives_identical_notes_and_midi(tmp_path):
    proj = _make_mini_project(tmp_path)
    s1 = ConsoleSession(workspace_dir=tmp_path / "ws1", host_kind="fake")
    s1.execute_script(f'load "{proj}"')
    mouse = [
        f"note add {VIOLIN} 1.1 E5 1/4 90",
        f"note add {VIOLIN} 1.2.35 G5 1/8 80",
        f"note add {VIOLIN} 1.3 A5 1/8 85",
        f"note del {VIOLIN} 1",
        f"note move {VIOLIN} 3 +0.25 +2",
        f"quantize {VIOLIN} 1/16 100",
    ]
    for line in mouse:
        s1.execute_script(line)
    s1.execute_script("save")
    s2 = ConsoleSession(workspace_dir=tmp_path / "ws2", host_kind="fake")
    s2.execute_script(f'load "{proj / "recipe.json"}"')  # 從原本的檔開始；開資料夾會接著上次存的
    s2.execute_script("\n".join(s1.history))
    assert _all_notes(s1) == _all_notes(s2)
    assert s1.edit_model.content_hash() == s2.edit_model.content_hash()
    s2.execute_script("save")
    # 兩邊各寫一個 edit 檔（s2 看到專案資料夾已有 edit_1，所以寫 edit_2），音符逐音相同
    assert _loaded_notes(s1.midi_path) == _loaded_notes(s2.midi_path)
    assert s1.history == s2.history == mouse


# ───────────────────────────── 快取 ─────────────────────────────
def test_only_edited_track_rerenders(tmp_path):
    s, proj = _session(tmp_path)
    h0 = _sha1(proj / "arrangement.mid")
    r1 = s.execute_script("run")[0]
    assert r1.ok
    total = r1.data["rendered_count"]
    assert total > 3 and r1.data["cache_hits"] == 0
    paths1 = dict(s._stem_state["substem_paths"])
    mtimes1 = {k: p.stat().st_mtime_ns for k, p in paths1.items()}
    bytes1 = {k: p.read_bytes() for k, p in paths1.items()}

    s.execute_script(f"note add {VIOLIN} 1.3 C5 1/8 80")  # 不超出曲長
    r2 = s.execute_script("run")[0]
    assert r2.ok
    assert r2.data["rendered_count"] == 1
    assert r2.data["cache_hits"] == total - 1
    assert s.midi_path.name == "arrangement_edit_1.mid"
    assert s.recipe["midi"]["filename"] == "arrangement_edit_1.mid"
    paths2 = s._stem_state["substem_paths"]
    for k, p in paths1.items():
        if k == VIOLIN:
            assert paths2[k] != p
        else:
            assert paths2[k] == p and p.stat().st_mtime_ns == mtimes1[k] and p.read_bytes() == bytes1[k]

    # undo 回到原內容：全部快取命中，MIDI 參照回到原檔
    s.execute_script("undo")
    r3 = s.execute_script("run")[0]
    assert r3.data["rendered_count"] == 0
    assert s.midi_path.name == "arrangement.mid" and s.recipe["midi"]["filename"] == (
        json.loads((proj / "recipe.json").read_text(encoding="utf-8"))["midi"]["filename"]
    )
    assert _sha1(proj / "arrangement.mid") == h0

    # 再編輯（同樣內容）不會再多寫一個檔
    s.execute_script(f"note add {VIOLIN} 1.3 C5 1/8 80")
    s.execute_script("save")
    assert s.midi_path.name == "arrangement_edit_1.mid"
    assert sorted(p.name for p in proj.glob("arrangement_edit_*.mid")) == ["arrangement_edit_1.mid"]


def test_added_track_renders_and_mix_ok(tmp_path):
    s, _ = _session(tmp_path)
    s.execute_script("track add Extra orchestra violin")
    s.execute_script("note add Extra 1.1 G4 1/2 90")
    r = s.execute_script("run")[0]
    assert r.ok
    assert "Extra" in s._stem_state["stems"]


def test_remix_rerenders_stems_after_edit(tmp_path):
    s, _ = _session(tmp_path)
    s.execute_script("run")
    s.execute_script(f"note add {VIOLIN} 1.3 C5 1/8 80")
    assert s._stem_state is None
    assert s.execute_script("remix")[0].ok
    assert s.midi_path.name == "arrangement_edit_1.mid"


# ───────────────────────────── 自動存檔 ─────────────────────────────
def test_autosave_keeps_20_and_restore(tmp_path):
    s, proj = _session(tmp_path)
    s.execute_script(f"note add {VIOLIN} 1.2 C5 1/8 80\nsection add 副歌 90")
    names = []
    for _ in range(25):
        d = s.autosave()
        names.append(d.name)
    assert len(set(names)) == 25
    kept = [p.name for p in s.list_autosaves()]
    assert len(kept) == 20 and kept == names[-20:]
    assert (s.autosave_dir / kept[-1] / "recipe.json").is_file()
    assert (s.autosave_dir / kept[-1] / "arrangement_edit.mid").is_file()
    expect = _all_notes(s)
    expect_sections = s.sections

    # 當機模擬：全新 session、沒載入任何專案，直接還原
    s2 = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    r = s2.execute_script("autosave restore latest")[0]
    assert r.ok
    assert _all_notes(s2) == expect and s2.sections == expect_sections
    s2.execute_script("save")
    assert s2.midi_path.parent == proj and s2.midi_path.name.startswith("arrangement_edit_")
    assert EditModel.from_midi(s2.midi_path).content_hash() == s.edit_model.content_hash()
    assert s2.execute_script("run")[0].ok

    # 已打開專案時還原可 undo
    s3 = ConsoleSession(workspace_dir=tmp_path / "ws3", host_kind="fake")
    s3.execute_script(f'load "{proj}"')
    base = _all_notes(s3)
    shutil.copytree(s.autosave_dir, s3.autosave_dir)
    s3.execute_script("autosave restore latest")
    assert _all_notes(s3) == expect
    s3.execute_script("undo")
    assert _all_notes(s3) == base


def test_run_creates_autosave_and_original_midi_untouched(tmp_path):
    s, proj = _session(tmp_path)
    h0 = _sha1(proj / "arrangement.mid")
    s.execute_script(f"note add {VIOLIN} 1.3 C5 1/8 80\nrun\nsave\nundo\nrun")
    assert len(s.list_autosaves()) == 2
    assert _sha1(proj / "arrangement.mid") == h0
    saved = json.loads((proj / "recipe_edit_1.json").read_text(encoding="utf-8"))
    assert saved["midi"]["filename"] == "arrangement_edit_1.mid"
    # 載入存好的 recipe 會自動使用編輯後的 MIDI
    s4 = ConsoleSession(workspace_dir=tmp_path / "ws4", host_kind="fake")
    s4.execute_script(f'load "{proj / "recipe_edit_1.json"}"')
    assert s4.midi_path.name == "arrangement_edit_1.mid"
    assert any(n.pitch == 72 for n in s4.notes(VIOLIN))


# ───────────────────────────── 終端機補全／面板 ─────────────────────────────
def test_terminal_tables_cover_new_verbs(tmp_path):
    s, _ = _session(tmp_path)
    ctx = TermContext.from_recipe(s.recipe)
    verbs = known_verbs()
    for v in ("note", "quantize", "chord", "section", "tempo", "timesig", "loop", "track", "scale", "save", "autosave"):
        assert v in verbs
    assert complete("no", ctx).candidates == ["note"]
    assert "add" in complete("note ", ctx).candidates and "copy" in complete("note ", ctx).candidates
    assert VIOLIN in complete("note add ", ctx).candidates
    assert complete("tempo s", ctx).candidates == ["set"]
    assert "1/16" in complete(f"quantize {VIOLIN} ", ctx).candidates
    assert "maj7" in complete(f"chord {VIOLIN} 1.1 C4 ", ctx).candidates
    assert "dorian" in complete("scale C ", ctx).candidates
    assert "restore" in complete("autosave ", ctx).candidates
    assert complete("section move ", ctx).candidates  # 段落名稱
    tpl = [t for t, _ in PALETTE]
    for head in ("note add", "note del", "note move", "note len", "note vel", "note copy", "quantize", "chord", "section add",
                 "section move", "section rename", "section del", "tempo set", "tempo del", "timesig set", "loop", "track add",
                 "track del", "track rename", "track group", "scale", "autosave restore"):
        assert any(t.startswith(head) for t in tpl), head
    assert all(d for _, d in PALETTE)


def test_schema_ui_optional_and_backward_compatible(tmp_path):
    from eunomos.recipe.validator import validate_recipe_v1

    s, proj = _session(tmp_path)
    rec = json.loads((proj / "recipe.json").read_text(encoding="utf-8"))
    assert "ui" not in rec
    validate_recipe_v1(rec)
    rec["ui"] = {"loop": {"start_bar": 1, "end_bar": 4}, "scale": None}
    validate_recipe_v1(rec)
    rec["ui"] = {"loop": {"start_bar": 0, "end_bar": 4}}
    with pytest.raises(Exception):
        validate_recipe_v1(rec)
