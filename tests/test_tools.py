"""補齊的 DAW 工具：音符工具、控制器、整段小節、軌道工具、合成器、效果、MIDI 檔、輸出格式。"""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from eunomos.console.executor import ConsoleExecutionError
from eunomos.engine import controls
from eunomos.engine.fxchain import FX_DEFAULTS, apply_fx_chain
from eunomos.engine.midi_edit import EditModel
from eunomos.engine.midi_io import held_by_pedal, load_midi
from eunomos.engine.synth import PRESETS, render_synth
from tests.test_u2_core import _session

SR = 48000


@pytest.fixture
def s(tmp_path: Path):
    session, _ = _session(tmp_path)
    session.execute_script("track add T other piano")
    for i, p in enumerate(("C4", "E4", "G4", "B4")):
        session.execute_script(f"note add T 1.{i + 1} {p} 1/2 80")
    return session


def _notes(s, track="T"):
    m = s.edit_model
    return [(n.start / m.tpb, n.dur / m.tpb, n.pitch, n.vel) for n in m.notes(track)]


def _do(s, line):
    return s.execute_script(line)[-1]


def test_note_tools(s) -> None:
    before = _notes(s)
    _do(s, "note legato T all")
    assert [d for _, d, *_ in _notes(s)][:3] == [1, 1, 1]
    _do(s, "undo")
    assert _notes(s) == before
    _do(s, "note swing T all 1/4 66")
    assert [round(t, 2) for t, *_ in _notes(s)] == [0, 1.32, 2, 3.32]
    _do(s, "undo")
    _do(s, "note ramp T all 40 100")
    assert [v for *_, v in _notes(s)] == [40, 60, 80, 100]
    _do(s, "note reverse T all")
    assert [p for _, _, p, _ in _notes(s)] == [71, 67, 64, 60]
    _do(s, "note invert T all")
    assert [p for _, _, p, _ in _notes(s)] == [60, 64, 67, 71]
    _do(s, "note stretch T all 2")
    assert [t for t, *_ in _notes(s)][:3] == [0.5 - 0.5, 2, 4] or _notes(s)[1][0] - _notes(s)[0][0] == 2


def test_arp_strum_split_join_snap(s) -> None:
    _do(s, "chord T 3.1 C4 maj 2")
    ids = [n.id for n in s.edit_model.notes("T") if n.start >= s.edit_model.bar_to_tick(3)]
    _do(s, f"note strum T ids {','.join(map(str, ids))} 50")
    late = [n.start - s.edit_model.bar_to_tick(3) for n in s.edit_model.notes("T") if n.id in ids]
    assert late[0] == 0 and late[0] < late[1] < late[2]
    _do(s, "undo")
    res = _do(s, "note arp T range 3.1-4.1 1/8 updown")
    assert [s.edit_model.get("T", i).pitch for i in res.data["ids"]][:4] == [60, 64, 67, 64]
    cut = _do(s, f"note split T ids {res.data['ids'][0]} 3.1.120")
    assert len(cut.data["ids"]) == 2
    assert len(_do(s, f"note join T ids {','.join(map(str, cut.data['ids']))}").data["ids"]) == 1
    _do(s, "note add T 5.1 C#4 1")
    assert _do(s, "note snap T all C major").data["count"] == 1
    with pytest.raises(ConsoleExecutionError):
        _do(s, "note split T all 9.1")


def test_controllers_survive_save_and_reach_playback(s, tmp_path: Path) -> None:
    _do(s, "ctrl line T expr 1.1 20 2.1 120")
    _do(s, "ctrl set T pedal 1.1 127")
    _do(s, "ctrl set T bend 1.2 -4096")
    pts = s.control_points("T", "expr")
    assert pts[0][1] == 20 and pts[-1][1] == 120 and len(pts) > 20
    path = tmp_path / "x.mid"
    s.edit_model.to_midi(path)
    tracks, *_ = load_midi(path)
    kinds = {c[1] for c in tracks["T"]["ctrl"]}
    assert kinds == {11, 64, "bend"}
    again = EditModel.from_midi(path, {"T": ["T"]})
    assert controls.points(again, "T", 11) == pts
    _do(s, "ctrl clear T expr")
    assert s.control_points("T", "expr") == []
    with pytest.raises(ConsoleExecutionError):
        _do(s, "ctrl set T expr 1.1 200")


def test_pedal_holds_notes() -> None:
    n = [(0.0, 0.5, 60, 80, 0, 0.0, 0.5), (3.0, 3.2, 60, 80, 0, 3.0, 3.2)]
    assert held_by_pedal(n, [(0.1, 64, 127), (2.0, 64, 0)])[0][1] == 2.0
    assert held_by_pedal(n, [(0.1, 64, 127), (9.0, 64, 0)])[0][1] == 3.0


def test_bars(s) -> None:
    s.execute_script("tempo set 2.1 90\nnote add T 2.1 A4 1")
    m = s.edit_model
    one = m.bar_length_ticks(1) / m.tpb
    other = len(s.edit_model.notes(next(k for k in m.keys() if k != "T")))
    _do(s, "bars insert 2 2")
    assert _notes(s)[-1][0] == one * 3
    assert s.edit_model.format_position([t for t, b in s.edit_model.tempo_events() if round(b) == 90][-1]).startswith("4.1")
    _do(s, "bars del 2-3")
    assert _notes(s)[-1][0] == one and len(s.edit_model.notes(next(k for k in m.keys() if k != "T"))) == other
    n = len(_notes(s))
    _do(s, "bars repeat 1-1 2")
    assert len(_notes(s)) == n + 8
    _do(s, "bars copy 1-1 to 9 over")
    assert any(t == one * 8 for t, *_ in _notes(s))


def test_track_tools(s) -> None:
    _do(s, "ctrl set T expr 1.1 50")
    _do(s, "track dup T")
    assert _notes(s, "T_2") == _notes(s) and s.control_points("T_2", "expr") == s.control_points("T", "expr")
    _do(s, "note del T_2 1")
    assert len(_notes(s)) == 4 and len(_notes(s, "T_2")) == 3
    order = [t["id"] for t in s.recipe["tracks"]]
    _do(s, "track up T_2")
    assert [t["id"] for t in s.recipe["tracks"]].index("T_2") == order.index("T_2") - 1
    _do(s, "track color T 7a9e8c")
    assert next(t for t in s.recipe["tracks"] if t["id"] == "T")["color"] == "#7a9e8c"


def test_synth_track_and_presets(s) -> None:
    _do(s, "synth T soft_pad cutoff=900 wave1=square")
    tr = next(t for t in s.recipe["tracks"] if t["id"] == "T")
    assert tr["instrument_type"] == "synth" and tr["synth"]["cutoff"] == 900 and "sound" not in tr
    with pytest.raises(ConsoleExecutionError):
        _do(s, "synth T cutoff=1")
    state = s._ensure_stems()
    assert np.abs(state["stems"]["T"]).max() > 0.005
    _do(s, "track sound T piano")
    assert "synth" not in next(t for t in s.recipe["tracks"] if t["id"] == "T")
    for name, cfg in PRESETS.items():
        y = render_synth(cfg, [(0.0, 0.8, 57, 90), (0.4, 1.0, 64, 90)], SR, 2.0)
        peak = float(np.abs(y).max())
        assert np.isfinite(y).all() and 0.01 < peak < 1.0, (name, peak)


def test_synth_is_in_tune_and_bends() -> None:
    cfg = {"wave1": "saw", "mix": 0, "detune": 0, "cutoff": 18000}

    def pitch(**kw):
        y = render_synth(cfg, [(0.0, 1.0, 69, 100)], SR, 1.0, **kw)[0][SR // 4: SR // 4 + 32768]
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 18))
        return np.argmax(spec) * SR / (1 << 18)

    assert abs(pitch() - 440) < 0.5
    assert abs(pitch(ctrl=[(0.0, "bend", 4096)]) - 440 * 2 ** (1 / 12)) < 0.6


def test_every_effect_runs_and_changes_sound() -> None:
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((2, SR)) * 0.2).astype(np.float32)
    push = {"peq": {"a_gain_db": 9.0}, "shift": {"semitones": 5.0}, "limit": {"threshold_db": -20.0}, "width": {"width": 0.0}}
    for kind in ("tremolo", "autopan", "width", "chorus", "flanger", "phaser", "drive", "crush", "shift", "limit", "peq", "ladder"):
        y = apply_fx_chain(x, [{"id": "fx1", "kind": kind, "params": {**FX_DEFAULTS[kind], **push.get(kind, {})}}], SR)
        assert y.shape == x.shape and np.isfinite(y).all(), kind
        assert np.abs(y - x).max() > 0.001, kind
    mono = apply_fx_chain(x, [{"id": "a", "kind": "width", "params": {"width": 0.0}}], SR)
    assert np.allclose(mono[0], mono[1])
    flat = apply_fx_chain(x, [{"id": "a", "kind": "peq", "params": {}}], SR)
    assert np.abs(flat - x).max() < 1e-3  # 沒有調整的等化器不改變聲音
    lane = {"fx.a.a_gain_db": [{"t": 0.0, "v": 0.0}, {"t": 1.0, "v": 12.0}]}
    y = apply_fx_chain(x, [{"id": "a", "kind": "peq", "params": {}}], SR, lane)
    assert np.abs(y[:, -SR // 4:]).std() > np.abs(x[:, -SR // 4:]).std()


def test_own_effect_chain(s) -> None:
    s.execute_script("fx add T chorus\nfx add T peq\nfx set T 2 a_gain_db=3\nfx store T 我的鏈\nfx add T limit")
    _do(s, "track dup T")
    s.execute_script("track add U other piano\nfx chain U 我的鏈")
    slots = s.fx_slots("U")
    assert [x["kind"] for x in slots] == ["chorus", "peq"] and slots[1]["params"]["a_gain_db"] == 3
    _do(s, "fx forget 我的鏈")
    with pytest.raises(ConsoleExecutionError):
        _do(s, "fx chain U 我的鏈")


def _tone(path: Path, seconds: float = 2.0) -> Path:
    t = np.arange(int(SR * seconds)) / SR
    sf.write(str(path), np.stack([0.25 * np.sin(2 * np.pi * 330 * t) * t / seconds] * 2, 1), SR, subtype="FLOAT")
    return path


def test_clip_tools(s, tmp_path: Path) -> None:
    src = _tone(tmp_path / "a.wav")
    s.execute_script(f'audio add V\nclip import V "{src}" at 0s\nclip loop V c1 2')
    assert [c["start"] for c in s.audio_clips("V")] == [0.0, 2.0, 4.0]
    _do(s, "clip normalize V c1 -6")
    assert abs(s.audio_clips("V")[0]["gain_db"] - 6.04) < 0.2
    _do(s, "clip reverse V c1")
    from eunomos.engine.audio_clips import render_audio_track

    tr = next(t for t in s.recipe["tracks"] if t["id"] == "V")
    y = np.abs(render_audio_track(tr, s._project_dir(), SR, 2 * SR)[0])
    assert y[: SR // 4].max() > 3 * y[-SR // 4:].max()
    s.execute_script("clip split V c2 3s\nclip xfade V c2 0.1")
    c = {x["id"]: x for x in s.audio_clips("V")}
    assert abs(c["c2"]["fade_out_s"] - 0.1) < 1e-6 and abs(c["c4"]["start"] - 2.9) < 1e-6


def test_bounce(s) -> None:
    res = _do(s, "track bounce T")
    new = next(t for t in s.recipe["tracks"] if t["id"] == res.data["track"])
    assert new["kind"] == "audio" and next(t for t in s.recipe["tracks"] if t["id"] == "T")["mix"]["mute"]
    stems = s._ensure_stems()["stems"]
    a, b = stems["T"], stems[new["id"]]
    assert np.allclose(a, b[:, : a.shape[1]], atol=2e-5)


def test_open_and_add_midi_file(s, tmp_path: Path) -> None:
    mid = mido.MidiFile(type=0, ticks_per_beat=96)
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=600000), mido.MetaMessage("time_signature", numerator=3, denominator=4),
                         mido.Message("program_change", channel=0, program=43), mido.Message("control_change", channel=0, control=11, value=90)])
    for ch, p in ((0, 40), (9, 36), (1, 72)):
        tr += [mido.Message("note_on", channel=ch, note=p, velocity=80), mido.Message("note_off", channel=ch, note=p, time=96)]
    mid.tracks.append(tr)
    path = tmp_path / "別人的歌.mid"
    mid.save(str(path))
    n = len(s.recipe["tracks"])
    added = _do(s, f'midi add "{path}" at 2.1').data["tracks"]
    assert len(added) == 3 and len(s.recipe["tracks"]) == n + 3
    _do(s, f'midi open "{path}"')
    assert s.recipe["project"]["name"] == "別人的歌" and len(s.recipe["tracks"]) == 3
    m = s.edit_model
    assert round(m.tempo_events()[0][1]) == 100 and m.timesig_events()[0][1:] == (3, 4)
    assert {t["sound"] for t in s.recipe["tracks"]} >= {"drums", "piano"}
    first = s.recipe["tracks"][0]["id"]
    assert s.control_points(first, "expr") == [(0, 90)]


def test_tempo_ramp_and_exports(s) -> None:
    _do(s, "tempo ramp 1.1 100 3.1 60")
    ev = [b for _, b in s.edit_model.tempo_events()]
    assert round(ev[0]) == 100 and round(ev[-1]) == 60 and all(a >= b for a, b in zip(ev, ev[1:])) and len(ev) > 8
    _do(s, "undo")
    p = _do(s, "export wav 1-1 16 44100").data["wav_path"]
    info = sf.info(p)
    m = s.edit_model
    assert info.samplerate == 44100 and info.subtype == "PCM_16"
    assert abs(info.duration - m.tick_to_seconds(m.bar_to_tick(2))) < 0.01
    assert sf.info(_do(s, "export flac 16").data["flac_path"]).subtype == "PCM_16"


def test_limiter_gain_has_no_steps():
    """限制器一格一格壓音量會變成爆音，增益必須是平滑的。"""
    import numpy as np
    from eunomos.engine.measure import true_peak_db
    from eunomos.engine.tp_limiter import apply_tp_ceiling_mode
    sr = 48000
    t = np.arange(4 * sr) / sr
    x = 0.4 * np.sin(2 * np.pi * 110 * t)
    n = np.arange(int(0.2 * sr)) / sr
    for k in range(12):
        a = int((0.3 + 0.3 * k) * sr)
        x[a : a + len(n)] += 2.5 * np.sin(2 * np.pi * 220 * n) * np.exp(-8 * n)
    y, info = apply_tp_ceiling_mode(np.stack([x, x]), sr, ceiling_dbtp=-1.5)
    assert info["min_gain_dB"] < -6 and true_peak_db(y) <= -1.49
    m = y.shape[1] - sr
    big = np.abs(x[:m]) > 0.05
    gain = np.interp(np.arange(m), np.flatnonzero(big), y[0, :m][big] / x[:m][big])
    assert np.abs(np.diff(gain)).max() < 0.01
