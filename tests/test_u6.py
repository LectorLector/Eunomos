"""U6：錄音對齊與延遲補償、循環錄音、多次錄音拼接、MIDI 錄音、試彈、循環播放。"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from eunomos.console import ConsoleSession
from eunomos.engine import audio_clips as ac
from eunomos.engine.midi_in import pair_notes
from eunomos.engine.recorder import LiveVoices, Recorder
from eunomos.gui.realtime_mixer import NullAudioBackend, RealtimeMixerEngine
from eunomos.gui.record_controller import RecordController

SR = 48000


@pytest.fixture
def sess(tmp_path):
    s = ConsoleSession(workspace_dir=tmp_path / "ws")
    s.execute_script(f'new song rock "{tmp_path}"\naudio add V\nrec arm V')
    return s


def _simulate(rec, start, seconds, in_lat, out_lat, loop=None, drift=0.0, jitter=0.0, hits=()):
    """模擬音效卡：使用者聽到時間軸 u 時剛好在 hits 的位置出聲，輸入晚 in_lat 秒到。回傳錄到的事件（樣本展開位置）。"""
    rng = np.random.default_rng(0)
    t0, blk = 100.0, 512
    for i in range(int(seconds * SR / blk)):
        rec.on_out(t0 + i * blk / SR + out_lat + rng.uniform(-jitter, jitter), start + i * blk, blk)
    in_sr = SR * (1 + drift)
    n = int((seconds + 0.2) * in_sr)
    x = np.zeros(n, dtype=np.float32)
    for u in hits:  # 聽到 u 的時刻出聲；輸入串流與播放同時開始
        i = int(round(((u - start) / SR + out_lat) * in_sr))
        x[i : i + 20] = 0.8
    for i in range(0, n - blk, blk):
        rec.on_in(t0 + i / in_sr + rng.uniform(-jitter, jitter), x[None, i : i + blk].copy())


def test_latency_compensation_and_clock_drift():
    r = Recorder(SR, SR)
    hits = [SR + int(SR * k) for k in (0.5, 10, 25)]
    _simulate(r, SR, 30, 0.0, 0.12, drift=8e-5, jitter=0.002, hits=hits)
    x, first = r.audio()
    on = np.flatnonzero(np.diff((x[0] > 0.3).astype(int)) == 1) + 1 + first
    assert len(on) == 3 and np.max(np.abs(on - hits)) < 0.001 * SR  # 誤差小於 1 ms
    late = Recorder(SR, SR, offset_ms=10)
    _simulate(late, SR, 3, 0.0, 0.12, hits=[SR * 2])
    y, f2 = late.audio()
    assert int(np.argmax(y[0] > 0.3)) + f2 == pytest.approx(SR * 2 - 480, abs=3)


def test_loop_record_makes_takes_and_comp(sess):
    s = sess
    r = Recorder(SR, 0, loop=(SR, 3 * SR))
    hits = [int(SR * t) for t in (0.5, 1.5, 3.5, 5.5)]  # 第一輪 0–3 秒，之後每輪 1–3 秒
    _simulate(r, 0, 7, 0.0, 0.05, hits=hits)
    cmds = s.finish_audio_recording(r, "V", "mono")
    s.execute_script("\n".join(cmds))
    takes = s.takes("V")
    assert [(round(t["start"], 2), round(t["length_s"], 2)) for t in takes] == [(0, 3), (1, 2), (1, 2)]
    render = lambda: ac.render_audio_track(s._resolve_track(s.recipe, "V"), s._project_dir(), SR, SR * 4)[0]  # noqa: E731
    on = lambda y: (np.flatnonzero(np.diff((y > 0.3).astype(int)) == 1) + 1) / SR  # noqa: E731
    assert on(render()) == pytest.approx([0.5, 1.5], abs=0.002)  # 主軌：開頭用第一輪、其餘用最後一輪
    assert ac.clip_end(s.audio_clips("V")[-1]) == pytest.approx(3.0, abs=0.01)
    s.execute_script("take use V 1 2s 2.5s")
    assert {c.get("take") for c in s.audio_clips("V")} == {"t1", "t3"}
    s.execute_script("undo\ntake del V 2")
    assert [t["id"] for t in s.takes("V")] == ["t1", "t3"]


def test_comp_crossfade_keeps_level(tmp_path):
    sf.write(tmp_path / "a.wav", np.full((SR * 4, 1), 0.5, np.float32), SR, subtype="FLOAT")
    take = lambda i: {"id": f"t{i}", "file": "a.wav", "start": 0.0, "length_s": 4.0, "src_offset_s": 0.0}  # noqa: E731
    clips: list = []
    ac.comp_take(clips, take(1), 0, 4)
    ac.comp_take(clips, take(2), 1, 2)
    ac.comp_take(clips, take(3), 2, 2.5)
    y = ac.render_audio_track({"clips": clips}, tmp_path, SR, SR * 4)
    assert len(clips) == 4 and np.max(np.abs(y[:, 10:-10] - 0.5)) < 1e-3


def test_midi_pedal_and_record(sess):
    assert pair_notes([(0, 0xB0, 64, 127), (1, 0x90, 60, 90), (2, 0x80, 60, 0), (4, 0xB0, 64, 0), (5, 0x90, 62, 80)], 6) == [(1, 3, 60, 90), (5, 1, 62, 80)]
    s = sess
    r = Recorder(SR, 0)
    _simulate(r, 0, 4, 0.0, 0.08)
    for t, st, v in ((1.0, 0x90, 100), (1.5, 0x80, 0), (2.0, 0x90, 70), (2.25, 0x90, 0)):
        r.on_midi((100.0 + 0.08 + t, st, 38, v))
    drums = next(t["id"] for t in s.recipe["tracks"] if t["instrument_type"] == "sampler")
    s.execute_script("\n".join(s.finish_midi_recording(r, drums)))
    m = s.edit_model
    assert [(round(m.tick_to_seconds(n.start), 2), n.pitch, n.vel) for n in m.notes(drums)] == [(1.0, 38, 100), (2.0, 38, 70)]


def test_controller_records_into_empty_project_with_countin(sess):
    s = sess
    s.execute_script("countin 1\nrec punch 0.5s 1.5s")
    be = NullAudioBackend()
    eng = RealtimeMixerEngine(backend=be)
    made = {}

    class FakeInput:
        overflows = 0

        def __init__(self, sr, cb, device):
            made["cb"] = cb

        def close(self):
            made["closed"] = True

    errors: list[str] = []
    ctl = RecordController(s, eng, s.execute_script, errors.append, audio_input=FakeInput)
    ctl.start()
    assert ctl.active and eng.is_playing
    clock = 50.0
    for i in range(int(4 * SR / 512)):  # 預備拍 2 秒＋錄 2 秒
        be.t_heard = clock + i * 512 / SR
        be.pull_block(512)
        made["cb"](clock + i * 512 / SR, np.full((2, 512), 0.25, np.float32))
    ctl.stop()
    assert made["closed"] and not ctl.active and not eng.is_playing
    (t,) = s.takes("V")
    assert (t["start"], t["length_s"]) == (pytest.approx(0.5, abs=1e-3), pytest.approx(1.0, abs=1e-3))
    s.execute_script("rec arm off")
    with pytest.raises(ValueError, match="備錄"):
        ctl.start()


def test_live_bank_and_voices(sess):
    s = sess
    drums = next(t["id"] for t in s.recipe["tracks"] if t["instrument_type"] == "sampler")
    bank, oneshot = s.live_bank(drums)
    assert oneshot and 36 in bank and np.max(np.abs(bank[36])) > 0.1
    v = LiveVoices({60: np.full((2, SR), 0.5, np.float32)}, SR)
    v.note((0, 0x90, 60, 100))
    out = np.zeros((2, 480), np.float32)
    v.mix(out)
    assert out[0, 0] == pytest.approx(0.5)
    v.note((0, 0x80, 60, 0))
    tail = np.zeros((2, SR // 2), np.float32)
    v.mix(tail)
    assert tail[0, 10] > 0.4 and tail[0, -1] == 0 and not v._v


def test_loop_playback(sess):
    s = sess
    s.execute_script("run")
    eng = RealtimeMixerEngine(backend=NullAudioBackend())
    st = s._stem_state
    eng.load_project_stems(st["stems"], s.recipe, s._reverb_host)
    eng.set_loop(0.5, 1.0)
    eng.play()
    for _ in range(100):
        eng.backend.pull_block(480)
    assert eng.is_playing and eng.playhead == 24000
    eng.set_loop(None)


def test_note_import(sess, tmp_path):
    from eunomos.engine.midi_edit import EditModel

    m = EditModel(96)
    m.add_group("x")
    m.add_note("x", 96, 40, 48, 77)
    m.to_midi(tmp_path / "in.mid")
    drums = next(t["id"] for t in sess.recipe["tracks"] if t["instrument_type"] == "sampler")
    sess.execute_script(f'note import {drums} "{tmp_path / "in.mid"}" at 2.1')
    (n,) = sess.edit_model.notes(drums)
    assert (sess.edit_model.format_position(n.start), n.dur, n.vel) == ("2.2", 240, 77) or n.start == 5 * 480
