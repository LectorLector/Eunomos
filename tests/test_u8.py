"""U8：人聲與混音效果、側鏈、匯流排走線、片段修音／移調／伸縮、逐軌響度。"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from eunomos.console import ConsoleSession
from eunomos.engine import tune, vocalfx
from eunomos.engine.fxchain import render_buses
from eunomos.gui.realtime_mixer import NullAudioBackend, RealtimeMixerEngine

SR = 48000


def _voice(pitches, dur=0.6):
    out = []
    for p in pitches:
        t = np.arange(int(SR * dur)) / SR
        a = 2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t
        out += [sum(np.sin(k * a) / k for k in range(1, 6)) * 0.15 * np.minimum(1, np.minimum(t, dur - t) / 0.03), np.zeros(int(SR * 0.08))]
    return np.tile(np.concatenate(out).astype(np.float32), (2, 1))


@pytest.fixture
def sess(tmp_path):
    s = ConsoleSession(workspace_dir=tmp_path / "ws")
    s.execute_script(f'new song rock "{tmp_path}"')
    rng = np.random.default_rng(1)
    v = _voice([60.3, 62.25, 63.8, 67.4])
    sf.write(tmp_path / "vox.wav", v.T, SR)
    sf.write(tmp_path / "gtr.wav", (rng.standard_normal((SR * 3, 2)) * 0.05).astype(np.float32), SR)
    s.execute_script(f'audio add V\naudio add G\nclip import V "{tmp_path / "vox.wav"}"\nclip import G "{tmp_path / "gtr.wav"}"')
    return s


def _err(s, line, match):
    with pytest.raises(Exception, match=match):
        s.execute_script(line)


def test_effects_do_what_they_say():
    t = np.arange(SR) / SR
    tone = lambda f, g=0.5: np.tile((g * np.sin(2 * np.pi * f * t)).astype(np.float32), (2, 1))  # noqa: E731
    lev = lambda y: 20 * np.log10(np.sqrt(np.mean(y[:, SR // 4 :] ** 2)) + 1e-12)  # noqa: E731
    run = lambda k, x, key=None, **p: vocalfx.process(k, x, SR, {**vocalfx.DEFAULTS[k], **p}, key)  # noqa: E731
    assert lev(run("filter", tone(45), hp_hz=90)) - lev(tone(45)) == pytest.approx(-24, abs=1)
    assert lev(run("deess", tone(9000))) - lev(tone(9000)) < -4
    assert lev(run("deess", tone(500))) == pytest.approx(lev(tone(500)), abs=0.1)
    assert lev(run("gate", tone(440, 0.001))) - lev(tone(440, 0.001)) == pytest.approx(-10, abs=1)
    assert lev(run("gate", tone(440))) == pytest.approx(lev(tone(440)), abs=0.01)
    assert lev(run("duck", tone(1000), tone(300))) - lev(tone(1000)) == pytest.approx(-4, abs=0.2)
    assert lev(run("duck", tone(100), tone(300), low_hz=1500, high_hz=5000)) == pytest.approx(lev(tone(100)), abs=0.1)
    assert np.array_equal(run("duck", tone(1000)), tone(1000))
    assert not np.allclose(run("sat", tone(440), drive_db=12, mix=1.0), tone(440), atol=1e-3)


def test_offline_matches_realtime_with_routing_and_sidechain(sess):
    s = sess
    s.execute_script(
        "bus add Band\nbus add Verb\nbus add All\nfx chain V vocal\nfx add G duck key=V\nfx set G fx1 low_hz=1500 high_hz=5000\n"
        "route G Band\nfx add bus:Band comp\nsend bus:Band Verb -12\nfx add bus:Verb reverb\nfx chain bus:Verb return\nroute bus:Band All\n"
        "auto pt bus:All volume 0 0\nauto pt bus:All volume 2 -6\nauto pt V fx.fx1.hp_hz 0 60\nauto pt V fx.fx1.hp_hz 2 300"
    )
    s.execute_script("run")
    st = s._stem_state
    from eunomos.engine.mixer import mix_stems

    mix, _ = mix_stems(st["stems"], s.recipe, s._reverb_host, SR, st["n_samples"], fx_ctx=s._fx_context())
    eng = RealtimeMixerEngine(backend=NullAudioBackend())
    eng.load_project_stems(st["stems"], s.recipe, s._reverb_host, fx_ctx=s._fx_context())
    out = np.concatenate([eng.render_block_at(i, 48000) for i in range(0, st["n_samples"], 48000)], axis=1)[:, : mix.shape[1]]
    assert np.max(np.abs(out - mix)) < 1e-4
    assert np.max(np.abs(mix)) > 0.01
    # 改參數（含 undo）不必指定軌，即時層自己找出要重算的軌
    s.execute_script("fx set V fx2 threshold_db=-20\nundo\nfx bypass G fx1 on")
    eng.update_recipe_params(s.recipe)
    eng.render_block_at(0, 48000)
    mix, _ = mix_stems(st["stems"], s.recipe, s._reverb_host, SR, st["n_samples"], fx_ctx=s._fx_context())
    assert np.max(np.abs(eng.render_block_at(48000, 48000) - mix[:, 48000:96000])) < 1e-4
    eng._playhead = 60000
    assert eng.peek_levels()["tracks"]["G"][0] > -60  # 改走匯流排的軌，電平表仍然會動


def test_routing_rules(sess):
    s = sess
    s.execute_script("bus add A\nbus add B\nroute bus:A B\nroute G A\nfx add G duck key=V")
    _err(s, "send bus:B A -6", "成環")
    _err(s, "fx add V duck", "key=")
    _err(s, "fx add V duck key=V", "自己")
    s.execute_script("track rename V Lead")
    assert s.fx_slots("G")[0]["key"] == "Lead"
    s.execute_script("bus del A")
    assert "out" not in s._resolve_track(s.recipe, "G")
    s.execute_script("track del Lead\nroute G B\nroute G main")
    assert "key" not in s.fx_slots("G")[0]


def test_routed_dry_goes_through_bus_only():
    x = np.full((2, 100), 0.5, np.float32)
    rec = {"tracks": [], "buses": [{"id": "A", "gain_db": -6.0, "out": "B"}, {"id": "B"}]}
    y = render_buses(rec, [({"id": "t", "out": "A", "mix": {"wet": 0.2}}, x, x, 1.0)], SR)
    assert y[0, 0] == pytest.approx(0.5 * 0.8 * 10 ** (-0.3), rel=1e-5)


def test_clip_tune_pitch_stretch(sess, tmp_path):
    s = sess
    notes = s.execute_script("clip notes V c1")[-1].data["notes"]
    assert [n["pitch"] for n in notes] == pytest.approx([60.3, 62.25, 63.8, 67.4], abs=0.05)
    s.execute_script("clip tune V c1 100 C:major\nclip tuneskip V c1 2")
    clip = s._resolve_track(s.recipe, "V")["clips"][0]
    assert clip["tune"]["scale"] == "C:major" and len(clip["tune"]["skip"]) == 1

    from eunomos.engine import audio_clips as ac

    render = lambda: ac.render_audio_track(s._resolve_track(s.recipe, "V"), s._project_dir(), SR, SR * 6)  # noqa: E731
    got = [n["pitch"] for n in tune.analyse(render(), SR)]
    assert got == pytest.approx([60.0, 62.25, 64.0, 67.0], abs=0.08)
    s.execute_script("clip tune V c1 off\nclip stretch V c1 1.5\nclip pitch V c1 -2")
    clip = s._resolve_track(s.recipe, "V")["clips"][0]
    assert clip["length_s"] == pytest.approx(0.68 * 4 * 1.5) and "tune" not in clip
    got = tune.analyse(render(), SR)
    assert [n["pitch"] for n in got] == pytest.approx([58.3, 60.25, 61.8, 65.4], abs=0.08)
    assert [n["t0"] for n in got] == pytest.approx([0, 1.02, 2.04, 3.06], abs=0.03)
    whole = render()
    s.execute_script("clip split V c1 1.5s")  # 切開後兩段接起來要跟原本一樣
    assert np.max(np.abs(render() - whole)) < 1e-6
    s.execute_script("clip stretch V c1 1\nclip pitch V c1 0")
    assert not {"stretch", "semitones"} & set(s._resolve_track(s.recipe, "V")["clips"][0])
    _err(s, "clip tune V c1 50 C:nope", "音階")
    _err(s, "clip stretch V c1 9", "倍率")


def test_track_loudness_follows_fx(sess):
    s = sess
    summary = lambda: json.loads((s._last_mix_result["version_dir"] / "細節" / "measure_summary.json").read_text(encoding="utf-8"))["tracks"]  # noqa: E731
    s.execute_script("run")
    a = summary()
    assert a["G"]["LUFS"] is not None and a["G"]["est_vs_rest_LU"] is not None
    s.execute_script("fx add G eq\nfx set G fx1 high_gain_db=12\nremix")
    assert summary()["G"]["LUFS"] > a["G"]["LUFS"] + 3  # 舊版這裡會讀到過期的快取
