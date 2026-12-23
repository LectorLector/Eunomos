"""U4 音訊軌：匯入／擺位、trim／split／fade／gain、離線＝即時、undo／重播、FLAC 輸出（全部用合成正弦波）。"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from eunomos.console.executor import replay_history
from eunomos.engine import FakePluginHost, mix_stems
from eunomos.engine.audio_clips import render_audio_track, waveform_peaks
from eunomos.gui import NullAudioBackend, RealtimeMixerEngine
from eunomos.recipe import load_recipe
from tests.test_phase3 import DEMO_RECIPE_PATH, _make_synthetic_stems
from tests.test_u2_core import _session

SR = 48000  # 與迷你專案取樣率一致


def _sine(path: Path, dur_s: float = 2.0, sr: int = SR, freq: float = 440.0, amp: float = 0.5) -> Path:
    t = np.arange(int(sr * dur_s)) / sr
    sf.write(str(path), np.stack([amp * np.sin(2 * np.pi * freq * t)] * 2, axis=1), sr, subtype="FLOAT")
    return path


def _stem(s, tid: str = "Vox") -> np.ndarray:
    tr = next(t for t in s.recipe["tracks"] if t["id"] == tid)
    n = int(s.recipe["project"]["sample_rate"] * 6)
    return render_audio_track(tr, s._project_dir(), int(s.recipe["project"]["sample_rate"]), n)


def _setup(tmp_path: Path, **kw):
    s, proj = _session(tmp_path)
    src = _sine(tmp_path / "take.wav", **kw)
    s.execute_script("audio add Vox")
    s.execute_script(f'clip import Vox "{src}" at 1.0s')
    return s, proj, src


def test_import_places_audio_and_copies_into_project(tmp_path: Path) -> None:
    s, proj, src = _setup(tmp_path)
    assert int(s.recipe["project"]["sample_rate"]) == SR
    (clip,) = s.audio_clips("Vox")
    assert clip["file"] == "audio/take.wav" and (s._project_dir() / "audio" / "take.wav").is_file()
    assert clip["start"] == 1.0 and abs(clip["length_s"] - 2.0) < 1e-9 and s.audio_tracks == ["Vox"]
    x = _stem(s)
    ref = sf.read(str(src), dtype="float32")[0].T
    assert not x[:, : SR - 1].any() and np.array_equal(x[:, SR : 3 * SR], ref) and not x[:, 3 * SR :].any()
    # 小節位置（4/4、預設速度地圖）：2.1 = 第 2 小節第 1 拍，比 1.0 秒晚
    s.execute_script("clip move Vox c1 2.1")
    assert s.audio_clips("Vox")[0]["start"] > 1.0
    pk = waveform_peaks(s._project_dir() / "audio" / "take.wav", 480)
    assert pk.shape == (200, 2) and abs(float(pk[:, 1].max()) - 0.5) < 1e-3 and float(pk[:, 0].min()) < -0.49
    assert waveform_peaks(s._project_dir() / "audio" / "take.wav", 480) is pk  # 快取


def test_trim_split_fade_gain(tmp_path: Path) -> None:
    s, _, src = _setup(tmp_path)
    ref = sf.read(str(src), dtype="float32")[0].T
    s.execute_script("clip trim Vox c1 start 1.5s")  # 切掉前 0.5 秒：來源位移 0.5
    c = s.audio_clips("Vox")[0]
    assert c["start"] == 1.5 and c["src_offset_s"] == 0.5 and abs(c["length_s"] - 1.5) < 1e-9
    x = _stem(s)
    assert np.array_equal(x[:, int(1.5 * SR) : 3 * SR], ref[:, int(0.5 * SR) :])
    s.execute_script("clip trim Vox c1 end 2.5s")
    assert abs(s.audio_clips("Vox")[0]["length_s"] - 1.0) < 1e-9
    r = s.execute_script("clip split Vox c1 2.0s")[0]
    assert r.data["new_clip"] == "c2"
    a, b = s.audio_clips("Vox")
    assert abs(a["length_s"] - 0.5) < 1e-9 and b["start"] == 2.0 and abs(b["src_offset_s"] - 1.0) < 1e-9
    x = _stem(s)
    assert np.array_equal(x[:, int(1.5 * SR) : int(2.5 * SR)], ref[:, int(0.5 * SR) : int(1.5 * SR)])  # 切割不改變聲音
    s.execute_script("clip gain Vox c2 -6\nclip fade Vox c2 in 0.25\nclip fade Vox c2 out 0.25")
    y = _stem(s)
    g = 10 ** (-6 / 20)
    i0, n = 2 * SR, int(0.5 * SR)
    assert np.allclose(y[:, i0 + n // 2], g * ref[:, int(1.0 * SR) + n // 2], atol=1e-6)  # 淡化中段＝只有增益
    assert y[0, i0] == 0.0 and abs(y[0, i0 + SR // 8]) <= g * 0.5 * 0.51  # 淡入從 0 開始、線性上升
    assert abs(y[0, i0 + n - 1]) < 0.01 * g  # 淡出收尾趨近 0
    with pytest.raises(Exception):
        s.execute_script("clip fade Vox c2 in 0.9")  # 淡入＋淡出超過片段長度
    with pytest.raises(Exception):
        s.execute_script("clip trim Vox c2 end 99s")  # 超出來源檔
    s.execute_script("clip del Vox c1")
    assert [c["id"] for c in s.audio_clips("Vox")] == ["c2"]


def test_undo_replay_callbacks_and_resample(tmp_path: Path) -> None:
    s, _ = _session(tmp_path)
    seen: list[str] = []
    s.on_edit_changed.append(lambda kind, raw: seen.append(kind))
    src = _sine(tmp_path / "take44.wav", dur_s=1.0, sr=44100)  # 取樣率不同 → 重新取樣
    script = ["audio add Vox", f'clip import Vox "{src}" at 0.5s', "clip split Vox c1 1.0s", "clip gain Vox c2 -3", "clip fade Vox c1 in 0.1"]
    snaps = [copy.deepcopy(s.recipe)]
    for line in script:
        assert s.execute_script(line)[0].ok
        snaps.append(copy.deepcopy(s.recipe))
    assert seen == ["audio", "clip", "clip", "clip", "clip"]
    assert len(_stem(s)[0]) == SR * 6 and abs(float(np.abs(_stem(s)).max()) - 0.5) < 0.02
    assert replay_history(s.initial_recipe, s.history, tmp_path / "replay_ws") == s.recipe
    for prev in reversed(snaps[:-1]):
        s.execute_script("undo")
        assert s.recipe == prev
    assert seen[-1] == "undo" and s.audio_tracks == []
    for bad in ("clip import Nope x.wav", "clip move Vox c9 1s", "audio add Piano"):
        with pytest.raises(Exception):
            s.execute_script(bad)


def test_audio_track_offline_equals_realtime_with_fx_and_session_stems(tmp_path: Path) -> None:
    s, _, _ = _setup(tmp_path)
    s.execute_script("fx add Vox eq\nfx add Vox comp\nfx set Vox 2 threshold_db=-30 ratio=4\nfx set Vox 1 mid_gain_db=5\nmute Violin_Lead_Long off\nauto pt Vox pan 0 -0.5")
    recipe = s.recipe
    sr = int(recipe["project"]["sample_rate"])
    stems = _make_synthetic_stems(recipe, sr=sr, dur_s=4.0)
    stems["Vox"] = render_audio_track(next(t for t in recipe["tracks"] if t["id"] == "Vox"), s._project_dir(), sr, 4 * sr)
    host = FakePluginHost()
    plain = copy.deepcopy(recipe)
    plain["tracks"] = [t for t in plain["tracks"] if t["id"] != "Vox"]
    offline, _ = mix_stems(stems, recipe, host, sr, 4 * sr)
    assert float(np.max(np.abs(offline - mix_stems(stems, plain, host, sr, 4 * sr)[0]))) > 1e-3  # 音訊軌確實進了混音

    backend = NullAudioBackend()
    eng = RealtimeMixerEngine(sample_rate=sr, block_size=512, backend=backend)
    eng.load_project_stems(stems, recipe, host)
    eng.play()
    for _ in range(-(-4 * sr // 512)):
        backend.pull_block(512)
    rt = backend.get_collected_audio()[:, : 4 * sr]
    assert float(np.max(np.abs(rt.astype(np.float64) - offline.astype(np.float64)))) <= 1e-4

    # 片段改動 → 重算該軌：即時層仍與離線一致
    s.execute_script("clip gain Vox c1 -9")
    new_stem = render_audio_track(next(t for t in s.recipe["tracks"] if t["id"] == "Vox"), s._project_dir(), sr, 4 * sr)
    assert eng.update_track_stem(s.recipe, "Vox", new_stem) and not eng.update_track_stem(s.recipe, "Nope", new_stem)
    stems["Vox"] = new_stem
    off2, _ = mix_stems(stems, s.recipe, host, sr, 4 * sr)
    eng.render_block_at(2 * sr, 512)
    blk = eng.render_block_at(2 * sr, 512)
    assert float(np.max(np.abs(blk.astype(np.float64) - off2[:, 2 * sr : 2 * sr + 512]))) <= 1e-4


def test_export_flac_24bit_and_license_gate(tmp_path: Path) -> None:
    s, _, _ = _setup(tmp_path)
    r = s.execute_script("export flac")[0]
    p = Path(r.data["flac_path"])
    info = sf.info(str(p))
    assert info.format == "FLAC" and info.subtype == "PCM_24" and info.samplerate == SR and info.channels == 2
    assert info.frames > 0 and abs(info.duration - sf.info(str(next(Path(r.data["version_dir"]).glob("*.flac")))).duration) < 1e-9
    assert float(np.abs(sf.read(str(p))[0]).max()) > 0.01  # 音訊軌有進母帶
    s.execute_script("fx add Vox MyUnlistedEQ")
    with pytest.raises(Exception, match="MyUnlistedEQ"):
        s.execute_script("export flac")
