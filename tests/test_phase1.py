"""Phase 1 無頭引擎驗收門測試（G1.1–G1.6）。"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from eunomos.engine import (
    FakePluginHost,
    TempoMap,
    apply_linear_gain_master,
    apply_ms_widen,
    build_midi_events,
    check_dropouts,
    check_pitch_range,
    corr,
    ebur128,
    load_midi,
    measure_sections,
    mix_stems,
    mono_loss_db,
    render_stems_cached,
    run_full_pipeline,
    run_mix_and_master,
    split_long,
    stage_ascii_path,
    true_peak_db,
)
from eunomos.engine.tp_limiter import apply_tp_ceiling_mode
from eunomos.recipe import load_recipe
from tests.test_phase3 import as_plugin

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_RECIPE_PATH = REPO_ROOT / "fixtures" / "demo.recipe.json"


def _make_mini_midi(dst: Path) -> Path:
    """產生涵蓋全部 10 軌的精簡 4/4 測試 MIDI（約 10 秒）。"""
    mid = mido.MidiFile(ticks_per_beat=480)
    t_tempo = mido.MidiTrack()
    t_tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM
    mid.tracks.append(t_tempo)

    def _add_track(name: str, notes: list[tuple[int, int, int, int]], with_cc1: bool = False) -> None:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        evs: list[tuple[int, mido.Message]] = []
        if with_cc1:
            evs.append((0, mido.Message("control_change", control=1, value=90, time=0)))
            evs.append((960, mido.Message("control_change", control=1, value=110, time=0)))
        for start, dur, pitch, vel in notes:
            evs.append((start, mido.Message("note_on", note=pitch, velocity=vel, time=0)))
            evs.append((start + dur, mido.Message("note_off", note=pitch, velocity=0, time=0)))
        evs.sort(key=lambda x: x[0])
        prev = 0
        for tk, msg in evs:
            msg.time = tk - prev
            prev = tk
            tr.append(msg)
        mid.tracks.append(tr)

    _add_track("Piano_RH_Main", [(0, 480, 72, 95), (960, 480, 76, 100)])
    _add_track("Piano_LH_Main", [(0, 960, 48, 85), (960, 960, 55, 90)])
    _add_track("Chime_Celesta", [(480, 480, 84, 80)])
    _add_track("Strings_Pizz", [(0, 240, 48, 70), (480, 240, 67, 75)])
    _add_track("Strings_Spiccato", [(0, 240, 50, 85), (240, 240, 56, 85), (480, 240, 64, 90)])
    _add_track("Strings_Tremolo", [(0, 960, 48, 80), (0, 960, 55, 80), (0, 960, 62, 80), (0, 960, 69, 80)], with_cc1=True)
    _add_track("Violin_Lead_Long", [(480, 960, 76, 100)], with_cc1=True)
    _add_track("Strings_Pad_Long", [(0, 1440, 48, 85), (0, 1440, 55, 85), (0, 1440, 64, 85)], with_cc1=True)
    _add_track("Horn_Epic", [(0, 960, 60, 95)], with_cc1=True)
    _add_track("Timpani_Pulse", [(0, 240, 48, 127), (480, 240, 48, 90)])
    _add_track("Flute_Echo", [(480, 960, 79, 90)], with_cc1=True)

    mid.save(str(dst))
    return dst


def test_g1_1_split_long_transpose_end_reset_and_range() -> None:
    """G1.1：split_long（>12s 切 10s 重疊 1.5s 奇偶交替）、定音鼓 +12、曲末 CC64=0 與彎音歸零、音域檢查。"""
    long_note = (0.0, 20.0, 60, 90, 1, 1.0, 40.0)
    short_note = (21.0, 22.0, 62, 80, 12, 1.0, 2.0)
    even_lane, odd_lane = split_long([long_note, short_note], max_len_s=12.0, chunk_s=10.0, overlap_s=1.5)
    # 0..10 (even), 8.5..18.5 (odd), 17.0..20.0 (even) + short_note (even)
    assert len(even_lane) == 3
    assert len(odd_lane) == 1
    assert even_lane[0][0] == pytest.approx(0.0) and even_lane[0][1] == pytest.approx(10.0)
    assert odd_lane[0][0] == pytest.approx(8.5) and odd_lane[0][1] == pytest.approx(18.5)
    assert even_lane[1][0] == pytest.approx(17.0) and even_lane[1][1] == pytest.approx(20.0)

    ev = build_midi_events([(1.0, 2.0, 48, 100, 1, 1.0, 2.0)], transpose=12, end_time_s=3.0)
    note_ons = [b for b, _ in ev if (b[0] & 0xF0) == 0x90]
    assert note_ons[0][1] == 60  # 48 + 12
    assert any(b == bytes([0xB0, 64, 0]) and t == pytest.approx(3.0) for b, t in ev)
    assert any(b == bytes([0xE0, 0x00, 0x40]) and t == pytest.approx(3.0) for b, t in ev)

    violations = check_pitch_range([(0.0, 1.0, 30, 80, 1, 1.0, 2.0)], (36, 76))
    assert len(violations) == 1 and violations[0]["pitch"] == 30


def test_g1_1_measure_ebur128_mono_loss_ms_guard_tp_limiter_and_dropouts(tmp_path: Path) -> None:
    """G1.1：ebur128、立體聲相關、轉單聲道損失、M/S 防護、獨立 tp_limiter 模式與掉音掃描。"""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # 同相訊號：corr ≈ 1.0, mono_loss ≈ 0 dB
    same = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 440 * t)])
    assert corr(same) == pytest.approx(1.0, abs=0.01)
    assert mono_loss_db(same) == pytest.approx(0.0, abs=0.05)

    # 反相訊號：corr ≈ -1.0，M/S 防護應拒絕套用
    opp = np.stack([same[0], -same[0]])
    y_ms, info_ms = apply_ms_widen(opp, side_db=3.0, min_corr=0.5)
    assert info_ms["applied"] is False
    assert np.array_equal(y_ms, opp)

    # FFmpeg ebur128
    wav_p = tmp_path / "probe.wav"
    sf.write(str(wav_p), same.T, sr, subtype="PCM_24")
    eb = ebur128(wav_p)
    assert eb["I_LUFS"] < 0.0 and eb["TP_dBTP"] < 0.0

    # 獨立 tp_limiter 模式（預設關，僅明確指定時啟用）
    hot = same * 4.0  # > +1 dBFS
    lim_y, lim_info = apply_tp_ceiling_mode(hot, sr=sr, ceiling_dbtp=-1.5)
    assert true_peak_db(lim_y) <= -1.49
    assert lim_info["mode"] == "tp_limiter"

    # 掉音掃描：第 1 音有聲、第 2 音靜音應抓出 1 個掉音
    stem = np.zeros((2, sr * 2), dtype=np.float64)
    stem[:, : int(0.5 * sr)] = 0.2 * np.sin(2 * np.pi * 440 * t[: int(0.5 * sr)])
    rep = check_dropouts(
        {"partA": [(0.0, 0.4, 60, 90, 1, 1.0, 1.0), (1.0, 1.4, 64, 90, 2, 1.0, 1.0)]},
        {"partA": stem},
        sr=sr,
    )
    assert rep["checked_notes"] == 2
    assert rep["dropout_count"] == 1
    assert rep["dropouts"][0]["pitch"] == 64


def test_g1_3_linear_master_is_exact_scalar_multiple() -> None:
    """G1.3：證明線性母帶模式輸出精確等於 輸入 × 單一常數（零壓縮、零限制、零響度鎖定）。"""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # 故意製造高動態訊號（前段極輕、後段極響），確認線性模式完全保持原始動態比例
    env = np.where(t < 1.0, 0.05, 0.90)
    x = np.stack([env * np.sin(2 * np.pi * 330 * t), env * np.sin(2 * np.pi * 440 * t)])

    y, info = apply_linear_gain_master(x, sr=sr, tp_target_dbtp=-1.6, tp_ceiling_dbtp=-1.5, trim_tail=False)
    scalar = info["linear_gain_scalar"]
    diff_db = float(20.0 * np.log10(float(np.max(np.abs(y - x * scalar))) + 1e-15))
    assert diff_db <= -140.0
    assert true_peak_db(y) == pytest.approx(-1.6, abs=0.02)
    assert true_peak_db(y) <= -1.5


def test_g1_4_tempo_map_ritardando_sub_sample_accuracy(tmp_path: Path) -> None:
    """G1.4：含漸慢的測試 MIDI，每個音符起點時間與手算值差 < 1 樣本（< 1/48000 s）。"""
    sr = 48000
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="RitTrack", time=0))
    # 拍 0..1: 120 BPM (500000 us/beat) -> 0.500 s
    # 拍 1..2: 100 BPM (600000 us/beat) -> +0.600 s = 1.100 s
    # 拍 2..3:  75 BPM (800000 us/beat) -> +0.800 s = 1.900 s
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=tpb))
    tr.append(mido.MetaMessage("set_tempo", tempo=600000, time=0))
    tr.append(mido.Message("note_on", note=62, velocity=90, time=0))
    tr.append(mido.Message("note_off", note=62, velocity=0, time=tpb))
    tr.append(mido.MetaMessage("set_tempo", tempo=800000, time=0))
    tr.append(mido.Message("note_on", note=64, velocity=90, time=0))
    tr.append(mido.Message("note_off", note=64, velocity=0, time=tpb))
    mid.tracks.append(tr)

    midi_p = tmp_path / "rit.mid"
    mid.save(str(midi_p))

    tracks, _, _ = load_midi(midi_p)
    notes = tracks["RitTrack"]["notes"]
    expected_starts = [0.0, 0.5, 1.1]
    expected_ends = [0.5, 1.1, 1.9]
    one_sample = 1.0 / sr
    for nt, exp_s, exp_e in zip(notes, expected_starts, expected_ends):
        assert abs(nt[0] - exp_s) < one_sample
        assert abs(nt[1] - exp_e) < one_sample


def test_g1_5_subprocess_worker_crash_isolation(tmp_path: Path) -> None:
    """G1.5：單一 worker 故意崩潰（os._exit）時，主程式回報該軌失敗、其他軌照常完成。"""
    recipe = load_recipe(DEMO_RECIPE_PATH)
    as_plugin(recipe, "Flute_Echo", "my_flute")
    midi_p = _make_mini_midi(tmp_path / "crash_test.mid")

    res = render_stems_cached(
        recipe=recipe,
        midi_path=midi_p,
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        host_kind="fake",
        fail_preset_names=["my_flute"],
        max_retries=2,
    )
    failed_names = [r.stem_name for r in res["failed_stems"]]
    assert failed_names == ["Flute_Echo"]
    assert "Flute_Echo" not in res["stems"]
    # 其餘軌道皆正常完成
    assert "Piano" in res["stems"]
    assert "Violin_Lead_Long" in res["stems"]
    assert "Chime_Celesta" in res["stems"]
    assert len(res["stems"]) == 9


def test_g1_6_stem_cache_invalidation_rules(tmp_path: Path) -> None:
    """G1.6：改 EXTRA_DB 不觸發重渲；改一軌的插件音色只重渲那一軌。"""
    recipe = load_recipe(DEMO_RECIPE_PATH)
    as_plugin(recipe, "Chime_Celesta", "my_bells", state_file="celeste.bin")
    midi_p = _make_mini_midi(tmp_path / "cache_test.mid")
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "celeste.bin").write_bytes(b"CELESTE_PRESET_V1")

    cache_dir = tmp_path / "cache"
    work_dir = tmp_path / "work"

    # 第 1 次：冷快取全渲
    r1 = render_stems_cached(
        recipe=recipe,
        midi_path=midi_p,
        cache_dir=cache_dir,
        work_dir=work_dir,
        presets_dir=presets_dir,
        host_kind="fake",
        max_retries=1,
    )
    assert r1["rendered_count"] > 0
    assert r1["cache_hits"] == 0

    # 第 2 次：修改一軌 EXTRA_DB → 0 次重渲，全部命中快取
    recipe_mix_edit = copy.deepcopy(recipe)
    for tr in recipe_mix_edit["tracks"]:
        if tr["id"] == "Violin_Lead_Long":
            tr["mix"]["extra_db"] = 12.0
    r2 = render_stems_cached(
        recipe=recipe_mix_edit,
        midi_path=midi_p,
        cache_dir=cache_dir,
        work_dir=work_dir,
        presets_dir=presets_dir,
        host_kind="fake",
        max_retries=1,
    )
    assert r2["rendered_count"] == 0
    assert r2["cache_hits"] == r1["rendered_count"]

    # 第 3 次：只修改 celeste.bin 預設檔內容 → 只重渲 Chime_Celesta 那 1 軌
    (presets_dir / "celeste.bin").write_bytes(b"CELESTE_PRESET_V2_MODIFIED")
    r3 = render_stems_cached(
        recipe=recipe_mix_edit,
        midi_path=midi_p,
        cache_dir=cache_dir,
        work_dir=work_dir,
        presets_dir=presets_dir,
        host_kind="fake",
        max_retries=1,
    )
    assert r3["rendered_count"] == 1
    assert r3["cache_hits"] == r1["rendered_count"] - 1


