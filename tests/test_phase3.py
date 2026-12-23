"""Phase 3 PySide6 介面與即時混音驗收門測試（G3.1、G3.2、G3.3、G3.4）。"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent

from eunomos.console import ConsoleSession
from eunomos.engine import FakePluginHost, mix_stems
from eunomos.gui import (
    EunomosMainWindow,
    NullAudioBackend,
    PresetCaptureDialog,
    RealtimeMixerEngine,
)
from eunomos.recipe import load_recipe

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_RECIPE_PATH = REPO_ROOT / "fixtures" / "demo.recipe.json"


def as_plugin(recipe: dict, track_id: str, plugin: str, **vst3) -> None:
    """把示範曲的一軌改成 VST3 樂器。"""
    tr = next(t for t in recipe["tracks"] if t["id"] == track_id)
    tr.pop("sound", None)
    tr.update(instrument_type="vst3", license_ref=plugin, vst3={"plugin": plugin, **vst3})


def _make_mini_project(base_dir: Path) -> Path:
    proj = base_dir / "demo_proj"
    proj.mkdir(parents=True, exist_ok=True)
    recipe = copy.deepcopy(load_recipe(DEMO_RECIPE_PATH))
    (proj / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")

    mid = mido.MidiFile(ticks_per_beat=480)
    t_tempo = mido.MidiTrack()
    t_tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mid.tracks.append(t_tempo)

    def _add(name: str, notes: list[tuple[int, int, int, int]]) -> None:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        evs: list[tuple[int, mido.Message]] = []
        for s, d, p, v in notes:
            evs.append((s, mido.Message("note_on", note=p, velocity=v, time=0)))
            evs.append((s + d, mido.Message("note_off", note=p, velocity=0, time=0)))
        evs.sort(key=lambda x: x[0])
        prev = 0
        for tk, msg in evs:
            msg.time = tk - prev
            prev = tk
            tr.append(msg)
        mid.tracks.append(tr)

    _add("Piano_RH_Main", [(0, 480, 72, 95), (960, 480, 76, 100)])
    _add("Piano_LH_Main", [(0, 960, 48, 85)])
    _add("Chime_Celesta", [(240, 480, 84, 80)])
    _add("Strings_Pizz", [(0, 240, 48, 70), (240, 240, 67, 75)])
    _add("Strings_Spiccato", [(0, 240, 50, 85), (240, 240, 64, 90)])
    _add("Strings_Tremolo", [(0, 480, 48, 80), (0, 480, 62, 80)])
    _add("Violin_Lead_Long", [(240, 960, 76, 100)])
    _add("Strings_Pad_Long", [(0, 960, 48, 85), (0, 960, 55, 85), (0, 960, 64, 85)])
    _add("Horn_Epic", [(0, 480, 60, 95)])
    _add("Timpani_Pulse", [(0, 240, 48, 127)])
    _add("Flute_Echo", [(240, 480, 79, 90)])

    mid.save(str(proj / "arrangement.mid"))
    return proj


def _make_synthetic_stems(recipe: dict, sr: int = 48000, dur_s: float = 2.0) -> dict[str, np.ndarray]:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    stems: dict[str, np.ndarray] = {}
    for idx, tr in enumerate(recipe["tracks"]):
        freq = 180.0 + idx * 53.0
        env = np.exp(-0.4 * t) * (0.2 + 0.05 * np.sin(2.0 * np.pi * 2.0 * t))
        sig_l = env * np.sin(2.0 * np.pi * freq * t)
        sig_r = env * np.sin(2.0 * np.pi * (freq * 1.01) * t + 0.3)
        stems[tr["id"]] = np.stack([sig_l, sig_r], axis=0).astype(np.float32)
    return stems


def test_g3_1_gui_recipe_console_bidirectional_sync_wav_drop_and_preset_dialog(
    qtbot, tmp_path: Path
) -> None:
    """G3.1：介面每個控制項改動同步寫回 recipe 並記錄 history；指令臺下 set 反向同步介面；含 WAV 拖曳與錄製預設流程。"""
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend())
    qtbot.addWidget(win)
    win.show()

    # 透過指令臺打開專案
    win.execute_console_text(f'load "{proj}"')
    assert session.recipe is not None
    assert len(win.track_strips) == len(session.recipe["tracks"])

    # 1. 正向同步：修改每個控制項 → recipe 改變 + history 多一行對應 set
    v_strip = win.track_strips["Violin_Lead_Long"]
    h0 = len(session.history)

    v_strip.gain_spin.setValue(12.5)
    assert session.recipe["tracks"][5]["mix"]["extra_db"] == pytest.approx(12.5)
    assert len(session.history) == h0 + 1
    assert session.history[-1].startswith("set extra_db Violin_Lead_Long 12.5")

    v_strip.pan_spin.setValue(-0.25)
    assert session.recipe["tracks"][5]["mix"]["pan"] == pytest.approx(-0.25)
    assert session.history[-1].startswith("set pan Violin_Lead_Long -0.25")

    v_strip.wet_spin.setValue(0.35)
    assert session.recipe["tracks"][5]["mix"]["wet"] == pytest.approx(0.35)
    assert session.history[-1].startswith("set wet Violin_Lead_Long 0.35")

    v_strip.eq_freq_spin.setValue(2800.0)
    v_strip.eq_gain_spin.setValue(-3.0)
    v_strip.eq_q_spin.setValue(1.5)
    qtbot.mouseClick(v_strip.eq_apply_btn, Qt.MouseButton.LeftButton)
    assert session.recipe["tracks"][5]["mix"]["eq"][0]["freq_hz"] == pytest.approx(2800.0)
    assert session.recipe["tracks"][5]["mix"]["eq"][0]["gain_db"] == pytest.approx(-3.0)
    assert session.history[-1].startswith("set eq Violin_Lead_Long peak 2800.0")

    win.group_spins["orchestra"].setValue(-1.5)
    assert session.recipe["mix"]["group_gains_db"]["orchestra"] == pytest.approx(-1.5)
    assert session.history[-1].startswith("set group orchestra -1.5")

    win.tp_target_spin.setValue(-1.8)
    assert session.recipe["master"]["tp_target_dbtp"] == pytest.approx(-1.8)
    assert session.history[-1].startswith("set master tp_target -1.8")

    # 2. 反向同步：在底部指令臺下 set 指令 → 介面控制項同步更新
    win.console_input.setPlainText(
        "set extra_db Violin_Lead_Long 7.5\n"
        "set wet Violin_Lead_Long 0.18\n"
        "set pan Violin_Lead_Long 0.20\n"
        "set group orchestra -0.5\n"
        "set master tp_target -1.6"
    )
    qtbot.mouseClick(win.console_run_btn, Qt.MouseButton.LeftButton)
    assert v_strip.gain_spin.value() == pytest.approx(7.5)
    assert v_strip.wet_spin.value() == pytest.approx(0.18)
    assert v_strip.pan_spin.value() == pytest.approx(0.20)
    assert win.group_spins["orchestra"].value() == pytest.approx(-0.5)
    assert win.tp_target_spin.value() == pytest.approx(-1.6)

    # 3. 拖曳匯入實錄 WAV 成新軌
    wav_path = tmp_path / "Vocal_Take1.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    sf.write(str(wav_path), np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1), sr)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(wav_path))])
    drop_ev = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.dropEvent(drop_ev)
    assert "Vocal_Take1" in win.track_strips
    assert any(tr["id"] == "Vocal_Take1" and tr["instrument_type"] == "audio" for tr in session.recipe["tracks"])

    # 4. A/B 切換與書籤跳播
    win.ab_btn.setChecked(True)
    assert win.realtime_engine.ab_mode == "B"
    win.ab_btn.setChecked(False)
    assert win.realtime_engine.ab_mode == "A"
    assert win.bookmark_combo.count() == len(session.recipe["sections"])

    # 5. 「新增／錄製預設」對話框流程與 .bin 存檔驗證
    presets_dir = tmp_path / "presets_out"
    dlg = PresetCaptureDialog(presets_dir=presets_dir, host_kind="fake")
    qtbot.addWidget(dlg)
    dlg.name_edit.setText("violins1_legato")
    qtbot.mouseClick(dlg.capture_btn, Qt.MouseButton.LeftButton)
    assert dlg.saved_path is not None
    assert dlg.saved_path.is_file()
    assert dlg.saved_path.name == "violins1_legato.bin"
    assert dlg.saved_path.stat().st_size > 16


def test_g3_2_realtime_matches_offline_under_minus_90_dbfs() -> None:
    """G3.2：固定推桿操作序列驅動即時混音（空輸出後端），各穩態區塊與離線 mix_stems 相減殘差 ≤ -90 dBFS。"""
    recipe = copy.deepcopy(load_recipe(DEMO_RECIPE_PATH))
    sr = int(recipe["project"]["sample_rate"])
    stems = _make_synthetic_stems(recipe, sr=sr, dur_s=1.0)
    n_samples = sr
    reverb_host = FakePluginHost()

    backend = NullAudioBackend()
    block_size = 512
    engine = RealtimeMixerEngine(sample_rate=sr, block_size=block_size, backend=backend)
    engine.load_project_stems(stems, recipe, reverb_host, master_gain_scalar=1.0)
    engine.play()

    # 定義 3 段固定推桿與濕度操作序列，每段拉 6 個區塊（第 0 塊為平滑過渡塊，第 1..5 塊為穩態塊）
    stages = [
        ("initial", {}),
        ("fader_up", {"Violin_Lead_Long": ("extra_db", 13.0), "Flute_Echo": ("wet", 0.35)}),
        ("group_and_piano", {"group_orchestra": -2.5, "Piano": ("wet", 0.12)}),
    ]
    blocks_per_stage = 6
    cur_recipe = copy.deepcopy(recipe)
    block_pos = 0
    worst_steady_resid_db = -240.0

    for stage_idx, (stage_name, changes) in enumerate(stages):
        if changes:
            for k, v in changes.items():
                if k == "group_orchestra":
                    cur_recipe["mix"]["group_gains_db"]["orchestra"] = float(v)
                else:
                    field, val = v
                    for tr in cur_recipe["tracks"]:
                        if tr["id"] == k:
                            tr["mix"][field] = float(val)
            engine.update_recipe_params(cur_recipe)

        offline_mix, _ = mix_stems(stems, cur_recipe, reverb_host, sr, n_samples)

        for b in range(blocks_per_stage):
            pos = block_pos * block_size
            rt_blk = backend.pull_block(block_size)
            off_blk = offline_mix[:, pos : pos + block_size]
            is_transition_block = (stage_idx > 0 and b == 0)
            if not is_transition_block:
                diff = rt_blk.astype(np.float64) - off_blk.astype(np.float64)
                resid_db = float(20.0 * np.log10(float(np.max(np.abs(diff))) + 1e-12))
                worst_steady_resid_db = max(worst_steady_resid_db, resid_db)
                assert resid_db <= -90.0, f"stage={stage_name} block={b} resid={resid_db:.2f} dBFS"
            block_pos += 1

    print(f"G3.2 worst_steady_block_residual_dBFS={worst_steady_resid_db:.2f} (limit <= -90.0)")
    assert worst_steady_resid_db <= -90.0


def test_g3_3_parameter_change_takes_effect_on_next_block_le_1024() -> None:
    """G3.3：參數改變於下一個音訊區塊（block_size ≤ 1024）立即生效。"""
    recipe = copy.deepcopy(load_recipe(DEMO_RECIPE_PATH))
    sr = int(recipe["project"]["sample_rate"])
    stems = _make_synthetic_stems(recipe, sr=sr, dur_s=1.0)
    reverb_host = FakePluginHost()

    block_size = 512
    assert block_size <= 1024
    backend = NullAudioBackend()
    engine = RealtimeMixerEngine(sample_rate=sr, block_size=block_size, backend=backend)
    engine.load_project_stems(stems, recipe, reverb_host, master_gain_scalar=1.0)
    engine.play()

    # 區塊 0：舊參數
    blk0 = backend.pull_block(block_size)
    assert blk0.shape == (2, block_size)

    # 變更參數（大幅拉升 Violin_Lead_Long +12 dB）
    updated = copy.deepcopy(recipe)
    for tr in updated["tracks"]:
        if tr["id"] == "Violin_Lead_Long":
            tr["mix"]["extra_db"] = 22.0
    engine.update_recipe_params(updated)

    # 區塊 1（緊接下一個 512-sample 區塊）：前半 ramp_samples=64 平滑過渡，後半（64..512）必須與新參數完全吻合
    blk1 = backend.pull_block(block_size)
    off_old, _ = mix_stems(stems, recipe, reverb_host, sr, sr)
    off_new, _ = mix_stems(stems, updated, reverb_host, sr, sr)

    r = engine.RAMP_SAMPLES
    tail_rt = blk1[:, r:].astype(np.float64)
    tail_new = off_new[:, block_size + r : 2 * block_size].astype(np.float64)
    tail_old = off_old[:, block_size + r : 2 * block_size].astype(np.float64)

    err_vs_new_db = float(20.0 * np.log10(float(np.max(np.abs(tail_rt - tail_new))) + 1e-12))
    err_vs_old_db = float(20.0 * np.log10(float(np.max(np.abs(tail_rt - tail_old))) + 1e-12))
    print(f"G3.3 next_block(512) err_vs_new={err_vs_new_db:.2f} dBFS, err_vs_old={err_vs_old_db:.2f} dBFS")
    assert err_vs_new_db <= -90.0
    assert err_vs_old_db > -20.0  # 確認確實已生效且顯著不同於舊參數


def test_g3_4_offscreen_screenshots(qtbot, tmp_path: Path) -> None:
    """G3.4：產出 3 張 offscreen 截圖（主畫面、載入 WK 專案後、儀表顯示量測值）。"""
    out_dir = Path(os.environ.get("EUNOMOS_SCREENSHOT_DIR", str(tmp_path / "screenshots")))
    out_dir.mkdir(parents=True, exist_ok=True)

    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws_shot", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend())
    qtbot.addWidget(win)
    win.show()
    qtbot.wait(50)

    # 截圖 1：主畫面初始狀態
    p1 = out_dir / "01_main_empty.png"
    assert win.grab().save(str(p1))
    assert p1.is_file() and p1.stat().st_size > 5000

    # 截圖 2：載入 WK 專案後（顯示全部 10 軌混音台與群組增益）
    win.execute_console_text(f'load "{proj}"')
    qtbot.wait(50)
    p2 = out_dir / "02_loaded_mixer.png"
    assert win.grab().save(str(p2))
    assert p2.is_file() and p2.stat().st_size > 10000

    # 截圖 3：執行 run 後（儀表顯示 LUFS／TP／立體聲相關／轉單聲道損失／18 段 RMS 與指令紀錄）
    win.execute_console_text("run\nset extra_db Violin_Lead_Long 11.0\nremix\nexport review")
    qtbot.wait(50)
    p3 = out_dir / "03_meters_and_sections.png"
    assert win.grab().save(str(p3))
    assert p3.is_file() and p3.stat().st_size > 10000
    print(f"G3.4 saved screenshots: {p1.name} ({p1.stat().st_size}B), {p2.name} ({p2.stat().st_size}B), {p3.name} ({p3.stat().st_size}B)")
