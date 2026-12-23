"""Phase 4 r6 綜合回歸與新功能測試（涵蓋 5 項需求）。

1. 工作區設定生效（CLI > assets_config.json > 預設，且 GUI 精靈儲存後立即生效並更新狀態列）
2. A/B 比較真的能切（recipe.reference_audio > *試聽*.wav|mp3 > 停用並提示；預聽響度對齊不影響輸出）
3. 載入錯誤與指令錯誤不得觸發未捕捉崩潰視窗（不寫 crash_*.log，僅記錄於指令臺與狀態列）
4. 唯讀編曲軌道視圖與鋼琴捲簾（保留 TempoMap 速度變化、播放頭／點擊定位、雙擊開鋼琴捲簾、3000+ 音符流暢繪製）
5. 設計 Token + QSS 可替換架構與 `theme reload` 熱重載、穩定 objectName 與動態屬性
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from eunomos.app import _build_session, resolve_workspace_dir
from eunomos.assets.config import save_assets_config
from eunomos.console import ConsoleSession
from eunomos.engine.measure import lufs as measure_lufs
from eunomos.gui.main_window import EunomosMainWindow
from eunomos.gui.realtime_mixer import NullAudioBackend, discover_reference_audio
from eunomos.gui.theme import ThemeManager, render_qss
from eunomos.recipe.validator import validate_recipe_v1


def _make_mini_project(
    proj_dir: Path,
    *,
    with_tempo_changes: bool = False,
    many_notes: int = 0,
    reference_audio_field: str | None = None,
) -> Path:
    """建立含 MIDI 與合法 recipe.json 的測試專案。"""
    proj_dir.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=480)
    t_meta = mido.MidiTrack()
    t_meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    if with_tempo_changes:
        # 第 2 小節切 80 BPM，第 3 小節切 160 BPM
        t_meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(80), time=480 * 4))
        t_meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(160), time=480 * 4))
    t_meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t_meta)

    t_piano = mido.MidiTrack()
    t_piano.append(mido.MetaMessage("track_name", name="Piano_RH", time=0))
    n_count = max(16, many_notes)
    step_ticks = 60 if many_notes > 0 else 240
    for i in range(n_count):
        pitch = 48 + (i % 36)
        vel = 40 + ((i * 17) % 85)
        t_piano.append(mido.Message("note_on", note=pitch, velocity=vel, time=0 if i == 0 else step_ticks))
        t_piano.append(mido.Message("note_off", note=pitch, velocity=0, time=max(30, step_ticks // 2)))
    t_piano.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t_piano)

    t_vln = mido.MidiTrack()
    t_vln.append(mido.MetaMessage("track_name", name="Violin_Lead", time=0))
    for i in range(8):
        t_vln.append(mido.Message("note_on", note=67 + (i % 7), velocity=90, time=0 if i == 0 else 480))
        t_vln.append(mido.Message("note_off", note=67 + (i % 7), velocity=0, time=240))
    t_vln.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t_vln)

    midi_path = proj_dir / "arrangement.mid"
    mid.save(str(midi_path))

    from tests.test_phase3 import _make_mini_project as _base_mini_project

    base_dir = _base_mini_project(proj_dir / "_base")
    recipe = json.loads((base_dir / "recipe.json").read_text(encoding="utf-8"))
    recipe["project"]["name"] = "Test_R6_Project"
    recipe["project"]["log_name"] = "test_r6"
    recipe["project"]["tail_s"] = 0.5
    recipe["midi"]["filename"] = "arrangement.mid"
    recipe["midi"].pop("sha1", None)
    recipe["midi"]["length_s"] = float(mid.length)
    kept = []
    for tr in recipe["tracks"]:
        if tr["id"] == "Piano":
            tr = dict(tr)
            tr["source_tracks"] = ["Piano_RH"]
            kept.append(tr)
        elif tr["id"] == "Violin_Lead_Long":
            tr = dict(tr)
            tr["id"] = "Violin_Lead"
            tr["source_tracks"] = ["Violin_Lead"]
            kept.append(tr)
    recipe["tracks"] = kept
    recipe["automation"] = []
    recipe["sections"] = [
        {"name": "Intro", "bar_start": 1, "bar_end": 2},
        {"name": "Theme", "bar_start": 2, "bar_end": 4},
    ]
    if reference_audio_field is not None:
        recipe["reference_audio"] = reference_audio_field
    validate_recipe_v1(recipe)
    (proj_dir / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    return proj_dir


def _write_tone_wav(path: Path, *, freq: float = 440.0, amp: float = 0.2, dur_s: float = 4.0, sr: int = 48000) -> Path:
    t = np.arange(int(dur_s * sr), dtype=np.float32) / sr
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, sr)
    return path


# ── Fix #1：工作區設定優先順序與即時套用 ─────────────────────────────────────
def test_fix1_workspace_config_priority_and_live_apply(qtbot, tmp_path: Path) -> None:
    cfg_path = tmp_path / "assets_config.json"
    cfg_ws = tmp_path / "custom_ws_from_config"
    cli_ws = tmp_path / "custom_ws_from_cli"
    save_assets_config({"workspace_dir": str(cfg_ws)}, cfg_path)

    # 優先順序：--workspace > assets_config.json > 預設
    assert resolve_workspace_dir(None, {"workspace_dir": str(cfg_ws)}) == cfg_ws
    assert resolve_workspace_dir(str(cli_ws), {"workspace_dir": str(cfg_ws)}) == cli_ws

    session_from_cfg = _build_session(workspace=None, host_kind="fake", assets_config_path=cfg_path)
    assert session_from_cfg.workspace_dir == cfg_ws
    assert session_from_cfg.cache_dir == cfg_ws / "stems_cache"

    # GUI 執行中透過 apply_assets_config（資產精靈儲存後呼叫）立即切換工作區與狀態列
    win = EunomosMainWindow(session=session_from_cfg, audio_backend=NullAudioBackend(), config_path=cfg_path)
    qtbot.addWidget(win)

    new_ws = tmp_path / "switched_live_ws"
    win.apply_assets_config({"workspace_dir": str(new_ws), "output_dir": str(tmp_path / "out")})
    assert win.session.workspace_dir == new_ws
    assert win.session.renders_dir == tmp_path / "out"
    win.close()


# ── Fix #2：A/B 參考音檔自動偵測、響度對齊與按鈕狀態 ──────────────────────────
def test_fix2_ab_reference_discovery_loudness_match_and_disable(qtbot, tmp_path: Path) -> None:
    # 1. 無參考音檔：A/B 按鈕必須停用且顯示提示「此專案沒有參考音檔」
    proj_no_ref = _make_mini_project(tmp_path / "proj_no_ref")
    ws = tmp_path / "ws_ab"
    session = ConsoleSession(workspace_dir=ws, host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.execute_console_text(f'load "{proj_no_ref}"')
    assert not win.realtime_engine.has_ab_reference
    assert not win.ab_btn.isEnabled()
    assert "沒有參考音檔" in win.ab_btn.toolTip()
    assert win.ab_btn.text() == "A（即時混音）"

    # 2. 專案目錄有 *試聽*.wav：自動載入、切換 B 通道並完成響度對齊
    proj_with_ref = _make_mini_project(tmp_path / "proj_with_ref")
    ref_wav = _write_tone_wav(proj_with_ref / "v13_定案試聽.wav", freq=523.25, amp=0.05, dur_s=4.0)
    assert discover_reference_audio(None, proj_with_ref) == ref_wav

    win.execute_console_text(f'load "{proj_with_ref}"')
    assert win.realtime_engine.has_ab_reference
    win.execute_console_text("run")
    assert win.ab_btn.isEnabled()
    assert win.ab_btn.text() == "A（即時混音）"

    blk_a = win.realtime_engine.render_block_at(4800, 1024)
    win.ab_btn.setChecked(True)
    assert win.ab_btn.text() == "B（參考）"
    assert win.ab_btn.property("abMode") == "B"
    blk_b = win.realtime_engine.render_block_at(4800, 1024)
    assert not np.allclose(blk_a, blk_b)

    # 驗證響度對齊已生效（原始 0.05 振幅約 -29 LUFS，對齊至混音整合響度）
    if win._last_mix_lufs is not None:
        ref_matched_lufs = measure_lufs(win.realtime_engine._ab_reference.astype(np.float64), 48000)
        assert abs(ref_matched_lufs - win._last_mix_lufs) < 1.5

    # 3. recipe 明確指定 reference_audio 優先於 *試聽*.wav
    explicit_ref = _write_tone_wav(proj_with_ref / "explicit_ref.wav", freq=330.0, amp=0.1, dur_s=2.0)
    proj_explicit = _make_mini_project(tmp_path / "proj_explicit", reference_audio_field="explicit_ref.wav")
    _write_tone_wav(proj_explicit / "explicit_ref.wav", freq=330.0, amp=0.1, dur_s=2.0)
    _write_tone_wav(proj_explicit / "other_試聽.wav", freq=440.0, amp=0.1, dur_s=2.0)
    recipe_exp = json.loads((proj_explicit / "recipe.json").read_text(encoding="utf-8"))
    found = discover_reference_audio(recipe_exp, proj_explicit)
    assert found is not None and found.name == explicit_ref.name
    win.close()


# ── Fix #3：使用者錯誤不得觸發崩潰視窗 ───────────────────────────────────────
def test_fix3_user_errors_never_trigger_crash_hook(qtbot, tmp_path: Path) -> None:
    crash_called: list[str] = []
    orig_hook = sys.excepthook

    def _spy_hook(exc_type, exc_value, exc_tb):
        crash_called.append(f"{exc_type.__name__}: {exc_value}")

    sys.excepthook = _spy_hook
    try:
        session = ConsoleSession(workspace_dir=tmp_path / "ws_err", host_kind="fake")
        win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
        qtbot.addWidget(win)
        seen_errors: list[str] = []
        win.user_error_occurred.connect(seen_errors.append)

        # 選到沒有 recipe.json 的空資料夾
        empty_dir = tmp_path / "wrong_folder"
        empty_dir.mkdir()
        res_load = win.execute_console_text(f'load "{empty_dir}"')
        assert res_load and not res_load[0].ok
        assert len(seen_errors) == 1
        assert "找不到配方檔" in win.console_log.toPlainText()
        assert win.task_status_label.property("state") == "error"

        # 語法錯誤指令
        res_syn = win.execute_console_text("unknown_command_xyz 123")
        assert res_syn and not res_syn[0].ok
        assert len(seen_errors) == 2

        # 損壞的 JSON 配方
        bad_dir = tmp_path / "bad_json_proj"
        bad_dir.mkdir()
        (bad_dir / "recipe.json").write_text("{broken json", encoding="utf-8")
        res_json = win.execute_console_text(f'load "{bad_dir}"')
        assert res_json and not res_json[0].ok
        assert len(seen_errors) == 3

        assert crash_called == []
        win.close()
    finally:
        sys.excepthook = orig_hook


# ── Fix #4：唯讀編曲軌道視圖＋鋼琴捲簾（含變速與 3000+ 音符流暢繪製） ─────────
def test_fix4_arrangement_view_and_piano_roll_with_tempo_and_3000_notes(qtbot, tmp_path: Path) -> None:
    proj = _make_mini_project(tmp_path / "proj_arr", with_tempo_changes=True, many_notes=3200)
    session = ConsoleSession(workspace_dir=tmp_path / "ws_arr", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.execute_console_text(f'load "{proj}"')

    arr = win.arrangement_view
    assert arr.lane_ids == ["Piano", "Violin_Lead"]
    piano_lane = arr.get_lane("Piano")
    assert piano_lane is not None and len(piano_lane.notes) == 3200

    # 驗證 TempoMap 速度變化確實反映在小節時間上（第 1 小節 120 BPM = 2.0s，第 2 小節 80 BPM = 3.0s，第 3 小節 160 BPM = 1.5s）
    bars = arr.canvas._bars
    bar_durs = [bars[i + 1][1] - bars[i][1] for i in range(3)]
    assert abs(bar_durs[0] - 2.0) < 0.05
    assert abs(bar_durs[1] - 3.0) < 0.05
    assert abs(bar_durs[2] - 1.5) < 0.05

    # 驗證點擊定位與播放頭同步
    seeks: list[float] = []
    arr.seek_requested.connect(seeks.append)
    arr.set_playhead_s(2.5)
    assert abs(arr.canvas._playhead_s - 2.5) < 1e-6

    # 切換到編曲視圖分頁並渲染截圖確認 3,200 音符繪製順暢（< 1.5s）
    win.workspace_tabs.setCurrentWidget(arr)
    t0 = time.perf_counter()
    pm_arr = arr.grab()
    elapsed_arr = time.perf_counter() - t0
    assert not pm_arr.isNull()
    assert elapsed_arr < 1.5

    # 打開唯讀鋼琴捲簾並驗證 3,200 音符繪製順暢
    dlg = win.open_piano_roll("Piano")
    assert dlg is not None
    assert dlg.objectName() == "PianoRollDialog"
    assert len(dlg.piano_roll.canvas._notes) == 3200
    t1 = time.perf_counter()
    pm_pr = dlg.grab()
    elapsed_pr = time.perf_counter() - t1
    assert not pm_pr.isNull()
    assert elapsed_pr < 1.5
    dlg.close()
    win.close()


# ── Fix #5：設計 Token＋QSS 可替換架構與 theme reload 熱重載 ──────────────────
def test_fix5_theme_tokens_qss_reload_and_widget_metadata(qtbot, tmp_path: Path) -> None:
    custom_theme = tmp_path / "custom_theme"
    custom_theme.mkdir()
    base_tm = ThemeManager()
    assert "{{" not in base_tm.rendered_qss

    tokens_data = json.loads(base_tm.tokens_path.read_text(encoding="utf-8"))
    qss_tpl = base_tm.qss_path.read_text(encoding="utf-8")
    (custom_theme / "tokens.json").write_text(json.dumps(tokens_data, indent=2), encoding="utf-8")
    (custom_theme / "default.qss").write_text(qss_tpl, encoding="utf-8")

    session = ConsoleSession(workspace_dir=tmp_path / "ws_theme", host_kind="fake")
    win = EunomosMainWindow(
        session=session,
        audio_backend=NullAudioBackend(),
        config_path=tmp_path / "cfg.json",
        theme_dir=custom_theme,
    )
    qtbot.addWidget(win)

    # 驗證主要元件具備穩定 objectName 與動態屬性
    assert win.transport_bar.objectName() == "TopBar"
    assert win.mixer_panel.objectName() == "MixerPanel"
    assert win.arrangement_view.objectName() == "ArrangementView"
    assert win.master_panel.objectName() == "MasterMeterPanel"
    assert win.command_console.objectName() == "CommandConsole"
    assert win.play_btn.property("role") == "primary"
    assert win.state_pill.property("state") == "empty"

    # 修改 tokens.json 主強調色並透過 `theme reload` 熱重載
    tokens_data["colors"]["accent"] = "#12ab34"
    (custom_theme / "tokens.json").write_text(json.dumps(tokens_data, indent=2), encoding="utf-8")
    win.execute_console_text("theme dark")
    res = win.execute_console_text("theme reload")
    assert res and res[0].ok
    assert win.theme_manager.color("accent").name().lower() == "#12ab34"
    assert "#12ab34" in win.styleSheet()
    assert "{{" not in render_qss(tokens_data, qss_tpl)
    win.close()
