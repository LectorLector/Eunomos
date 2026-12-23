"""Phase 4 r2 全部 10 項修正回歸測試。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from eunomos.app import resolve_workspace_dir, write_crash_log
from eunomos.assets.config import (
    get_default_workspace_dir,
)
from eunomos.console import ConsoleSession
from eunomos.console.parser import parse_script
from eunomos.engine.measure import verify_rendered_stem
from eunomos.engine.pipeline import render_stems_cached
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from tests.test_phase3 import _make_mini_project, as_plugin

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Fix #1：渲染後分軌驗證、自動重試、絕不寫入靜音快取、命中靜音快取自動重渲 ──
def test_fix1_verify_rendered_stem_detects_silence(tmp_path: Path) -> None:
    sr = 48000
    notes = [(0.1, 0.5, 60, 90)]
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros((sr, 2), dtype=np.float32), sr)
    ok_s, reason_s, _ = verify_rendered_stem(silent_wav, notes=notes, stem_name="SilentStem")
    assert ok_s is False
    assert "靜音" in reason_s or "silent" in reason_s.lower()

    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.2 * np.sin(2 * np.pi * 440 * t)
    ok_wav = tmp_path / "tone.wav"
    sf.write(str(ok_wav), np.stack([tone, tone], axis=1), sr)
    ok_t, _, rep_ok = verify_rendered_stem(ok_wav, notes=notes, stem_name="ToneStem")
    assert ok_t is True
    assert rep_ok["rms_dbfs"] > -30.0


def test_fix1_auto_retry_on_intermittent_silent_stem(tmp_path: Path) -> None:
    """模擬單軌首次渲染出靜音、重試一次成功：run 應通過且快取寫入有效音檔。"""
    proj = _make_mini_project(tmp_path)
    recipe = json.loads((proj / "recipe.json").read_text(encoding="utf-8"))
    as_plugin(recipe, "Strings_Spiccato", "my_strings")
    midi_path = proj / "arrangement.mid"
    cache_dir = tmp_path / "cache"
    work_dir = tmp_path / "work"


    state = render_stems_cached(
        recipe=recipe,
        midi_path=midi_path,
        cache_dir=cache_dir,
        work_dir=work_dir,
        host_kind="fake",
        verify_retries=2,
        silent_once_preset_names=["my_strings"],
    )
    assert state["failed_stems"] == []
    assert "Strings_Spiccato" in state["stems"]
    w_res = next(r for r in state["worker_results"] if r.stem_name == "Strings_Spiccato")
    assert w_res.ok is True
    assert w_res.attempts >= 2
    wav_p = Path(state["substem_paths"]["Strings_Spiccato"])
    assert wav_p.is_file()
    ok_v, _, _ = verify_rendered_stem(wav_p, notes=state["substem_notes"]["Strings_Spiccato"])
    assert ok_v is True


def test_fix1_persistent_silent_stem_fails_and_never_caches(tmp_path: Path) -> None:
    """模擬單軌連續靜音（重試 2 次仍失敗）：回報失敗且快取中絕不可留下靜音檔。"""
    proj = _make_mini_project(tmp_path)
    recipe = json.loads((proj / "recipe.json").read_text(encoding="utf-8"))
    as_plugin(recipe, "Strings_Spiccato", "my_strings")
    midi_path = proj / "arrangement.mid"
    cache_dir = tmp_path / "cache"
    work_dir = tmp_path / "work"


    state = render_stems_cached(
        recipe=recipe,
        midi_path=midi_path,
        cache_dir=cache_dir,
        work_dir=work_dir,
        host_kind="fake",
        verify_retries=2,
        silent_preset_names=["my_strings"],
    )
    assert len(state["failed_stems"]) >= 1
    assert any(r.stem_name == "Strings_Spiccato" and not r.ok for r in state["failed_stems"])
    # 確認快取目錄下絕無該靜音分軌的快取 WAV
    cached_bad = list(cache_dir.rglob("Strings_Spiccato*.wav"))
    assert cached_bad == []


def test_fix1_poisoned_silent_cache_is_invalidated_and_rerendered(tmp_path: Path) -> None:
    """若快取內已有靜音毒檔，命中快取驗證時必須自動刪除並重渲為正常音檔。"""
    proj = _make_mini_project(tmp_path)
    recipe = json.loads((proj / "recipe.json").read_text(encoding="utf-8"))
    as_plugin(recipe, "Strings_Spiccato", "my_strings")
    midi_path = proj / "arrangement.mid"
    cache_dir = tmp_path / "cache"
    work_dir = tmp_path / "work"


    state1 = render_stems_cached(
        recipe=recipe, midi_path=midi_path, cache_dir=cache_dir, work_dir=work_dir, host_kind="fake"
    )
    target_wav = Path(state1["substem_paths"]["Strings_Spiccato"])
    assert target_wav.is_file()

    # 刻意把快取覆寫成靜音毒檔
    sf.write(str(target_wav), np.zeros((48000, 2), dtype=np.float32), 48000)

    # 再次呼叫 render_stems_cached：必須偵測靜音毒檔、刪除並重渲（rendered_count >= 1）
    state2 = render_stems_cached(
        recipe=recipe, midi_path=midi_path, cache_dir=cache_dir, work_dir=work_dir, host_kind="fake"
    )
    assert state2["failed_stems"] == []
    assert state2["rendered_count"] >= 1
    ok_after, _, _ = verify_rendered_stem(target_wav, notes=state2["substem_notes"]["Strings_Spiccato"])
    assert ok_after is True


# ── Fix #4：Console load 接受 Windows 反斜線路徑 ─────────────────────────────
def test_fix4_console_load_windows_backslash_path() -> None:
    cmds = parse_script(r'load "C:\Users\Demo\測試_微光&混音\project"')
    assert len(cmds) == 1
    assert cmds[0].op == "load"
    assert list(cmds[0].args) == [r"C:\Users\Demo\測試_微光&混音\project"]


# ── Fix #5：預設工作區絕不落在 cwd，且崩潰日誌可寫入 ─────────────────────────
def test_fix5_safe_default_workspace_and_crash_log(tmp_path: Path) -> None:
    ws = resolve_workspace_dir(None, {})
    assert ws == get_default_workspace_dir()
    assert ws != Path.cwd() / "eunomos_workspace"

    try:
        raise PermissionError("simulated System32 denial")
    except PermissionError as exc:
        log_file = write_crash_log(type(exc), exc, exc.__traceback__, logs_dir=tmp_path / "logs")
    assert log_file.is_file()
    txt = log_file.read_text(encoding="utf-8")
    assert "PermissionError" in txt and "simulated System32 denial" in txt


# ── Fix #6 & #7：空狀態、未渲染狀態與背景 QThread 進度／取消 ─────────────────
def test_fix6_fix7_gui_states_and_async_worker(qtbot, tmp_path: Path) -> None:
    proj = _make_mini_project(tmp_path)
    cfg_p = tmp_path / "assets_config.json"
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=cfg_p)
    qtbot.addWidget(win)
    win.show()

    # 空狀態：停用播放、顯示空狀態頁
    assert win.main_stack.currentIndex() == 0
    assert win.play_btn.isEnabled() is False
    assert win.empty_load_btn.isVisible() is True

    # 打開專案（未渲染）：切換至工作區頁、顯示琥珀色橫幅、仍停用播放
    win.execute_console_text(f'load "{proj}"')
    assert win.main_stack.currentIndex() == 1
    assert win.unrendered_banner.isVisible() is True
    assert win.play_btn.isEnabled() is True  # 按播放會先算好聲音再播

    # 背景 QThread 執行 run：不阻塞 UI、發出進度事件、完成後隱藏橫幅並啟用播放
    progress_events: list[tuple[int, int, str]] = []
    win.task_progress.connect(lambda c, t, s: progress_events.append((c, t, s)))
    worker = win.run_command_async("run")
    assert worker is not None
    qtbot.waitUntil(lambda: not win.is_task_running() and win.play_btn.isEnabled(), timeout=90000)

    assert len(progress_events) >= 1
    assert win.unrendered_banner.isVisible() is False
    assert win.play_btn.isEnabled() is True


