"""Phase 4 r4 回歸測試：VST3 單一插件執行緒親和性、背景即時層預渲染、快取重跑與即時層失敗降級保護。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from eunomos.console import ConsoleSession
from eunomos.engine.plugin_host import FakePluginHost, get_plugin_thread_id, run_on_plugin_thread
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from tests.test_phase3 import _make_mini_project

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Fix #1 & #2：執行緒親和性替身可精準重現跨執行緒當機，且全庫零 reset=False ──
def test_p4_r4_fix1_fake_host_thread_affinity_catches_cross_thread_violation() -> None:
    """FakePluginHost(enforce_thread_affinity=True, use_plugin_thread=False) 跨執行緒呼叫必須丟出同款 RuntimeError。"""
    host = FakePluginHost(enforce_thread_affinity=True, use_plugin_thread=False)
    sig = np.zeros((2, 4800), dtype=np.float32)
    sig[:, 10] = 0.5

    # 第一次在主執行緒呼叫：綁定主執行緒
    host.render_reverb(sig, 48000)

    # 第二次在其他背景執行緒呼叫：必須丟出與 pedalboard 一致的 RuntimeError
    caught: list[BaseException] = []

    def _other_thread() -> None:
        try:
            host.render_reverb(sig, 48000)
        except BaseException as exc:
            caught.append(exc)

    t = threading.Thread(target=_other_thread)
    t.start()
    t.join()

    assert len(caught) == 1
    assert isinstance(caught[0], RuntimeError)
    assert "must be reloaded on the main thread" in str(caught[0])
    assert "reset=False" in str(caught[0])


def test_p4_r4_fix1_single_plugin_thread_and_no_reset_false() -> None:
    """確認 PedalboardPluginHost 走單一插件執行緒，且絕未使用 reset=False 帶過。"""
    ph_src = (REPO_ROOT / "eunomos" / "engine" / "plugin_host.py").read_text(encoding="utf-8")

    # 不可使用 reset=False 帶過插件暖機
    # （註解與測試替身錯誤訊息除外，檢查所有函式呼叫參數）
    code_lines = [ln for ln in ph_src.splitlines() if not ln.lstrip().startswith("#") and "Please pass" not in ln]
    assert not any("reset=False" in ln for ln in code_lines), "禁止於 plugin_host.py 使用 reset=False"

    assert "run_on_plugin_thread(" in ph_src

    # 跨多個外部執行緒呼叫 run_on_plugin_thread，必須永遠落在同一 OS 執行緒且支援重入
    observed: list[int] = []

    def _probe() -> int:
        # 驗證巢狀重入不會死鎖
        return run_on_plugin_thread(threading.get_ident)

    observed.append(run_on_plugin_thread(_probe))

    def _bg() -> None:
        observed.append(run_on_plugin_thread(_probe))

    threads = [threading.Thread(target=_bg) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(set(observed)) == 1
    assert observed[0] == get_plugin_thread_id()


# ── Fix #2：GUI 背景 run 完成 → 即時層載入 → 可播放、量表有值（全程單一插件執行緒） ──
def test_p4_r4_fix2_gui_async_run_then_realtime_playable_with_thread_affinity(
    qtbot, tmp_path: Path
) -> None:
    """以啟用執行緒親和性的替身測試完整 GUI 路徑：背景 run → 即時層載入 → 可播放、量表有值 → EQ 重算 → remix。"""
    proj = _make_mini_project(tmp_path)
    ws = tmp_path / "ws"
    session = ConsoleSession(workspace_dir=ws, host_kind="fake")
    affinity_host = FakePluginHost(enforce_thread_affinity=True, use_plugin_thread=True)
    session._reverb_host = affinity_host

    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    win.execute_console_text(f'load "{proj}"')
    assert win.play_btn.isEnabled() is True
    assert win.lufs_bar.display_text == "—"

    # 1. 背景執行 run（CommandWorker 背景執行 mix_stems + realtime_engine.load_project_stems）
    worker1 = win.run_command_async("run")
    assert worker1 is not None
    qtbot.waitUntil(lambda: not win.is_task_running() and win.play_btn.isEnabled(), timeout=90000)

    assert win.state_pill.text() == "可以播放"
    assert win.unrendered_banner.isVisible() is False
    assert win.lufs_bar.display_text != "—"
    assert win.tp_bar.display_text != "—"
    assert win.lra_bar.display_text != "—"
    assert len(affinity_host.observed_thread_ids) >= 2
    assert len(set(affinity_host.observed_thread_ids)) == 1

    # 2. 主執行緒調整 EQ 觸發單軌殘響重算，再背景執行 remix（不同 QThread），仍須全在同一插件執行緒
    first_tid = session.recipe["tracks"][0]["id"]
    win.execute_console_text(f"set eq {first_tid} peak 1000 1.5 1.0", recompute_track_id=first_tid)
    worker2 = win.run_command_async("remix")
    assert worker2 is not None
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)

    assert win.play_btn.isEnabled() is True
    assert len(set(affinity_host.observed_thread_ids)) == 1


# ── Fix #2：載入已有快取的專案再 run（命中快取與二次背景 run） ────────────────
def test_p4_r4_fix2_cached_project_second_run_with_thread_affinity(
    qtbot, tmp_path: Path
) -> None:
    """預先建立分軌快取後，於新視窗打開專案並連續執行兩次背景 run，確認快取命中與即時層載入全程無跨執行緒錯誤。"""
    proj = _make_mini_project(tmp_path)
    ws = tmp_path / "ws_cached"

    # 先跑一次離線 run 建立 stems_cache
    warmup_session = ConsoleSession(workspace_dir=ws, host_kind="fake")
    res_pre = warmup_session.execute_script(f'load "{proj}"\nrun')
    assert all(r.ok for r in res_pre)
    assert list((ws / "stems_cache").rglob("*.wav")), "應已產生分軌快取"

    # 新視窗載入同一個已有快取的工作區與專案，掛載嚴格執行緒親和性替身
    session = ConsoleSession(workspace_dir=ws, host_kind="fake")
    affinity_host = FakePluginHost(enforce_thread_affinity=True, use_plugin_thread=True)
    session._reverb_host = affinity_host

    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    win.execute_console_text(f'load "{proj}"')
    for _ in range(2):
        w = win.run_command_async("run")
        assert w is not None
        qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)
        assert win.play_btn.isEnabled() is True
        assert win.state_pill.text() == "可以播放"
        assert win.lufs_bar.display_text != "—"

    assert len(affinity_host.observed_thread_ids) >= 4
    assert len(set(affinity_host.observed_thread_ids)) == 1


# ── Fix #3：播放準備失敗時保留已完成渲染與真實量表，明確提示「播放準備失敗」 ──
def test_p4_r4_fix3_realtime_load_failure_preserves_render_and_meters(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模擬即時層載入拋出例外：不得遺失 run 結果或退回待渲染，量表須顯示真實量測，播放區顯示播放準備失敗。"""
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws_rt_fail", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    def _boom(*_args, **_kwargs) -> None:
        raise RuntimeError("simulated VST3 realtime load error")

    monkeypatch.setattr(win.realtime_engine, "load_project_stems", _boom)

    win.execute_console_text(f'load "{proj}"')
    w = win.run_command_async("run")
    assert w is not None
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)

    # 1. 量表必須保留並顯示這次 run 的真實量測，不可退回「—」
    assert win.lufs_bar.display_text != "—"
    assert win.tp_bar.display_text != "—"
    assert win.lra_bar.display_text != "—"

    # 2. 狀態徽章與播放區明確提示「播放準備失敗」，絕不退回「待渲染」
    assert win.state_pill.text() == "不能播放"
    assert "待渲染" not in win.state_pill.text()
    assert win.unrendered_banner.isVisible() is False
    assert win.play_btn.isEnabled() is False
    assert "播放準備失敗" in win.play_btn.toolTip()
    assert "播放準備失敗" in win.task_status_label.text()
