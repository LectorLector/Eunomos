"""Phase 5 UX 改善回歸測試：
1. 母帶量表統一顯示一位小數（-19.0 LUFS / -1.6 dBTP / 14.3 LU），清空時顯示「—」。
2. 非同步 run / remix 採三段式單調進度條（1/3 分軌 0-60%、2/3 混音與殘響 61-85%、3/3 準備即時播放 88-100%），
   避免分軌快取命中後進度條過早停在 100%。
"""

from __future__ import annotations

from pathlib import Path

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.widgets.master_meter_panel import LufsBarWidget, MasterMeterPanelWidget
from tests.test_phase3 import _make_mini_project


def test_p5_lufs_bar_one_decimal_place(qtbot) -> None:
    lufs = LufsBarWidget("整合響度 LUFS", -36.0, -6.0, -14.0, -9.0)
    tp = LufsBarWidget("真峰值 True Peak", -24.0, 0.0, -2.0, -0.5)
    lra = LufsBarWidget("動態範圍 LRA", 0.0, 24.0, 18.0, 22.0)
    qtbot.addWidget(lufs)
    qtbot.addWidget(tp)
    qtbot.addWidget(lra)

    assert lufs.display_text == "—"
    assert tp.display_text == "—"
    assert lra.display_text == "—"

    lufs.set_value(-19.01)
    tp.set_value(-1.60)
    lra.set_value(14.32)

    assert lufs.display_text == "-19.0 LUFS"
    assert tp.display_text == "-1.6 dBTP"
    assert lra.display_text == "14.3 LU"

    lufs.clear()
    assert lufs.display_text == "—"

    panel = MasterMeterPanelWidget()
    qtbot.addWidget(panel)
    panel.lufs_bar.set_value(-18.46)
    panel.tp_bar.set_value(-1.54)
    panel.lra_bar.set_value(11.24)
    assert panel.lufs_bar.display_text == "-18.5 LUFS"
    assert panel.tp_bar.display_text == "-1.5 dBTP"
    assert panel.lra_bar.display_text == "11.2 LU"


def test_p5_three_stage_progress_bar_monotonic(qtbot, tmp_path: Path) -> None:
    proj = _make_mini_project(tmp_path)
    ws = tmp_path / "ws"
    cfg_path = tmp_path / "assets_config.json"

    session = ConsoleSession(
        workspace_dir=ws,
        host_kind="fake",
    )
    win = EunomosMainWindow(
        session=session,
        audio_backend=NullAudioBackend(),
        config_path=cfg_path,
    )
    qtbot.addWidget(win)
    win.show()

    win.execute_console_text(f'load "{proj}"')

    events: list[tuple[int, int, str]] = []
    win.task_progress.connect(lambda c, t, s: events.append((c, t, s)))

    worker = win.run_command_async("run")
    assert worker is not None
    qtbot.waitUntil(lambda: not win.is_task_running() and win.play_btn.isEnabled(), timeout=90000)

    assert len(events) >= 5, f"預期至少 5 筆三段式進度事件，實際為 {events}"
    assert all(total == 100 for _, total, _ in events)

    stage1 = [c for c, _, s in events if s.startswith("[1/3 分軌渲染]")]
    stage2 = [c for c, _, s in events if s.startswith("[2/3 混音與殘響]")]
    stage3 = [c for c, _, s in events if s.startswith("[3/3 準備即時播放]")]

    assert stage1, f"缺少階段 1 事件：{events}"
    assert stage2, f"缺少階段 2 事件：{events}"
    assert stage3, f"缺少階段 3 事件：{events}"

    assert max(stage1) <= 60, f"階段 1 不應超過 60%：{stage1}"
    assert min(stage2) > 60 and max(stage2) <= 85, f"階段 2 應落於 61..85%：{stage2}"
    assert min(stage3) >= 85 and max(stage3) == 100, f"階段 3 應落於 85..100%：{stage3}"

    pcts = [c for c, _, _ in events]
    assert pcts == sorted(pcts), f"進度百分比應單調非遞減：{pcts}"


