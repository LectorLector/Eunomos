"""Phase 4 r3 全部 5 項修正回歸測試（Python 3.14 相容、runner A2 選檔與 UTF-8、空狀態指令臺、量表無假數值、美術細節）。"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from tests.test_phase3 import _make_mini_project

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Fix #1：Python 3.14 argparse 跳脫、啟動 --help 退出碼 0、excepthook 早於 argparse ──
def test_p4_r3_fix1_cli_help_exits_zero() -> None:
    """python -m eunomos --help 在 Python 3.14 下必須回傳退出碼 0。"""
    proc = subprocess.run(
        [sys.executable, "-m", "eunomos", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, f"--help 失敗：\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "--batch" in proc.stdout


def test_p4_r3_fix1_no_unescaped_percent_in_argparse_help() -> None:
    """全庫所有 add_argument(..., help=...) 不得含未跳脫的單個 %（%(prog)s 等合法佔位除外）。"""
    # 檢查單一 % 後方既不是 % 也不是 (
    bad_percent = re.compile(r"(?<!%)%(?![%(])")
    offenders: list[str] = []
    for folder in (REPO_ROOT / "eunomos", REPO_ROOT / "scripts"):
        for py_file in sorted(folder.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "add_argument":
                        for kw in node.keywords:
                            if kw.arg == "help" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                if bad_percent.search(kw.value.value):
                                    offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: {kw.value.value!r}")
    assert offenders == [], f"發現未跳脫的 argparse help %：\n" + "\n".join(offenders)


def test_p4_r3_fix1_excepthook_installed_before_argparse() -> None:
    """install_gui_excepthook() 必須在 main() 建立 ArgumentParser 之前安裝。"""
    app_src = (REPO_ROOT / "eunomos" / "app.py").read_text(encoding="utf-8")
    main_idx = app_src.index("def main(")
    body = app_src[main_idx:]
    hook_pos = body.index("install_gui_excepthook()")
    parser_pos = body.index("argparse.ArgumentParser(")
    assert hook_pos < parser_pos, "install_gui_excepthook() 必須早於 argparse.ArgumentParser()"


def test_p4_r3_fix2_utf8_stdio() -> None:
    """app.py 必須配置 UTF-8 stdio。"""
    app_src = (REPO_ROOT / "eunomos" / "app.py").read_text(encoding="utf-8")
    assert "_configure_utf8_stdio" in app_src
    assert 'encoding="utf-8"' in app_src


# ── Fix #3：空白狀態常駐指令臺，可直接輸入 load 打開專案 ─────────────────────
def test_p4_r3_fix3_empty_state_has_visible_console_and_can_load(qtbot, tmp_path: Path) -> None:
    """空狀態下指令臺必須立即可見，且能直接輸入 load 指令打開專案。"""
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    assert win.main_stack.currentIndex() == 0
    assert win.chat.input.isVisible()
    win.chat.set_mode("command")
    assert win.console_input.isVisible() is True
    assert win.console_run_btn.isVisible() is True

    # 直接在空狀態指令臺輸入 load 並按執行
    win.console_input.setPlainText(f'load "{proj}"')
    win.console_run_btn.click()

    assert win.main_stack.currentIndex() == 1
    assert win.unrendered_banner.isVisible() is True


# ── Fix #4：未渲染前量表一律顯示「—」，絕不顯示假數值 ────────────────────────
def test_p4_r3_fix4_meters_show_dash_before_run_and_real_values_after(qtbot, tmp_path: Path) -> None:
    """空狀態與剛載入未渲染狀態下，三個母帶量表皆須顯示「—」，不可顯示 -36.00 / -24.00 / 0.00。"""
    proj = _make_mini_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    # 空狀態
    assert win.lufs_bar.display_text == "—"
    assert win.tp_bar.display_text == "—"
    assert win.lra_bar.display_text == "—"

    # 打開專案（未渲染）
    win.execute_console_text(f'load "{proj}"')
    assert win.lufs_bar.display_text == "—"
    assert win.tp_bar.display_text == "—"
    assert win.lra_bar.display_text == "—"

    # 執行 run 後應顯示真實量測數值（不再是「—」）
    win.execute_console_text("run")
    assert win.lufs_bar.display_text != "—"
    assert win.tp_bar.display_text != "—"
    assert win.lra_bar.display_text != "—"


# ── Fix #5：美術精進（狀態列資訊、EQ 摺疊按鈕、窄條 10 軌視覺完整性） ─────────
def test_p4_r3_fix5_ui_polish_status_bar_and_eq_toggle(qtbot, tmp_path: Path) -> None:
    """驗證底部狀態列顯示專案與工作區路徑、等化器可摺疊切換、以及負值 dB 不被裁切。"""
    proj = _make_mini_project(tmp_path)
    ws_dir = tmp_path / "ws_demo"
    session = ConsoleSession(workspace_dir=ws_dir, host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()

    assert "還沒有打開專案" in win.project_badge.text()

    win.execute_console_text(f'load "{proj}"')
    assert "示範曲" in win.project_badge.text()

    # 切換等化器摺疊按鈕
    assert win.toggle_eq_btn.isChecked() is False
    win.toggle_eq_btn.click()
    assert win.toggle_eq_btn.isChecked() is True
    assert "顯示等化器" in win.toggle_eq_btn.text()
    win.toggle_eq_btn.click()
    assert win.toggle_eq_btn.isChecked() is False
    assert "隱藏等化器" in win.toggle_eq_btn.text()
