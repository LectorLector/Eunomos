"""Eunomos 主程式入口（支援 --worker-render 子行程自我呼叫、批次指令模式與 PySide6 桌面介面）。"""

from __future__ import annotations

import argparse
from datetime import datetime
import multiprocessing
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from eunomos import speak
from eunomos.assets.config import (
    ensure_shared_presets_dir,
    get_assets_config_path,
    get_default_workspace_dir,
    get_logs_dir,
    load_assets_config,
)
from eunomos.engine.worker import run_worker_job


def _configure_utf8_stdio() -> None:
    """確保 Windows 子行程 stdout／stderr 統一使用 UTF-8，避免 cp950 亂碼。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def write_crash_log(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: Any,
    logs_dir: Path | None = None,
) -> Path:
    """將未捕捉例外寫入本機日誌目錄並回傳日誌檔路徑。"""
    target_dir = Path(logs_dir) if logs_dir is not None else get_logs_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = target_dir / f"crash_{ts}.log"
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    log_path.write_text(tb_text, encoding="utf-8")
    return log_path


HEADLESS_FLAGS = ("--batch", "--run-script", "--fetch-models", "--worker-render", "--look-at-plugin", "--help", "-h")


def is_headless_argv(argv: list[str] | None) -> bool:
    """命令列是否為無頭模式（批次、指令檔、子行程渲染、說明）：此時錯誤只印到 stderr，不跳視窗。"""
    args = list(sys.argv[1:] if argv is None else argv)
    return any(a == f or a.startswith(f + "=") for a in args for f in HEADLESS_FLAGS)


_EXCEPTHOOK_ARGV: list[str] | None = None  # main() 設定；None 表示看 sys.argv


def install_gui_excepthook(logs_dir: Path | None = None, allow_dialog: bool | None = None) -> None:
    """安裝全域例外攔截器：於啟動最早期寫入日誌；只有 GUI 模式才跳錯誤視窗，無頭模式印到 stderr 並以非零碼結束。"""
    orig_hook = sys.excepthook

    def _hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        log_path: Path | None = None
        try:
            log_path = write_crash_log(exc_type, exc_value, exc_tb, logs_dir=logs_dir)
        except Exception:
            pass
        dialog_ok = allow_dialog if allow_dialog is not None else not is_headless_argv(_EXCEPTHOOK_ARGV)
        if not dialog_ok:
            orig_hook(exc_type, exc_value, exc_tb)
            return
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance()
            if app is None and getattr(sys, "frozen", False):
                app = QApplication(sys.argv)
            if app is not None:
                detail = f"{exc_type.__name__}: {exc_value}"
                if log_path is not None:
                    detail += f"\n\n完整錯誤日誌已寫入：\n{log_path}"
                QMessageBox.critical(None, "Eunomos 發生未預期錯誤", detail)
        except Exception:
            pass
        orig_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def resolve_workspace_dir(
    cli_workspace: str | Path | None,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """決定工作目錄：CLI 顯式參數 > 使用者設定 workspace_dir > Eunomos 資料夾裡的 cache。"""
    if cli_workspace:
        return Path(cli_workspace)
    if cfg and str(cfg.get("workspace_dir", "")).strip():
        return Path(str(cfg["workspace_dir"]).strip())
    return get_default_workspace_dir()


def _build_session(
    *,
    workspace: str | Path | None,
    host_kind: str,
    assets_config_path: Path | None = None,
):
    from eunomos.console import ConsoleSession

    ensure_shared_presets_dir()
    cfg = load_assets_config(assets_config_path)
    ws_dir = resolve_workspace_dir(workspace, cfg)
    return ConsoleSession(
        workspace_dir=ws_dir,
        host_kind=host_kind,
        projects_dir=cfg["projects_dir"],
        output_dir=cfg["output_dir"],
        presets_dir=cfg.get("presets_dir") or None,
        ffmpeg=cfg.get("ffmpeg_path") or "ffmpeg",
        vst3_instruments=cfg.get("vst3_instruments") or {},
    )


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    _configure_utf8_stdio()
    # 在 argparse 之前安裝全域例外攔截器，確保任何早期啟動錯誤也能留下日誌並提示使用者
    global _EXCEPTHOOK_ARGV
    _EXCEPTHOOK_ARGV = argv  # 無頭模式（--batch／--run-script／--help…）只印 stderr，不跳視窗
    install_gui_excepthook()

    parser = argparse.ArgumentParser(prog="eunomos", description="Eunomos")
    parser.add_argument(
        "--worker-render",
        metavar="JOB_JSON",
        help="以獨立子行程渲染單一樂器分軌任務檔",
    )
    parser.add_argument("--look-at-plugin", nargs=2, metavar=("VST3", "OUT_JSON"), help="打開一個插件，看它是樂器還是效果")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="打開視窗（不加任何參數也一樣）",
    )
    parser.add_argument(
        "--batch",
        metavar="COMMANDS",
        help="以無頭模式依序執行指令（以換行或分號分隔）",
    )
    parser.add_argument(
        "--run-script",
        metavar="SCRIPT_FILE",
        help="以無頭模式執行多行指令檔（如 commands.txt）",
    )
    parser.add_argument(
        "--fetch-models",
        action="store_true",
        help="不開視窗，下載還沒有的 AI 模型",
    )
    parser.add_argument(
        "--assets-config",
        metavar="CONFIG_JSON",
        default=None,
        help="指定設定檔路徑（預設使用settings/settings.json）",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="工作目錄（未指定時使用設定檔或 Eunomos 資料夾裡的 cache）",
    )
    parser.add_argument(
        "--host-kind",
        choices=["pedalboard", "fake"],
        default="pedalboard",
        help="插件宿主模式（本機預設 pedalboard，雲端測試可用 fake）",
    )
    args = parser.parse_args(argv)

    if args.worker_render:
        code = 0
        try:
            out = run_worker_job(args.worker_render)
            print(f"OK {out}")
        except Exception:
            traceback.print_exc(file=sys.stderr)
            code = 1
        finally:
            for stream in (sys.stdout, sys.stderr):
                try:
                    if stream is not None:
                        stream.flush()
                except Exception:
                    pass
        os._exit(code)

    if args.look_at_plugin:
        from eunomos.engine.plugin_scan import look

        look(*args.look_at_plugin)
        os._exit(0)  # 有些插件收拾時會卡住，直接結束

    if args.fetch_models:
        from eunomos.ai import fetch

        last = ""

        def show(done: int, total: int, what: str) -> None:
            nonlocal last
            line = f"{what} {100 * done // max(1, total)}%"
            if line != last:
                print(line, flush=True)
                last = line

        try:
            fetch.prepare(fetch.missing(), show, lambda: False)
        except fetch.FetchError as exc:
            print(f"[ERR] {exc}", file=sys.stderr, flush=True)
            return 1
        print("[OK] 模型都準備好了", flush=True)
        return 0

    speak.use(speak.saved_language())
    cfg_path = Path(args.assets_config) if args.assets_config else get_assets_config_path()

    if args.batch or args.run_script:
        session = _build_session(
            workspace=args.workspace,
            host_kind=args.host_kind,
            assets_config_path=cfg_path,
        )
        if args.run_script:
            text = Path(args.run_script).read_text(encoding="utf-8")
        else:
            text = str(args.batch).replace(";", "\n")
        results = session.execute_script(text)
        failed = False
        for r in results:
            prefix = "OK" if r.ok else "ERR"
            print(f"[{prefix}] {speak.tr(r.message)}")
            if not r.ok:
                failed = True
        return 1 if failed else 0

    if args.gui or argv == [] or (argv is None and len(sys.argv) == 1):
        from PySide6.QtWidgets import QApplication, QMessageBox

        from eunomos.gui import EunomosMainWindow

        app = QApplication(sys.argv)
        if speak.english():
            from eunomos.gui.speak_qt import use_english

            use_english()
        from PySide6.QtGui import QIcon

        from eunomos.gui.theme.loader import get_bundled_theme_dir

        # 打包後 __file__ 不在 eunomos 資料夾裡，所以從主題資料夾找
        app.setWindowIcon(QIcon(str(get_bundled_theme_dir() / "app_icon.png")))
        ensure_shared_presets_dir()

        try:
            session = _build_session(
                workspace=args.workspace,
                host_kind=args.host_kind,
                assets_config_path=cfg_path,
            )
        except Exception as exc:
            log_path = write_crash_log(type(exc), exc, exc.__traceback__)
            QMessageBox.critical(
                None,
                "無法建立工作區目錄",
                f"工作區初始化失敗：{exc}\n\n"
                f"請確認目錄權限，或在「設定」中改用其他可寫入的資料夾。\n"
                f"錯誤日誌：{log_path}",
            )
            return 1

        win = EunomosMainWindow(session=session, config_path=cfg_path)
        win.show()
        win.offer_autosave_restore()
        code = app.exec()
        if win.stuck:
            os._exit(code)
        return code

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
