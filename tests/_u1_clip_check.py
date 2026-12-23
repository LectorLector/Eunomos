"""U1.7 輔助腳本：在真實字型的平台上量 1280×720 下每個 QLabel／QPushButton 的文字是否被截斷。

offscreen 平台沒有真實字型（每個字都量成一個 em 寬），量不準，所以由 tests/test_u1_layout.py 以子行程呼叫本檔，
Windows 上用原生平台（視窗移到螢幕外）。輸出最後一行為 JSON。
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QLineEdit, QPushButton, QWidget  # noqa: E402


def clipped_widgets(root) -> list[str]:
    bad: list[str] = []
    for w in list(root.findChildren(QLabel)) + list(root.findChildren(QPushButton)):
        if not w.isVisibleTo(root) or not w.isVisible():
            continue
        text = w.text()
        if not text or w.width() <= 0:
            continue
        fm = w.fontMetrics()
        f0 = w.font()
        name = f"{type(w).__name__}#{w.objectName()}『{text}』 w={w.width()} h={w.height()} font={f0.family()}/{f0.pixelSize()}px/{f0.pointSizeF()}pt"
        if isinstance(w, QLabel):
            if w.textFormat() == Qt.TextFormat.RichText:
                continue
            cr = w.contentsRect()
            if w.wordWrap():
                need_h = fm.boundingRect(0, 0, cr.width(), 10000, int(Qt.TextFlag.TextWordWrap), text).height()
                if need_h > cr.height() + 1:
                    bad.append(f"{name} 換行後需 {need_h}px 高、只有 {cr.height()}px")
            else:
                need = fm.horizontalAdvance(text)
                if need > cr.width() + 1:
                    bad.append(f"{name} 文字需 {need}px、可用 {cr.width()}px")
                if fm.height() > cr.height() + 2:
                    bad.append(f"{name} 字高 {fm.height()}px、可用 {cr.height()}px")
        else:
            need = fm.horizontalAdvance(text)
            if need > w.width() - 2:
                bad.append(f"{name} 文字需 {need}px、按鈕寬 {w.width()}px")
            if fm.height() > w.height():
                bad.append(f"{name} 字高 {fm.height()}px、按鈕高 {w.height()}px")
    return bad




def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="cdaw_clip_"))
    os.environ["EUNOMOS_CONFIG_DIR"] = str(tmp / "cfg")
    os.environ["EUNOMOS_DATA_DIR"] = str(tmp / "data")
    from eunomos import speak

    speak.use("en" if "en" in sys.argv else "zh")
    app = QApplication(sys.argv)
    from eunomos.console import ConsoleSession
    from eunomos.gui import EunomosMainWindow, NullAudioBackend
    from tests.test_phase3 import _make_mini_project

    proj = _make_mini_project(tmp)
    session = ConsoleSession(workspace_dir=tmp / "ws", host_kind="fake")
    w = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp / "cfg.json")
    w.resize(1280, 720)
    w.move(QPoint(-4000, 0))
    w.show()

    def settle() -> None:
        for _ in range(5):
            app.processEvents()

    out: dict = {}
    settle()
    out["empty"] = clipped_widgets(w)
    w.execute_console_text(f'load "{proj}"')
    w.execute_console_text("run")
    settle()
    out["size"] = [w.width(), w.height()]
    for mode in ("dark", "light"):
        w.theme_manager.set_mode(mode, persist=False)
        settle()
        out[mode] = clipped_widgets(w)
    w.open_piano_roll(session.recipe["tracks"][0]["id"])
    roll = w._open_piano_rolls[-1]
    roll.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    roll.show()
    settle()
    out["roll"] = clipped_widgets(roll)
    own = sorted([session.recipe["project"]["name"], *(x["name"] for x in session.recipe["sections"])], key=len, reverse=True)  # 使用者取的名字不翻
    out["han"] = sorted({t for x in w.findChildren(QWidget) + roll.findChildren(QWidget) for t in (x.toolTip(), x.text() if isinstance(x, (QLabel, QAbstractButton)) else "", x.placeholderText() if isinstance(x, QLineEdit) else "")
                         if speak.HAN.search(re.sub("|".join(map(re.escape, own)), "", t))} if speak.english() else [])
    out["platform"] = app.platformName()
    print("RESULT_JSON " + json.dumps(out, ensure_ascii=False))
    w.close()


if __name__ == "__main__":
    main()
