"""終端機元件（TerminalPanel）：取代舊的「指令主控台」。

功能：`Eunomos › ` 提示符、語法上色（輸入與歷史回顯）、Tab 補全＋行內灰字預覽、↑↓ 歷史與 Ctrl+R 反向搜尋、
Ctrl+K 指令面板、滑鼠動作回顯、長工作進度行與 Ctrl+C 取消。顏色全部由 ThemeManager 的 tokens 提供並即時換色。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QPainter,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eunomos.gui.terminal_logic import (
    MOUSE_PREFIX,
    PALETTE,
    PROMPT,
    History,
    TermContext,
    complete,
    palette_filter,
    result_number_spans,
    tokenize_spans,
)

CONT_PREFIX = "  … "
OK_PREFIX = "  ✓ "
ERR_PREFIX = "  ✗ "
WARN_PREFIX = "  ! "
INFO_PREFIX = "  · "
PROGRESS_PREFIX = "  ▸ "

_FALLBACK_COLORS = {
    "term": "#0f0e0d", "text": "#ece6dc", "muted": "#958c80", "line": "#2c2925", "well": "#262320",
    "accent": "#e46a3d", "ok": "#5fbf7a", "warn": "#e0b44a", "clip": "#e5484d", "num": "#8fb4ff",
    "str": "#a9c98a", "sel": "#2e2a25", "panel": "#171614",
    "group_keys": "#7f9cf0", "group_strings": "#4fbfae", "group_winds": "#e0ac4c", "group_perc": "#c189d6",
}
_FALLBACK_MONO = '"Cascadia Mono", "Consolas", "JetBrains Mono", "DejaVu Sans Mono", monospace'


def _families(css_list: str) -> list[str]:
    out = []
    for part in css_list.split(","):
        p = part.strip().strip("\"'")
        if p and p.lower() not in ("monospace", "sans-serif", "serif"):
            out.append(p)
    return out


class _TermHighlighter(QSyntaxHighlighter):
    """輸入框（mode='input'）與輸出區（mode='log'）共用的上色器。"""

    def __init__(self, document, panel: "TerminalPanel", mode: str) -> None:
        super().__init__(document)
        self.panel = panel
        self.mode = mode

    def _fmt(self, color: str, bold: bool = False) -> QTextCharFormat:
        f = QTextCharFormat()
        f.setForeground(QColor(color))
        if bold:
            f.setFontWeight(QFont.Weight.Bold)
        return f

    def _cmd(self, text: str, offset: int) -> None:
        p = self.panel
        for sp in tokenize_spans(text, p.ctx):
            n = sp.end - sp.start
            if sp.kind == "verb":
                self.setFormat(offset + sp.start, n, self._fmt(p.color("text"), True))
            elif sp.kind in ("track", "group"):
                self.setFormat(offset + sp.start, n, self._fmt(p.color("group_" + sp.key)))
            elif sp.kind == "num":
                self.setFormat(offset + sp.start, n, self._fmt(p.color("num")))
            elif sp.kind == "str":
                self.setFormat(offset + sp.start, n, self._fmt(p.color("str")))
            elif sp.kind == "comment":
                self.setFormat(offset + sp.start, n, self._fmt(p.color("muted")))

    def highlightBlock(self, text: str) -> None:
        p = self.panel
        if self.mode == "input":
            self._cmd(text, 0)
            return
        if text.startswith(PROMPT):
            self.setFormat(0, len(PROMPT), self._fmt(p.color("accent")))
            self._cmd(text[len(PROMPT):], len(PROMPT))
        elif text.startswith(MOUSE_PREFIX):
            self.setFormat(0, len(MOUSE_PREFIX), self._fmt(p.color("muted")))
            self._cmd(text[len(MOUSE_PREFIX):], len(MOUSE_PREFIX))
        elif text.startswith(CONT_PREFIX):
            self.setFormat(0, len(CONT_PREFIX), self._fmt(p.color("muted")))
            self._cmd(text[len(CONT_PREFIX):], len(CONT_PREFIX))
        elif text.startswith(OK_PREFIX):
            self.setFormat(0, len(text), self._fmt(p.color("muted")))
            self.setFormat(2, 1, self._fmt(p.color("ok")))
            for sp in result_number_spans(text[len(OK_PREFIX):]):
                self.setFormat(len(OK_PREFIX) + sp.start, sp.end - sp.start, self._fmt(p.color("num")))
        elif text.startswith(ERR_PREFIX):
            self.setFormat(0, len(text), self._fmt(p.color("clip")))
        elif text.startswith(WARN_PREFIX):
            self.setFormat(0, len(text), self._fmt(p.color("warn")))
        elif text.startswith(INFO_PREFIX) or text.startswith("^C"):
            self.setFormat(0, len(text), self._fmt(p.color("warn") if text.startswith("^C") else p.color("muted")))
        elif text.startswith(PROGRESS_PREFIX):
            self.setFormat(0, len(text), self._fmt(p.color("accent")))


class TerminalLog(QPlainTextEdit):
    """輸出區：唯讀；沒有選取文字時按 Ctrl+C 代表「取消長工作」。"""

    def __init__(self, panel: "TerminalPanel") -> None:
        super().__init__()
        self.panel = panel

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() == Qt.Key.Key_C and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if self.textCursor().hasSelection():
                self.copy()
            else:
                self.panel.request_cancel()
            return
        super().keyPressEvent(e)

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride and isinstance(e, QKeyEvent):
            if e.key() == Qt.Key.Key_C and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
                e.accept()
                return True
        return super().event(e)


class TerminalInput(QPlainTextEdit):
    """單行提示符輸入（貼上多行時自動長高，Enter 一次執行整份）。含行內灰字預覽。"""

    def __init__(self, panel: "TerminalPanel") -> None:
        super().__init__()
        self.panel = panel
        self.ghost = ""
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTabChangesFocus(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(0)
        self.document().contentsChanged.connect(self._fit_height)
        self._fit_height()

    def _fit_height(self) -> None:
        lines = max(1, min(6, self.document().blockCount()))
        fm = QFontMetrics(self.font())
        self.setFixedHeight(lines * fm.lineSpacing() + 4)

    def setFont(self, f: QFont) -> None:  # noqa: N802
        super().setFont(f)
        self._fit_height()

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride and isinstance(e, QKeyEvent):
            if e.modifiers() & Qt.KeyboardModifier.ControlModifier and e.key() in (
                Qt.Key.Key_K, Qt.Key.Key_R, Qt.Key.Key_C, Qt.Key.Key_G,
            ):
                e.accept()
                return True
        return super().event(e)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if not self.panel.handle_input_key(e):
            super().keyPressEvent(e)

    def insertFromMimeData(self, source) -> None:  # noqa: N802
        if source.hasText():
            self.insertPlainText(source.text().replace("\r\n", "\n").replace("\r", "\n"))
        else:
            super().insertFromMimeData(source)

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self.ghost and self.document().blockCount() == 1:
            r = self.cursorRect(self.textCursor())
            p = QPainter(self.viewport())
            p.setFont(self.font())
            p.setPen(QColor(self.panel.color("muted")))
            p.drawText(r.x(), r.y() + QFontMetrics(self.font()).ascent(), self.ghost)
            p.end()

    def focusInEvent(self, e) -> None:  # noqa: N802
        super().focusInEvent(e)
        self.panel.prompt_label.update()


class CommandPalette(QDialog):
    """Ctrl+K 指令面板：模糊搜尋指令與一行中文說明，選了就把樣板填進提示符。"""

    chosen = Signal(str)

    def __init__(self, panel: "TerminalPanel") -> None:
        super().__init__(panel, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("CommandPalette")
        c = panel.color
        self.setStyleSheet(
            f"QDialog#CommandPalette{{background:{c('panel')};border:1px solid {c('line')};}}"
            f"QLineEdit{{background:{c('well')};color:{c('text')};border:1px solid {c('line')};border-radius:2px;"
            f"padding:3px 6px;font-family:{panel.mono_css};}}"
            f"QListWidget{{background:{c('term')};color:{c('text')};border:none;font-family:{panel.mono_css};outline:0;}}"
            f"QListWidget::item{{padding:3px 6px;}}"
            f"QListWidget::item:selected{{background:{c('sel')};color:{c('text')};}}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("搜尋指令或說明…")
        self.list = QListWidget()
        lay.addWidget(self.filter_edit)
        lay.addWidget(self.list, 1)
        self.filter_edit.textChanged.connect(self._refresh)
        self.filter_edit.installEventFilter(self)
        self.list.itemActivated.connect(lambda _i: self.accept_current())
        self.list.itemClicked.connect(lambda _i: self.accept_current())
        self._refresh("")
        self.resize(640, 300)

    def _refresh(self, q: str) -> None:
        self.list.clear()
        for tpl, desc in palette_filter(q, PALETTE):
            it = QListWidgetItem(f"{tpl}    — {desc}")
            it.setData(Qt.ItemDataRole.UserRole, tpl)
            self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        if obj is self.filter_edit and ev.type() == QEvent.Type.KeyPress:
            k = ev.key()
            if k in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                row = self.list.currentRow() + (1 if k == Qt.Key.Key_Down else -1)
                self.list.setCurrentRow(max(0, min(self.list.count() - 1, row)))
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.accept_current()
                return True
            if k == Qt.Key.Key_Escape:
                self.close()
                return True
        return super().eventFilter(obj, ev)

    def accept_current(self) -> None:
        it = self.list.currentItem()
        if it is None:
            return
        tpl = str(it.data(Qt.ItemDataRole.UserRole))
        self.close()
        self.chosen.emit(tpl)


class TerminalPanel(QFrame):
    """底部終端機。相容舊 CommandConsoleWidget 的屬性與訊號。"""

    run_script_requested = Signal(str)
    undo_requested = Signal()
    check_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None, theme_manager: Any | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CommandConsole")  # 舊名稱（既有測試依賴）；內層 TerminalPanel 負責配色
        self.theme_manager = theme_manager
        self.ctx = TermContext()
        self.history = History()
        self.busy = False
        self.palette: CommandPalette | None = None
        self._progress_active = False
        self._progress_text = ""
        self._cycle: dict | None = None
        self._rs_active = False
        self._rs_query = ""
        self._rs_idx: int | None = None
        self._rs_saved = ""
        self._colors: dict[str, str] = dict(_FALLBACK_COLORS)
        self.mono_css = _FALLBACK_MONO
        self._font_px = 12

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.inner = QFrame()
        self.inner.setObjectName("TerminalPanel")
        outer.addWidget(self.inner)
        lay = QVBoxLayout(self.inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # 標頭列
        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(18, 8, 18, 6)
        hl.setSpacing(8)
        self.hdr_title = QLabel("指令")
        self.hdr_history = QLabel("歷史 0")
        self.hdr_hint = QLabel("Ctrl+K 指令面板")
        for w in (self.hdr_title, self.hdr_history, self.hdr_hint):
            hl.addWidget(w)
        hl.addStretch(1)
        self.console_run_btn = QPushButton("執行")
        self.console_run_btn.setObjectName("ConsoleRunBtn")
        self.undo_btn = QPushButton("復原")
        self.undo_btn.setObjectName("ConsoleUndoBtn")
        self.check_btn = QPushButton("檢查")
        self.check_btn.setObjectName("ConsoleCheckBtn")
        for b in (self.console_run_btn, self.undo_btn, self.check_btn):
            b.setProperty("role", "tool")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            hl.addWidget(b)
        self.console_run_btn.clicked.connect(self._on_run_clicked)
        self.undo_btn.clicked.connect(self.undo_requested.emit)
        self.check_btn.clicked.connect(self.check_requested.emit)
        lay.addWidget(hdr)

        self.console_log = TerminalLog(self)
        self.console_log.setObjectName("ConsoleLog")
        self.console_log.setReadOnly(True)
        self.console_log.setMinimumHeight(48)
        self.console_log.setFrameShape(QFrame.Shape.NoFrame)
        self.console_log.setMaximumBlockCount(5000)
        lay.addWidget(self.console_log, 1)

        row = self.input_row = QWidget()  # 對話欄會把這一列搬進輸入框的凹槽裡
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 2, 0, 6)
        rl.setSpacing(0)
        self.prompt_label = QLabel(PROMPT)
        self.prompt_label.setObjectName("TerminalPrompt")
        self.prompt_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.console_input = TerminalInput(self)
        self.console_input.setObjectName("ConsoleInput")
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("TerminalHint")
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        rl.addWidget(self.prompt_label)
        rl.addWidget(self.console_input, 1)
        rl.addSpacing(12)
        rl.addWidget(self.hint_label)
        lay.addWidget(row)

        self._log_hl = _TermHighlighter(self.console_log.document(), self, "log")
        self._in_hl = _TermHighlighter(self.console_input.document(), self, "input")
        self.console_input.textChanged.connect(self._on_text_changed)
        self.console_input.setPlaceholderText("")
        self.setFocusProxy(self.console_input)

        self.apply_theme()
        if theme_manager is not None:
            theme_manager.theme_reloaded.connect(lambda _t=None: self.apply_theme())
        self._update_hint()

    # ── 主題 ────────────────────────────────────────────────────────────
    def color(self, key: str) -> str:
        return self._colors.get(key) or _FALLBACK_COLORS.get(key, "#888888")

    def apply_theme(self) -> None:
        tm = self.theme_manager
        if tm is not None:
            cols = (tm.tokens or {}).get("colors") or {}
            self._colors = {**_FALLBACK_COLORS, **{k: str(v) for k, v in cols.items()}}
            self.mono_css = str((tm.tokens.get("fonts") or {}).get("mono", _FALLBACK_MONO))
            sizes = tm.tokens.get("font_sizes") or {}
            try:
                self._font_px = int(sizes.get("md", 12))
            except (TypeError, ValueError):
                self._font_px = 12
        c = self.color
        font = QFont()
        font.setFamilies(_families(self.mono_css) or ["Consolas"])
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPixelSize(self._font_px)
        self.console_log.setFont(font)
        self.console_input.setFont(font)
        self.prompt_label.setFont(font)
        self.hint_label.setFont(font)
        small = QFont(font)
        small.setPixelSize(11)
        small.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        for w in (self.hdr_title, self.hdr_history, self.hdr_hint):
            w.setFont(small)
        pad = "padding:2px 14px;"
        self.console_log.setStyleSheet(
            f"QPlainTextEdit{{background:transparent;color:{c('text')};border:none;{pad}"
            f"selection-background-color:{c('sel')};selection-color:{c('text')};}}"
        )
        self.console_input.setStyleSheet(
            f"QPlainTextEdit{{background:transparent;color:{c('text')};border:none;padding:0;"
            f"selection-background-color:{c('sel')};selection-color:{c('text')};}}"
        )
        self.prompt_label.setStyleSheet(f"color:{c('accent')};background:transparent;")
        self.hint_label.setStyleSheet(f"color:{c('muted')};background:transparent;")
        self.hdr_title.setStyleSheet(f"color:{c('text')};font-weight:bold;background:transparent;")
        self.hdr_history.setStyleSheet(f"color:{c('muted')};background:transparent;")
        self.hdr_hint.setStyleSheet(f"color:{c('muted')};background:transparent;")
        self._log_hl.rehighlight()
        self._in_hl.rehighlight()
        self.console_input.viewport().update()

    # ── 專案資訊 / 歷史檔 ───────────────────────────────────────────────
    def set_project(self, recipe: dict | None) -> None:
        old = self.ctx
        if self.theme_manager is not None and hasattr(self.theme_manager, "group_colors"):
            old.group_colors = self.theme_manager.group_colors  # 與混音台／編曲共用同一份群組色對應
        self.ctx = TermContext.from_recipe(recipe, old)
        if (old.track_ids, old.track_groups, old.groups) != (self.ctx.track_ids, self.ctx.track_groups, self.ctx.groups):
            self._log_hl.rehighlight()
            self._in_hl.rehighlight()
        self._update_hint()

    def set_history_path(self, path: Path | str | None) -> None:
        self.history.set_path(Path(path) if path else None)
        self.hdr_history.setText(f"歷史 {len(self.history.items)}")

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self._update_hint()

    def focus_input(self) -> None:
        self.console_input.setFocus()

    # ── 輸出 ────────────────────────────────────────────────────────────
    def _remove_progress_block(self) -> None:
        if not self._progress_active:
            return
        cur = self.console_log.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
        cur.removeSelectedText()
        cur.deletePreviousChar()  # 移除前一行的換行
        self._progress_active = False

    def _append_raw(self, text: str) -> None:
        had = self._progress_active
        if had:
            self._remove_progress_block()
        self.console_log.appendPlainText(text)
        if had:
            self.console_log.appendPlainText(self._progress_text)
            self._progress_active = True

    def append_line(self, text: str) -> None:
        for ln in str(text).splitlines() or [""]:
            self._append_raw(ln)

    def append_log(self, text: str) -> None:
        """相容舊介面：把 `[OK] ...` 等舊式日誌轉成 ✓／✗ 結果行。"""
        s = str(text)
        for ln in s.splitlines() or [""]:
            m = re.match(r"^\[(OK|ERR|WARN|INFO)\]\s*(.*)$", ln)
            if m:
                tag, body = m.group(1), m.group(2)
                pre = {"OK": OK_PREFIX, "ERR": ERR_PREFIX, "WARN": WARN_PREFIX, "INFO": INFO_PREFIX}[tag]
                self._append_raw(pre + body)
            else:
                self._append_raw(INFO_PREFIX + ln if ln else "")

    def echo_typed(self, text: str) -> None:
        for i, ln in enumerate(text.splitlines()):
            self._append_raw((PROMPT if i == 0 else CONT_PREFIX) + ln)

    def echo_mouse(self, script: str) -> None:
        for ln in script.splitlines():
            if ln.strip():
                self._append_raw(MOUSE_PREFIX + ln.strip())

    # 進度行
    def show_progress(self, cur: int, total: int, text: str) -> None:
        total = max(1, int(total))
        frac = max(0.0, min(1.0, float(cur) / total))
        n = int(round(frac * 20))
        line = f"{PROGRESS_PREFIX}{'█' * n}{'░' * (20 - n)} {int(frac * 100):3d}%  {text}"
        self._progress_text = line
        if not self._progress_active:
            self.console_log.appendPlainText(line)
            self._progress_active = True
            return
        cur_c = self.console_log.textCursor()
        cur_c.movePosition(QTextCursor.MoveOperation.End)
        cur_c.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
        cur_c.insertText(line)

    def begin_progress(self, label: str = "") -> None:
        self.show_progress(0, 100, label or "開始…")

    def end_progress(self) -> None:
        self._remove_progress_block()

    @property
    def progress_active(self) -> bool:
        return self._progress_active

    # ── 提交 ────────────────────────────────────────────────────────────
    def _on_run_clicked(self) -> None:
        self.submit()

    def submit(self) -> None:
        text = self.console_input.toPlainText().strip()
        if not text:
            return
        self._rs_active = False
        self.console_input.clear()
        self.history.add(text)
        self.hdr_history.setText(f"歷史 {len(self.history.items)}")
        if text.lower() in ("clear", "cls"):
            self.console_log.clear()
            self._progress_active = False
            return
        self.echo_typed(text)
        self.run_script_requested.emit(text)

    def request_cancel(self) -> None:
        if self.busy:
            self._append_raw("^C 已要求取消，等待目前步驟收尾…")
            self.cancel_requested.emit()

    # ── 鍵盤 ────────────────────────────────────────────────────────────
    def handle_input_key(self, e: QKeyEvent) -> bool:
        k = e.key()
        mods = e.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        inp = self.console_input
        if k in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta, Qt.Key.Key_AltGr):
            return False  # 單獨的修飾鍵不處理
        if self._rs_active and self._rs_key(e):
            return True
        if ctrl and k == Qt.Key.Key_K:
            self.open_palette()
            return True
        if ctrl and k == Qt.Key.Key_R:
            self._rs_start()
            return True
        if ctrl and k == Qt.Key.Key_C:
            if inp.textCursor().hasSelection():
                inp.copy()
            elif self.busy:
                self.request_cancel()
            else:
                inp.clear()
            return True
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if mods & Qt.KeyboardModifier.ShiftModifier:
                inp.insertPlainText("\n")
            else:
                self.submit()
            return True
        if k == Qt.Key.Key_Tab and not ctrl:
            self._on_tab()
            return True
        if k == Qt.Key.Key_Right and inp.ghost and not mods:
            cur = inp.textCursor()
            if cur.atEnd() and not cur.hasSelection():
                self._on_tab()
                return True
        if k == Qt.Key.Key_Up and not mods:
            if inp.textCursor().blockNumber() == 0:
                prev = self.history.prev(inp.toPlainText())
                if prev is not None:
                    self._set_input(prev)
                return True
        if k == Qt.Key.Key_Down and not mods:
            if inp.textCursor().blockNumber() == inp.document().blockCount() - 1:
                nxt = self.history.next()
                if nxt is not None:
                    self._set_input(nxt)
                return True
        if k == Qt.Key.Key_Escape:
            if self.palette is not None:
                self.palette.close()
            return True
        return False

    def _set_input(self, text: str) -> None:
        self.console_input.setPlainText(text)
        c = self.console_input.textCursor()
        c.movePosition(QTextCursor.MoveOperation.End)
        self.console_input.setTextCursor(c)

    # Tab 補全
    def _single_line_text(self) -> str | None:
        t = self.console_input.toPlainText()
        return None if "\n" in t else t

    def _on_tab(self) -> None:
        text = self._single_line_text()
        if text is None:
            return
        cyc = self._cycle
        if cyc is not None and cyc["text"] == text and len(cyc["cands"]) > 1:
            cyc["idx"] = (cyc["idx"] + 1) % len(cyc["cands"])
            new = cyc["head"] + cyc["cands"][cyc["idx"]]
            cyc["text"] = new
            self._apply_completed(new)
            return
        comp = complete(text, self.ctx)
        if not comp.candidates:
            return
        head = text[: comp.start]
        new = head + comp.candidates[0]
        self._cycle = {"text": new, "head": head, "cands": comp.candidates, "idx": 0, "labels": comp.labels}
        self._apply_completed(new)

    def _apply_completed(self, new: str) -> None:
        cyc = self._cycle
        self._cycle_applying = True
        self._set_input(new)
        self._cycle_applying = False
        self._cycle = cyc
        self._update_hint()

    def _on_text_changed(self) -> None:
        text = self.console_input.toPlainText()
        if self._cycle is not None and self._cycle["text"] != text:
            self._cycle = None
        self._update_hint()

    def _update_hint(self) -> None:
        inp = self.console_input
        inp.ghost = ""
        if self._rs_active:
            m = self.history.items[self._rs_idx] if self._rs_idx is not None else ""
            fail = "" if (self._rs_idx is not None or not self._rs_query) else "（無符合）"
            self.hint_label.setText(f"反向搜尋 `{self._rs_query}`{fail}")
            inp.viewport().update()
            return
        if self.busy:
            self.hint_label.setText("Ctrl+C 取消工作")
            inp.viewport().update()
            return
        text = self._single_line_text()
        if text is None or not text.strip():
            self.hint_label.setText("Tab 補全 · ↑↓ 歷史")
            inp.viewport().update()
            return
        cyc = self._cycle
        if cyc is not None and cyc["text"] == text:
            labs = cyc["labels"]
            self.hint_label.setText(f"Tab 補全 · {len(labs)} 個符合：" + "  ".join(labs[:3]))
            inp.viewport().update()
            return
        comp = complete(text, self.ctx)
        if not comp.candidates:
            self.hint_label.setText("Tab 補全 · ↑↓ 歷史")
            inp.viewport().update()
            return
        cur = text[comp.start:]
        first = comp.candidates[0]
        if first.lower().startswith(cur.lower()) and len(first) > len(cur):
            inp.ghost = first[len(cur):]
        self.hint_label.setText(
            f"Tab 補全 · {len(comp.candidates)} 個符合：" + "  ".join(comp.labels[:3])
        )
        inp.viewport().update()

    # 反向搜尋
    def _rs_start(self) -> None:
        if not self._rs_active:
            self._rs_active = True
            self._rs_query = ""
            self._rs_idx = None
            self._rs_saved = self.console_input.toPlainText()
        else:
            self._rs_older()
        self._update_hint()

    def _rs_older(self) -> None:
        i = self.history.search(self._rs_query, self._rs_idx)
        if i is not None:
            self._rs_idx = i
            self._set_input(self.history.items[i])

    def _rs_exit(self, accept: bool) -> None:
        self._rs_active = False
        if not accept:
            self._set_input(self._rs_saved)
        else:
            self.history.reset_cursor()
        self._update_hint()

    def _rs_key(self, e: QKeyEvent) -> bool:
        k = e.key()
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if ctrl and k == Qt.Key.Key_R:
            self._rs_older()
            self._update_hint()
            return True
        if k == Qt.Key.Key_Escape or (ctrl and k in (Qt.Key.Key_G, Qt.Key.Key_C)):
            self._rs_exit(False)
            return True
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._rs_exit(True)
            return True
        if k == Qt.Key.Key_Backspace:
            self._rs_query = self._rs_query[:-1]
            self._rs_idx = None
            i = self.history.search(self._rs_query) if self._rs_query else None
            if i is not None:
                self._rs_idx = i
                self._set_input(self.history.items[i])
            self._update_hint()
            return True
        t = e.text()
        if t and t.isprintable() and not ctrl:
            self._rs_query += t
            start = None if self._rs_idx is None else self._rs_idx + 1
            i = self.history.search(self._rs_query, start)
            if i is not None:
                self._rs_idx = i
                self._set_input(self.history.items[i])
            self._update_hint()
            return True
        self._rs_exit(True)  # 其他按鍵：接受目前結果並照常處理
        return False

    # 指令面板
    def open_palette(self) -> CommandPalette:
        if self.palette is not None:
            self.palette.close()
        pal = CommandPalette(self)
        pal.chosen.connect(self.insert_template)
        self.palette = pal
        g = self.console_input.mapToGlobal(self.console_input.rect().topLeft())
        pal.move(g.x(), max(0, g.y() - pal.height() - 4))
        pal.show()
        pal.filter_edit.setFocus()
        return pal

    def insert_template(self, tpl: str) -> None:
        self._set_input(tpl)
        self.console_input.setFocus()
        m = re.search(r"<[^>]*>", tpl)
        if m:
            c = self.console_input.textCursor()
            c.setPosition(m.start())
            c.setPosition(m.end(), QTextCursor.MoveMode.KeepAnchor)
            self.console_input.setTextCursor(c)
