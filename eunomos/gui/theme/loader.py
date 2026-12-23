"""Eunomos 設計 Token 與可替換 QSS 主題載入器。

架構說明：
- 所有顏色、字體、字級、圓角、間距、邊框集中於 `tokens.json`，並透過 `default.qss`
  範本中的 `{{section.key}}` 佔位符產生最終樣式表。
- 支援開發環境與 PyInstaller `--onedir` 凍結環境（透過 `get_resource_path` 解析）。
- 支援使用者覆寫目錄（`%APPDATA%/Eunomos/theme/`）與執行期熱重載（`theme reload`
  或選用 `QFileSystemWatcher`）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QDir, QFileSystemWatcher, QObject, Signal
from PySide6.QtGui import QFont, QColor, QFontDatabase, QGuiApplication, QPixmap
from PySide6.QtWidgets import QWidget

from eunomos.assets.config import get_config_dir, get_resource_path
from eunomos.gui.terminal_logic import GroupColors
from eunomos.assets.ui_settings import load_theme_mode, normalize_theme_mode, save_theme_mode

_TOKEN_PATTERN = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\s*\}\}")


def get_bundled_theme_dir() -> Path:
    """回傳隨包預設主題目錄（支援開發環境與凍結執行檔）。"""
    cand = get_resource_path("eunomos/gui/theme")
    if cand.is_dir():
        return cand
    return Path(__file__).resolve().parent


_fonts_loaded = False


def load_bundled_fonts() -> None:
    """載入隨程式附的字體（全部是 OFL），電腦上不需要裝任何字體。"""
    global _fonts_loaded
    if _fonts_loaded or QGuiApplication.instance() is None:
        return
    for f in sorted((get_bundled_theme_dir() / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))
    _fonts_loaded = True


def get_user_theme_dir() -> Path:
    """回傳使用者覆寫主題目錄（可放自訂 tokens.json / default.qss）。"""
    return get_config_dir() / "theme"


def tokens_filename(mode: str = "dark") -> str:
    """深色用 `tokens.json`，淺色用 `tokens_light.json`。"""
    return "tokens_light.json" if mode == "light" else "tokens.json"


def resolve_theme_files(theme_dir: Path | None = None, mode: str = "dark") -> tuple[Path, Path]:
    """解析生效的 tokens（依 mode 選深／淺）與 default.qss 路徑。

    優先順序：
    1. 顯式傳入的 `theme_dir`
    2. 使用者覆寫目錄 `%APPDATA%/Eunomos/theme/`（若該檔案存在）
    3. 隨包預設主題目錄 `eunomos/gui/theme/`
    `mode` 為 "light" 時讀 `tokens_light.json`，其餘讀 `tokens.json`（"system" 須先解析）。
    """
    bundled = get_bundled_theme_dir()
    base = Path(theme_dir) if theme_dir is not None else get_user_theme_dir()
    tname = tokens_filename(mode)
    tok = base / tname if (base / tname).is_file() else bundled / tname
    qss = base / "default.qss" if (base / "default.qss").is_file() else bundled / "default.qss"
    return tok, qss


def load_tokens(tokens_path: Path | None = None) -> dict[str, Any]:
    """讀取設計 token JSON；若解析失敗則回傳隨包預設 token。"""
    path = Path(tokens_path) if tokens_path is not None else resolve_theme_files()[0]
    bundled_tok = get_bundled_theme_dir() / path.name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        if path != bundled_tok and bundled_tok.is_file():
            return json.loads(bundled_tok.read_text(encoding="utf-8"))
        return {}


def system_color_scheme() -> str:
    """跟隨 Windows 深淺設定（Qt 6.5+ `styleHints().colorScheme()`）；無法判斷時回傳 "dark"。"""
    try:
        app = QGuiApplication.instance()
        if app is None:
            return "dark"
        from PySide6.QtCore import Qt

        scheme = QGuiApplication.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Light:
            return "light"
    except (AttributeError, RuntimeError):
        pass
    return "dark"


def render_qss(tokens: dict[str, Any], qss_template: str) -> str:
    """將 `{{section.key}}` 佔位符以 `tokens` 數值替換為完整 QSS。"""

    def _replace(match: re.Match[str]) -> str:
        section, key = match.group(1), match.group(2)
        sec_obj = tokens.get(section)
        if isinstance(sec_obj, dict) and key in sec_obj:
            return str(sec_obj[key])
        return match.group(0)

    return _TOKEN_PATTERN.sub(_replace, qss_template)


class ThemeManager(QObject):
    """管理設計 Token、QSS 套用與執行期熱重載（支援 `theme reload` 與檔案監看）。"""

    theme_reloaded = Signal(dict)

    def __init__(
        self,
        theme_dir: Path | None = None,
        *,
        watch_files: bool = False,
        parent: QObject | None = None,
        mode: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.theme_dir = Path(theme_dir) if theme_dir is not None else None
        QDir.setSearchPaths("skin", [str(get_user_theme_dir() / "skin"), str(get_bundled_theme_dir() / "skin")])
        load_bundled_fonts()
        self._pixmaps: dict[str, QPixmap] = {}
        #: 使用者選擇："dark" | "light" | "system"（未指定時讀 ui_settings.json）
        self.mode: str = normalize_theme_mode(mode) if mode is not None else load_theme_mode()
        self.tokens_path, self.qss_path = resolve_theme_files(self.theme_dir, self.effective_mode)
        self.group_colors = GroupColors()
        self.tokens: dict[str, Any] = {}
        self.rendered_qss: str = ""
        self._targets: list[QWidget] = []
        self._watcher: QFileSystemWatcher | None = None
        self.reload(emit_signal=False)
        if watch_files:
            self.enable_watcher(True)
        try:  # Windows 深淺設定改變時，system 模式即時跟隨
            if QGuiApplication.instance() is not None:
                QGuiApplication.styleHints().colorSchemeChanged.connect(self._on_system_scheme_changed)
        except (AttributeError, RuntimeError):
            pass

    @property
    def effective_mode(self) -> str:
        """實際套用的調色盤："dark" 或 "light"（system 會解析成目前 Windows 設定）。"""
        return system_color_scheme() if self.mode == "system" else self.mode

    def set_mode(self, mode: str, *, persist: bool = True) -> str:
        """切換主題模式並立即重載；`persist` 時寫入使用者設定。回傳生效模式。"""
        self.mode = normalize_theme_mode(mode)
        if persist:
            save_theme_mode(self.mode)
        self.reload(emit_signal=True)
        return self.effective_mode

    def color(self, key: str, fallback: str = "#888888") -> QColor:
        """依 token 名稱取得 QColor（供自訂 paintEvent 元件使用，避免寫死色碼）。"""
        colors = self.tokens.get("colors") or {}
        val = colors.get(key, fallback)
        return QColor(str(val))

    def skin(self, name: str) -> QPixmap:
        """目前調色盤的素材圖（紙紋、按鈕），例如 `paper_desk`。"""
        file = f"{name}_{self.effective_mode}"
        if file not in self._pixmaps:
            self._pixmaps[file] = QPixmap(f"skin:{file}.{'jpg' if name.startswith('paper') else 'png'}")
        return self._pixmaps[file]

    def group_key(self, group_name: str) -> str:
        """群組名 → 群組色鍵（keys/strings/winds/perc）。混音台、編曲、鋼琴捲簾、終端機共用同一份對應。"""
        return self.group_colors.key_for(group_name)

    def group_color(self, group_name: str) -> QColor:
        """依軌道群組名稱回傳群組識別色（全介面唯一入口）。"""
        return self.color(f"group_{self.group_key(group_name)}", str((self.tokens.get("colors") or {}).get("group_other", "#64748b")))

    def font_family(self, key: str = "ui") -> str:
        fonts = self.tokens.get("fonts") or {}
        return str(fonts.get(key, "sans-serif"))

    def font(self, key: str = "ui", px: int = 12, weight: int = 400) -> QFont:
        """給自己畫字的元件用。整串字族都帶上，中文才不會退回系統的點陣字。"""
        f = QFont()
        f.setFamilies([x.strip().strip("\"'") for x in self.font_family(key).split(",")])
        f.setPixelSize(px)
        f.setWeight(QFont.Weight(weight))
        return f

    def font_size(self, key: str = "base", fallback: int = 12) -> int:
        sizes = self.tokens.get("font_sizes") or {}
        try:
            return int(sizes.get(key, fallback))
        except (TypeError, ValueError):
            return fallback

    def apply_to(self, widget: QWidget) -> str:
        """將目前渲染後的 QSS 套用到目標元件並註冊以便後續熱重載。"""
        if widget not in self._targets:
            self._targets.append(widget)
        widget.setStyleSheet(self.rendered_qss)
        return self.rendered_qss

    def reload(self, *, emit_signal: bool = True) -> dict[str, Any]:
        """重新讀取 tokens.json 與 default.qss，重新套用到已註冊元件。"""
        self.tokens_path, self.qss_path = resolve_theme_files(self.theme_dir, self.effective_mode)
        self.tokens = load_tokens(self.tokens_path)
        try:
            qss_tpl = self.qss_path.read_text(encoding="utf-8")
        except OSError:
            qss_tpl = ""
        self.rendered_qss = render_qss(self.tokens, qss_tpl)

        alive_targets: list[QWidget] = []
        for w in self._targets:
            try:
                w.setStyleSheet(self.rendered_qss)
                w.update()
                alive_targets.append(w)
            except RuntimeError:
                continue
        self._targets = alive_targets

        if emit_signal:
            self.theme_reloaded.emit(self.tokens)
        return self.tokens

    def _on_system_scheme_changed(self, *_args: Any) -> None:
        if self.mode == "system":
            self.reload(emit_signal=True)

    def enable_watcher(self, enabled: bool) -> None:
        """打開或關閉檔案變更監看（偵測到 tokens.json / default.qss 變動即自動重載）。"""
        if not enabled:
            if self._watcher is not None:
                self._watcher.deleteLater()
                self._watcher = None
            return
        if self._watcher is None:
            self._watcher = QFileSystemWatcher(self)
            self._watcher.fileChanged.connect(self._on_watched_file_changed)
        watched = [str(p) for p in (self.tokens_path, self.qss_path) if p.is_file()]
        if watched:
            self._watcher.addPaths(watched)

    def _on_watched_file_changed(self, path: str) -> None:
        self.reload(emit_signal=True)
        # 編輯器原子存檔後需重新加入監看
        if self._watcher is not None and Path(path).is_file():
            if path not in self._watcher.files():
                self._watcher.addPath(path)


def repolish(widget: QWidget) -> None:
    """在更新動態屬性（如 state / role / abMode）後強制刷新 Qt 樣式表。"""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
