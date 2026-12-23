"""使用者介面設定（與 Qt 無關）：存於使用者設定目錄的 `ui_settings.json`。

目前只有 `theme_mode`（"dark" | "light" | "system"）。讀寫失敗一律安靜退回預設，
不影響程式啟動。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eunomos.assets.config import get_config_dir

THEME_MODES: tuple[str, ...] = ("dark", "light", "system")
DEFAULT_THEME_MODE = "light"
UI_SETTINGS_NAME = "ui_settings.json"


def get_ui_settings_path() -> Path:
    return get_config_dir() / UI_SETTINGS_NAME


def load_ui_settings() -> dict[str, Any]:
    try:
        data = json.loads(get_ui_settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_ui_setting(key: str, value: Any) -> None:
    data = load_ui_settings()
    data[key] = value
    path = get_ui_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def normalize_theme_mode(mode: object) -> str:
    m = str(mode or "").strip().lower()
    return m if m in THEME_MODES else DEFAULT_THEME_MODE


def load_theme_mode() -> str:
    return normalize_theme_mode(load_ui_settings().get("theme_mode"))


def save_theme_mode(mode: str) -> str:
    m = normalize_theme_mode(mode)
    save_ui_setting("theme_mode", m)
    return m
