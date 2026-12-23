"""U1 主題：深／淺 tokens、theme 指令、持久化、使用者覆寫、WCAG 對比。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PySide6.QtGui import QKeySequence

from eunomos.assets.ui_settings import load_theme_mode
from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.theme import ThemeManager, get_bundled_theme_dir, render_qss

THEME_DIR = get_bundled_theme_dir()
DARK = json.loads((THEME_DIR / "tokens.json").read_text(encoding="utf-8"))
LIGHT = json.loads((THEME_DIR / "tokens_light.json").read_text(encoding="utf-8"))

PLAN_KEYS = ["bg", "panel", "term", "text", "muted", "line", "line2", "well", "accent", "ok", "warn",
             "clip", "num", "str", "sel", "group_keys", "group_strings", "group_winds", "group_perc"]


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _flat_keys(tokens: dict) -> set[str]:
    return {f"{sec}.{k}" for sec, v in tokens.items() if isinstance(v, dict) for k in v}


def test_dark_and_light_have_identical_keys() -> None:
    assert set(DARK) == set(LIGHT)
    assert _flat_keys(DARK) == _flat_keys(LIGHT)
    for k in PLAN_KEYS:
        assert k in DARK["colors"] and k in LIGHT["colors"]
    assert DARK["colors"]["bg"].lower() == "#1f1f21" and LIGHT["colors"]["bg"].lower() == "#faf6ef"
    for t in (DARK, LIGHT):
        assert "DM Mono" in t["fonts"]["mono"] and "Hanken Grotesk" in t["fonts"]["ui"] and "Noto Sans TC" in t["fonts"]["ui"]


def test_qss_fully_rendered_in_both_palettes() -> None:
    tpl = (THEME_DIR / "default.qss").read_text(encoding="utf-8")
    for t in (DARK, LIGHT):
        assert "{{" not in render_qss(t, tpl)


@pytest.mark.parametrize("name,tokens", [("dark", DARK), ("light", LIGHT)])
def test_wcag_contrast_text_colors(name: str, tokens: dict) -> None:
    c = tokens["colors"]
    fg = ["text", "muted", "num", "str", "accent", "ok", "warn", "clip",
          "group_text_keys", "group_text_strings", "group_text_winds", "group_text_perc", "group_text_other"]
    failures = [
        (f, b, round(contrast(c[f], c[b]), 2))
        for f in fg for b in ("bg", "panel", "term") if contrast(c[f], c[b]) < 4.5
    ]
    assert not failures, f"{name}: {failures}"


def test_theme_manager_modes_and_persistence(qtbot) -> None:
    tm = ThemeManager()
    assert tm.mode == "light"  # 第一次打開是淺色的紙
    tm.set_mode("dark")
    assert tm.mode == "dark" and tm.color("bg").name() == "#1f1f21"
    tm.set_mode("light")
    assert tm.effective_mode == "light" and tm.color("bg").name() == "#faf6ef"
    assert "#faf6ef" in tm.rendered_qss.lower()
    assert load_theme_mode() == "light"
    tm2 = ThemeManager()  # 新實例：還原上次選擇
    assert tm2.mode == "light" and tm2.color("bg").name() == "#faf6ef"
    tm2.set_mode("system")
    assert ThemeManager().mode == "system"
    assert ThemeManager().effective_mode in ("dark", "light")
    tm2.set_mode("bogus")
    assert tm2.mode == "light"


def _window(qtbot, tmp_path: Path, **kw) -> EunomosMainWindow:
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(),
                               config_path=tmp_path / "cfg.json", **kw)
    qtbot.addWidget(win)
    return win


def test_theme_commands_apply_live_and_persist(qtbot, tmp_path: Path) -> None:
    win = _window(qtbot, tmp_path)
    assert "#faf6ef" in win.styleSheet().lower()
    win.execute_console_text("theme dark")
    assert "#1f1f21" in win.styleSheet().lower()
    res = win.execute_console_text("theme light")
    assert res and res[0].ok
    assert "#faf6ef" in win.styleSheet().lower() and win.theme_manager.effective_mode == "light"
    assert load_theme_mode() == "light"
    res = win.execute_console_text("theme dark")
    assert res[0].ok and "#1f1f21" in win.styleSheet().lower() and load_theme_mode() == "dark"
    res = win.execute_console_text("theme system")
    assert res[0].ok and load_theme_mode() == "system"
    assert win.execute_console_text("theme reload")[0].ok
    assert not win.execute_console_text("theme purple")[0].ok
    win.close()


def test_new_window_restores_saved_mode(qtbot, tmp_path: Path) -> None:
    win = _window(qtbot, tmp_path)
    win.execute_console_text("theme light")
    win.close()
    win2 = _window(qtbot, tmp_path)
    assert win2.theme_manager.effective_mode == "light"
    assert "#faf6ef" in win2.styleSheet().lower()
    win2.close()


def test_ctrl_shift_l_toggles_via_command_layer(qtbot, tmp_path: Path) -> None:
    win = _window(qtbot, tmp_path)
    assert win.act_toggle_theme.shortcut() == QKeySequence("Ctrl+Shift+L")
    seen: list[str] = []
    orig = win.execute_console_text
    win.execute_console_text = lambda text, *a, **k: (seen.append(text), orig(text, *a, **k))[1]  # type: ignore[method-assign]
    win.act_toggle_theme.trigger()
    assert seen == ["theme dark"] and win.theme_manager.effective_mode == "dark"
    win.act_toggle_theme.trigger()
    assert seen[-1] == "theme light" and win.theme_manager.effective_mode == "light"
    win.close()


def test_user_override_dir_still_wins(qtbot, tmp_path: Path) -> None:
    from eunomos.gui.theme import get_user_theme_dir

    user = get_user_theme_dir()
    user.mkdir(parents=True, exist_ok=True)
    dark = json.loads(json.dumps(DARK))
    dark["colors"]["accent"] = "#12ab34"
    light = json.loads(json.dumps(LIGHT))
    light["colors"]["accent"] = "#34ab12"
    (user / "tokens.json").write_text(json.dumps(dark), encoding="utf-8")
    tm = ThemeManager()
    tm.set_mode("dark")
    assert tm.color("accent").name() == "#12ab34"
    # 淺色未覆寫 → 用隨包淺色；放入 tokens_light.json 後覆寫生效
    tm.set_mode("light")
    assert tm.color("accent").name() == LIGHT["colors"]["accent"].lower()
    (user / "tokens_light.json").write_text(json.dumps(light), encoding="utf-8")
    tm.reload()
    assert tm.color("accent").name() == "#34ab12"
    tm.set_mode("dark")
    assert tm.color("accent").name() == "#12ab34"
