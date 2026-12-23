"""掃描插件：每個插件在自己的行程裡打開一次，看它是樂器還是效果、能不能用。

有些插件會當掉、卡住或跳出授權視窗，所以不在主程式裡打開。結果存在設定資料夾，檔案沒變就不再打開第二次。
一個 .vst3 裡有好幾個插件時，名字寫成「檔名::插件名」。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eunomos.assets.config import get_config_dir, get_vst3_search_dirs, scan_vst3_plugins

WAIT_S = 90  # 一個檔案最多等多久
INSTRUMENT, EFFECT, BROKEN, NEW = "instrument", "effect", "broken", ""
KIND_NAMES = {INSTRUMENT: "樂器", EFFECT: "效果", BROKEN: "打不開", NEW: "還沒檢查"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Plugin:
    name: str  # 指令和專案檔裡用的名字
    path: str
    kind: str = NEW
    maker: str = ""
    note: str = ""  # 打不開的原因

    @property
    def title(self) -> str:
        return self.name.partition("::")[2] or self.name


def split_ref(ref: str) -> tuple[str, str]:
    """「檔名::插件名」→（檔名, 插件名）；只有一個插件的檔案，插件名是空的。"""
    head, _, sub = str(ref).partition("::")
    return head, sub


def open_plugin(path: str | Path, ref: str = "") -> Any:
    """打開一個 VST3。ref 有寫是檔案裡的哪一個插件時，只開那一個。"""
    import pedalboard as pb

    from .plugin_host import stage_ascii_path

    return pb.load_plugin(str(stage_ascii_path(path)), plugin_name=split_ref(ref)[1] or None)


def _cache_path() -> Path:
    return get_config_dir() / "plugins.json"


def _stamp(path: str) -> str:
    """檔案有沒有換過。資料夾形式的插件看裡面的執行檔。"""
    p = Path(path)
    inner = p / "Contents" / "x86_64-win" / p.name
    st = (inner if inner.is_file() else p).stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def _load() -> dict[str, Any]:
    try:
        d = json.loads(_cache_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def known(kind: str | None = None, dirs: list[Path] | None = None) -> list[Plugin]:
    """現在資料夾裡的插件，加上以前檢查過的結果。不會打開任何插件，很快。"""
    seen, out = _load(), []
    for f in scan_vst3_plugins(dirs if dirs is not None else get_vst3_search_dirs()):
        try:
            hit = seen.get(f["path"])
            fresh = hit is not None and hit["stamp"] == _stamp(f["path"])
        except (OSError, KeyError, TypeError):
            fresh = False
        out += [Plugin(**{**p, "path": f["path"]}) for p in hit["plugins"]] if fresh else [Plugin(f["name"], f["path"])]
    return [p for p in out if kind is None or p.kind == kind]


def scan(dirs: list[Path] | None = None, says: Callable[[int, int, str], None] | None = None,
         stop: Callable[[], bool] = lambda: False, again: bool = False) -> list[Plugin]:
    """檢查還沒看過或換過版本的插件。again：以前打不開的也再試一次。"""
    todo = list(dict.fromkeys(p.path for p in known(None, dirs) if p.kind == NEW or (again and p.kind == BROKEN)))
    names = {f["path"]: f["name"] for f in scan_vst3_plugins(dirs if dirs is not None else get_vst3_search_dirs())}
    for i, path in enumerate(todo):
        if stop():
            break
        if says:
            says(i, len(todo), f"正在檢查 {names[path]}")
        found = _look(path, names[path], stop)
        if found is None:
            break
        cache = _load()
        cache[path] = {"stamp": _stamp(path), "plugins": [asdict(p) for p in found]}
        _cache_path().parent.mkdir(parents=True, exist_ok=True)
        _cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return known(None, dirs)


def _look(path: str, name: str, stop: Callable[[], bool]) -> list[Plugin] | None:
    """在另一個行程打開。回傳 None 表示使用者按了停止。"""
    with tempfile.TemporaryDirectory(prefix="eunomos_scan_") as tmp:
        out = Path(tmp) / "found.json"
        start = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "eunomos"]
        proc = subprocess.Popen([*start, "--look-at-plugin", path, str(out)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW, cwd=None if len(start) == 1 else Path(__file__).parents[2])
        why = ""
        for _ in range(WAIT_S * 5):
            try:
                proc.wait(0.2)
                break
            except subprocess.TimeoutExpired:
                if stop():
                    proc.kill()
                    proc.wait()
                    return None
        else:
            proc.kill()
            proc.wait()
            why = f"等了 {WAIT_S} 秒還沒打開，可能在等你登入或輸入授權"
        try:
            d = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {"plugins": []}
        many = d.get("many", False)
        found = [Plugin(f"{name}::{p['name']}" if many else name, path, p["kind"], p["maker"], p["note"]) for p in d["plugins"]]
        return found or [Plugin(name, path, BROKEN, "", why or d.get("note") or "插件打開時當掉了")]


def look(path: str, out: str) -> None:
    """在子行程裡執行：打開插件，把看到的寫成檔。每看完一個就寫一次，中途當掉也留得住前面的。"""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # 插件當掉時不要跳系統視窗
    import pedalboard as pb

    from .plugin_host import stage_ascii_path

    data: dict[str, Any] = {"plugins": [], "many": False}

    def keep() -> None:
        Path(out).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    file = str(stage_ascii_path(path))
    try:
        names = pb.VST3Plugin.get_plugin_names_for_file(file)
    except Exception as exc:
        data["note"] = str(exc)[:200]
        keep()
        return
    data["many"] = len(names) > 1
    for n in names:
        try:
            p = pb.load_plugin(file, plugin_name=n if len(names) > 1 else None)
            data["plugins"].append({"name": n, "kind": INSTRUMENT if p.is_instrument else EFFECT, "maker": p.manufacturer_name or "", "note": ""})
        except Exception as exc:
            data["plugins"].append({"name": n, "kind": BROKEN, "maker": "", "note": str(exc)[:200]})
        keep()
