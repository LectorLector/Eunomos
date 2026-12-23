"""Eunomos 的資料夾與設定。

所有東西都在同一個資料夾裡：程式、模型、音源、插件、設定、專案、輸出、快取和日誌。不寫登錄檔，也不寫
%APPDATA%。刪掉資料夾就清乾淨。

  <Eunomos>/models     語言模型與音樂模型（安裝後下載）
  <Eunomos>/sounds     內附音源
  <Eunomos>/bin        模型執行程式、音源播放程式、FFmpeg
  <Eunomos>/plugins    內附與自己放進來的 VST3
  <Eunomos>/settings   設定
  <Eunomos>/projects   專案（可以改到別處）
  <Eunomos>/output     輸出（可以改到別處）
  <Eunomos>/cache、logs
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from eunomos.files import write_text


def get_resource_path(rel_path: str | Path) -> Path:
    """解析隨包唯讀資源（支援 PyInstaller --onedir 的 sys._MEIPASS 與開發環境）。"""
    rel = Path(rel_path)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / rel
        if cand.exists():
            return cand
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for base in (exe_dir, exe_dir / "_internal"):
            cand = base / rel
            if cand.exists():
                return cand
    repo_root = Path(__file__).resolve().parent.parent.parent
    return repo_root / rel


def get_home_dir() -> Path:
    """Eunomos 的資料夾：安裝後是執行檔所在的位置；開發時用 EUNOMOS_HOME，沒設就用專案裡的 .home。"""
    override = os.environ.get("EUNOMOS_HOME")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2] / ".home"


def get_config_dir() -> Path:
    override = os.environ.get("EUNOMOS_CONFIG_DIR")
    return Path(override) if override else get_home_dir() / "settings"


def get_local_data_dir() -> Path:
    override = os.environ.get("EUNOMOS_DATA_DIR")
    return Path(override) if override else get_home_dir()


def get_models_dir() -> Path:
    return get_home_dir() / "models"


def get_sounds_dir() -> Path:
    return get_home_dir() / "sounds"


def get_plugins_dir() -> Path:
    return get_home_dir() / "plugins"


def get_default_workspace_dir() -> Path:
    """渲染快取與暫存。"""
    return get_local_data_dir() / "cache"


def get_default_projects_dir() -> Path:
    return get_local_data_dir() / "projects"


def get_default_output_dir() -> Path:
    return get_local_data_dir() / "output"


def get_logs_dir() -> Path:
    return get_local_data_dir() / "logs"


def get_shared_presets_dir() -> Path:
    """自己存的插件音色。"""
    return get_config_dir() / "presets"


def ensure_shared_presets_dir(target_dir: Path | None = None) -> Path:
    dest = Path(target_dir) if target_dir is not None else get_shared_presets_dir()
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def get_tool(name: str) -> Path | None:
    """bin 裡的執行檔，例如 ffmpeg、fluidsynth、llama-server。只認自己資料夾裡的。"""
    exe = f"{name}.exe" if sys.platform.startswith("win") else name
    for root in (get_home_dir() / "bin", get_resource_path("bin")):
        found = next(iter(sorted(root.rglob(exe))), None) if root.is_dir() else None
        if found:
            return found
    return None


def get_soundfont() -> Path:
    return get_sounds_dir() / "MuseScore_General.sf3"


def get_assets_config_path() -> Path:
    return get_config_dir() / "settings.json"


PATH_KEYS = ("presets_dir", "workspace_dir", "projects_dir", "output_dir")


def discover_default_assets(*, init_shared_presets: bool = False) -> dict[str, Any]:
    """預設值。只看自己的資料夾，不找電腦上其他地方的東西。"""
    presets = ensure_shared_presets_dir() if init_shared_presets else get_shared_presets_dir()
    return {
        "presets_dir": str(presets),
        "ffmpeg_path": str(get_tool("ffmpeg") or ""),
        "workspace_dir": str(get_default_workspace_dir()),
        "projects_dir": str(get_default_projects_dir()),
        "output_dir": str(get_default_output_dir()),
        "recent_projects": [],
        "vst3_instruments": {},
        "vst3_extra_dirs": [],
        "scan_system_vst3": False,
    }


def _inside(value: str) -> str:
    """設定檔裡的相對路徑以 Eunomos 的資料夾為準，整個資料夾搬家後仍然有效。"""
    p = Path(value)
    return str(p if p.is_absolute() else get_home_dir() / p)


def _portable(value: str) -> str:
    try:
        return Path(value).resolve().relative_to(get_home_dir().resolve()).as_posix()
    except (ValueError, OSError):
        return value


def load_assets_config(path: Path | None = None, *, init_shared_presets: bool = False) -> dict[str, Any]:
    """讀設定；檔案不存在或壞掉就用預設值。"""
    cfg_path = Path(path) if path is not None else get_assets_config_path()
    merged = discover_default_assets(init_shared_presets=init_shared_presets)
    try:
        raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return merged
    for k in PATH_KEYS:
        val = raw.get(k)
        if isinstance(val, str) and val.strip():
            merged[k] = _inside(val.strip())
    if isinstance(raw.get("recent_projects"), list):
        merged["recent_projects"] = [_inside(x) for x in raw["recent_projects"] if isinstance(x, str) and x.strip()][:10]
    merged["vst3_instruments"] = _clean_instrument_map(raw.get("vst3_instruments"))
    merged["vst3_extra_dirs"] = _clean_dir_list(raw.get("vst3_extra_dirs"))
    merged["scan_system_vst3"] = raw.get("scan_system_vst3") is True
    return merged


def _clean_dir_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        if isinstance(x, str) and x.strip() and x.strip() not in out:
            out.append(x.strip())
    return out[:32]


def _clean_instrument_map(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip() and isinstance(v, str) and v.strip()}


def get_vst3_search_dirs() -> list[Path]:
    """找插件的地方：自己的 plugins 資料夾；使用者按過「掃描這台電腦」之後才加上系統的 VST3 目錄。"""
    dirs = [get_plugins_dir()]
    cfg = load_assets_config()
    dirs += [Path(d) for d in cfg["vst3_extra_dirs"]]
    if cfg["scan_system_vst3"]:
        dirs += get_system_vst3_dirs()
    return list(dict.fromkeys(dirs))


def get_system_vst3_dirs() -> list[Path]:
    """作業系統慣用的 VST3 目錄。"""
    dirs: list[Path] = []
    if sys.platform.startswith("win"):
        for var in ("CommonProgramFiles", "CommonProgramW6432"):
            v = os.environ.get(var)
            if v:
                dirs.append(Path(v) / "VST3")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            dirs.append(Path(local_app) / "Programs" / "Common" / "VST3")
    elif sys.platform == "darwin":
        dirs += [Path("/Library/Audio/Plug-Ins/VST3"), Path.home() / "Library" / "Audio" / "Plug-Ins" / "VST3"]
    else:
        dirs += [Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3"), Path.home() / ".vst3"]
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def _vst3_binary(bundle: Path) -> Path:
    """VST3 bundle 資料夾內若有 Contents/x86_64-win/<名>.vst3 則回傳該檔，否則回傳 bundle 本身。"""
    if bundle.is_dir():
        inner = bundle / "Contents" / "x86_64-win" / bundle.name
        if inner.exists():
            return inner
    return bundle


def _in_folder(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


def resolve_vst3_plugin(ref: str, registry: dict[str, str] | None = None, search_dirs: list[Path] | None = None) -> Path | None:
    """把配方裡的 VST3 樂器引用解析成實際路徑。

    順序：使用者設定 vst3_instruments 的 id → 插件資料夾裡的路徑 → 系統 VST3 目錄裡名稱相符的 .vst3（不分大小寫，可省略副檔名）。
    """
    ref = str(ref or "").partition("::")[0].strip()  # 「檔名::插件名」只看檔名
    if not ref:
        return None
    reg = registry or {}
    if ref in reg:
        p = Path(reg[ref])
        if p.exists():
            return _vst3_binary(p)
        # 登記的路徑已失效（插件移走或重裝）：繼續用名稱在 VST3 目錄裡找
    dirs = search_dirs if search_dirs is not None else get_vst3_search_dirs()
    if any(c in ref for c in "/\\:"):
        # 專案檔可能是別人給的：裡面寫的路徑，只有本來就在插件資料夾裡（或使用者自己登記過）才打開
        p = Path(ref)
        mine = [Path(x) for x in reg.values()] + list(dirs)
        if ref.startswith(("\\\\", "//")) or not any(_in_folder(p, d) for d in mine) or not p.exists():
            return None
        return _vst3_binary(p)
    want = ref.lower()
    if not want.endswith(".vst3"):
        want += ".vst3"
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            for cand in sorted(d.rglob("*.vst3")):
                if cand.name.lower() == want and "Contents" not in cand.parent.parts[-2:]:
                    return _vst3_binary(cand)
        except OSError:
            continue
    return None


def scan_vst3_plugins(search_dirs: list[Path] | None = None, extra_dirs: list[str | Path] | None = None) -> list[dict[str, str]]:
    """掃描系統 VST3 目錄（加上使用者自訂資料夾），回傳 [{name, path, dir}]，依名稱排序、同名只留第一個。

    name 是不含 .vst3 的檔名，可以直接寫進配方 vst3.plugin；path 是 bundle 或單檔本身。
    """
    dirs: list[Path] = list(search_dirs if search_dirs is not None else get_vst3_search_dirs())
    for d in extra_dirs or []:
        p = Path(d)
        if p not in dirs:
            dirs.append(p)
    seen: dict[str, dict[str, str]] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            cands = sorted(d.rglob("*.vst3"))
        except OSError:
            continue
        for cand in cands:
            # 跳過 bundle 內部的 Contents/<arch>/<名>.vst3
            if "Contents" in cand.parts[len(d.parts):]:
                continue
            name = cand.name[: -len(".vst3")] if cand.name.lower().endswith(".vst3") else cand.name
            key = name.lower()
            if key not in seen:
                seen[key] = {"name": name, "path": str(cand), "dir": str(d)}
    return sorted(seen.values(), key=lambda e: e["name"].lower())


def save_assets_config(cfg: dict[str, Any], path: Path | None = None) -> Path:
    """寫入設定；Eunomos 資料夾裡面的路徑存成相對路徑。"""
    cfg_path = Path(path) if path is not None else get_assets_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_assets_config(cfg_path) if cfg_path.is_file() else {}
    recent = cfg.get("recent_projects", existing.get("recent_projects", []))
    if not isinstance(recent, list):
        recent = []
    payload: dict[str, Any] = {"schema_version": 3}
    for k in PATH_KEYS:
        value = str(cfg.get(k, existing.get(k, ""))).strip()
        payload[k] = _portable(value) if value else ""
    payload["recent_projects"] = [_portable(x) for x in recent if isinstance(x, str) and x.strip()][:10]
    payload["vst3_instruments"] = _clean_instrument_map(cfg.get("vst3_instruments", existing.get("vst3_instruments", {})))
    payload["vst3_extra_dirs"] = _clean_dir_list(cfg.get("vst3_extra_dirs", existing.get("vst3_extra_dirs", [])))
    payload["scan_system_vst3"] = bool(cfg.get("scan_system_vst3", existing.get("scan_system_vst3", False)))
    write_text(cfg_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return cfg_path


def record_recent_project(project_path: str | Path, config_path: Path | None = None) -> list[str]:
    """將專案路徑記錄至最近打開清單（最多保留 8 筆）。"""
    p_str = str(Path(project_path).resolve())
    cfg = load_assets_config(config_path)
    recent = [x for x in cfg.get("recent_projects", []) if x != p_str]
    recent.insert(0, p_str)
    recent = recent[:8]
    cfg["recent_projects"] = recent
    save_assets_config(cfg, config_path)
    return recent
