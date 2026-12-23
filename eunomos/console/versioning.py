"""版本資料夾管理（絕不覆蓋舊版）與建議試聽時間點產生器。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def allocate_next_version_dir(renders_root: str | Path, prefix: str = "Mix_") -> Path:
    """掃描既有 Mix_1, Mix_2... 並建立下一個不存在的新版本資料夾，絕不覆蓋舊版。"""
    root = Path(renders_root)
    root.mkdir(parents=True, exist_ok=True)
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_num = 0
    for child in root.iterdir():
        if child.is_dir():
            m = pat.fullmatch(child.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    next_dir = root / f"{prefix}{max_num + 1}"
    next_dir.mkdir(parents=True, exist_ok=False)
    return next_dir


def latest_save(folder: Path) -> Path:
    """專案資料夾裡最後一次存的配方。看存在檔案裡面的時間；舊檔案沒有寫，才看檔案本身的時間和編號。讀不了的檔案跳過。"""
    found = []
    for p in folder.glob("recipe_edit_*.json"):
        m = re.fullmatch(r"recipe_edit_(\d+)\.json", p.name)
        if not m:
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            found.append((float((rec.get("ui") or {}).get("saved_at") or 0.0), p.stat().st_mtime, int(m.group(1)), p))
        except (OSError, ValueError, AttributeError, TypeError):
            continue
    return max(found)[3] if found else folder / "recipe.json"


def network_path(value: Any) -> str:
    """配方裡有沒有指向別台電腦的路徑。光是去讀那種路徑，就會把登入資訊送出去。"""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return next((x for v in value if (x := network_path(v))), "")
    return value if isinstance(value, str) and value.startswith(("\\\\", "//")) else ""
