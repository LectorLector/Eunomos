"""乾聲分軌內容雜湊快取（StemCache）。

快取鍵＝該軌 MIDI 事件＋預設檔雜湊＋插件版本＋渲染參數＋取樣率與長度。
修改混音參數（如 EXTRA_DB、EQ、Pan、Wet）不改變快取鍵，絕不觸發重渲。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def hash_file_or_label(path: str | Path | None) -> str:
    """若檔案存在則計算 SHA-256；否則對字串標記取 SHA-256。"""
    h = hashlib.sha256()
    if path is not None and Path(path).is_file():
        h.update(Path(path).read_bytes())
    else:
        h.update(str(path or "none").encode("utf-8"))
    return h.hexdigest()


def compute_stem_cache_key(
    events: list[tuple[bytes, float]],
    preset_hash: str,
    plugin_version: str,
    render_params: dict[str, Any] | None,
    sample_rate: int,
    duration_s: float,
) -> str:
    """計算決定性分軌快取鍵（SHA-256 hex）。"""
    payload = {
        "events": [[list(raw), round(float(t), 6)] for raw, t in events],
        "preset_hash": preset_hash,
        "plugin_version": plugin_version,
        "render_params": render_params or {},
        "sample_rate": int(sample_rate),
        "duration_s": round(float(duration_s), 6),
    }
    raw_json = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw_json).hexdigest()


class StemCache:
    """以內容雜湊管理的 48 kHz 32-bit float 乾聲分軌快取。"""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, stem_name: str, cache_key: str) -> Path:
        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in stem_name)
        return self.cache_dir / f"{safe_name}_{cache_key[:16]}.wav"

    def lookup(self, stem_name: str, cache_key: str) -> Path | None:
        p = self.path_for(stem_name, cache_key)
        return p if p.is_file() else None
