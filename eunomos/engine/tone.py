"""用一個詞調音色。每個詞對應一兩個效果，幾分由 1 到 5。

等化類的詞都疊在同一個等化器上，所以「暖一點」再「亮一點」會互相加減，不會越堆越多層。
"""

from __future__ import annotations

from typing import Any

from .fxchain import FX_DEFAULTS, MAX_FX_SLOTS
from .midi_edit import EditError

EQ_SLOT = "tone_eq"
LIMIT_DB = 12.0

# 等化：{參數: 每一分加多少 dB}
_EQ: dict[str, dict[str, float]] = {
    "bright": {"high_gain_db": 1.2, "c_gain_db": 0.4}, "dark": {"high_gain_db": -1.6, "c_gain_db": -0.5},
    "warm": {"low_gain_db": 0.7, "a_gain_db": 0.3, "high_gain_db": -0.8}, "thick": {"low_gain_db": 1.1, "a_gain_db": 0.5},
    "thin": {"low_gain_db": -1.6, "a_gain_db": -0.6}, "clean": {"a_gain_db": -1.1},
    "soft": {"c_gain_db": -1.1, "high_gain_db": -0.5}, "front": {"c_gain_db": 0.9, "b_gain_db": 0.4}, "far": {"c_gain_db": -0.8, "high_gain_db": -1.3},
}
# 詞 → 給人看的名字
TONES: dict[str, str] = {
    "bright": "亮", "dark": "暗", "warm": "暖", "thick": "厚", "thin": "薄", "clean": "乾淨", "soft": "柔和", "front": "靠前", "far": "遠",
    "punch": "有力", "grit": "粗糙", "lofi": "復古", "wide": "寬", "narrow": "窄", "chorus": "合唱感", "swirl": "旋轉", "echo": "回音",
    "shiver": "抖動", "drift": "左右飄",
}
OFF = ("off", "原來的聲音", "原樣")


def find(word: str) -> str:
    t = word.strip().lower()
    for key, name in TONES.items():
        if t in (key, name, name + "一點"):
            return key
    raise EditError(f"沒有「{word}」這種音色（可用：{'、'.join(TONES.values())}）")


def _effect(key: str, x: float, bpm: float) -> tuple[str, dict[str, float]]:
    return {
        "punch": ("comp", {"threshold_db": -14.0 - 2.0 * x, "ratio": 2.0 + 0.4 * x, "attack_ms": 28.0, "release_ms": 110.0, "makeup_db": 0.8 * x}),
        "grit": ("sat", {"drive_db": 4.0 + 3.0 * x, "mix": min(1.0, 0.2 + 0.12 * x)}),
        "lofi": ("crush", {"bits": 14.0 - 1.3 * x}),
        "wide": ("width", {"width": 1.0 + 0.16 * x}), "narrow": ("width", {"width": 1.0 - 0.18 * x}),
        "chorus": ("chorus", {"rate_hz": 0.8, "depth": 0.12 + 0.05 * x, "mix": 0.1 * x}),
        "swirl": ("phaser", {"rate_hz": 0.35, "depth": 0.3 + 0.1 * x, "mix": 0.1 * x}),
        "echo": ("delay", {"delay_s": round(min(1.5, 45.0 / bpm), 3), "feedback": 0.15 + 0.06 * x, "mix": 0.06 * x}),
        "shiver": ("tremolo", {"rate_hz": round(bpm / 60 * 4, 2), "depth": 0.15 * x}),
        "drift": ("autopan", {"rate_hz": round(bpm / 240, 3), "depth": 0.17 * x}),
    }[key]


def _slot(track: dict[str, Any], sid: str, kind: str) -> dict[str, Any]:
    fx = track.setdefault("fx", [])
    slot = next((s for s in fx if s["id"] == sid), None)
    if slot is None:
        if len(fx) >= MAX_FX_SLOTS:
            raise EditError(f"`{track['id']}` 的效果已經放滿了（最多 {MAX_FX_SLOTS} 個），先拿掉一個")
        slot = {"id": sid, "kind": kind, "params": dict(FX_DEFAULTS[kind]), "bypass": False}
        fx.append(slot)
    return slot


def clear(track: dict[str, Any]) -> int:
    fx = track.get("fx") or []
    gone = [s for s in fx if s["id"].startswith("tone_")]
    track["fx"] = [s for s in fx if s not in gone]
    for s in gone:
        for k in [k for k in track.get("lanes") or {} if k.startswith(f"fx.{s['id']}.")]:
            track["lanes"].pop(k)
    return len(gone)


def apply(track: dict[str, Any], key: str, amount: float, bpm: float) -> None:
    x = max(1.0, min(5.0, abs(amount)))
    if key in _EQ:
        fresh = all(s["id"] != EQ_SLOT for s in track.get("fx") or [])
        p = _slot(track, EQ_SLOT, "peq")["params"]
        if fresh:  # 這個等化器用在「感覺」上，頻率放在耳朵對這些詞有反應的地方
            p.update(low_freq_hz=160.0, a_freq_hz=320.0, b_freq_hz=1600.0, c_freq_hz=3400.0, c_q=0.8, high_freq_hz=7000.0)
        for name, each in _EQ[key].items():
            p[name] = round(max(-LIMIT_DB, min(LIMIT_DB, p[name] + each * x)), 2)
    else:
        kind, params = _effect(key, x, bpm)
        sid = "tone_width" if kind == "width" else f"tone_{key}"
        _slot(track, sid, kind)["params"].update({k: round(v, 3) for k, v in params.items()})
    if key in ("far", "front"):
        track["mix"]["wet"] = round(max(0.0, min(0.9, float(track["mix"].get("wet", 0.0)) + (0.06 if key == "far" else -0.04) * x)), 3)
