"""U8 內建人聲／混音效果：濾波、消齒音、閘門、側鏈讓位、飽和。

全部是整段一次處理的純函式（離線與即時預渲染共用，見 fxchain.py），參數可以是純量或逐樣本陣列（自動化車道）。
動態類的偵測與平滑在 32 樣本的控制格上算，再線性內插回樣本。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

CTL = 32
FILTER_BLOCK = 512

DEFAULTS: dict[str, dict[str, float]] = {
    # hp_hz／lp_hz＝0 表示關閉；斜率單位 dB/oct（6 的倍數，6..48）
    "filter": {"hp_hz": 0.0, "hp_slope": 24.0, "lp_hz": 0.0, "lp_slope": 12.0},
    "deess": {"freq_hz": 6500.0, "threshold_db": -30.0, "ratio": 4.0, "max_reduction_db": 8.0, "attack_ms": 1.0, "release_ms": 60.0},
    # range_db＝最多壓低多少（不是全靜音）；ratio＝門檻以下每低 1 dB 再多壓 (ratio-1) dB
    "gate": {"threshold_db": -45.0, "ratio": 3.0, "range_db": 10.0, "attack_ms": 3.0, "hold_ms": 120.0, "release_ms": 200.0},
    # 由 key 軌觸發；low_hz／high_hz＝只壓這個頻段（0＝不設限，兩者皆 0＝全頻段）
    "duck": {"threshold_db": -30.0, "ratio": 3.0, "max_reduction_db": 4.0, "attack_ms": 10.0, "release_ms": 180.0,
             "low_hz": 0.0, "high_hz": 0.0},
    "sat": {"drive_db": 6.0, "mix": 0.3},
    "tremolo": {"rate_hz": 5.0, "depth": 0.5},
    "autopan": {"rate_hz": 0.5, "depth": 0.6},
    "width": {"width": 1.3},
}

# 一鍵效果鏈：保守起點，聽過再調
CHAINS: dict[str, list[tuple[str, dict[str, float]]]] = {
    "vocal": [
        ("filter", {"hp_hz": 90.0, "hp_slope": 24.0}),
        ("gate", {"threshold_db": -48.0, "range_db": 10.0}),
        ("deess", {}),
        ("comp", {"threshold_db": -20.0, "ratio": 3.0, "attack_ms": 5.0, "release_ms": 90.0}),
        ("eq", {"low_freq_hz": 200.0, "low_gain_db": -1.5, "mid_freq_hz": 3500.0, "mid_gain_db": 1.5, "mid_q": 0.8,
                "high_freq_hz": 10000.0, "high_gain_db": 1.5}),
        ("sat", {"drive_db": 4.0, "mix": 0.2}),
    ],
    "return": [("filter", {"hp_hz": 250.0, "hp_slope": 24.0, "lp_hz": 7000.0, "lp_slope": 12.0})],
    "drums": [
        ("comp", {"threshold_db": -16.0, "ratio": 2.0, "attack_ms": 30.0, "release_ms": 120.0}),
        ("sat", {"drive_db": 5.0, "mix": 0.25}),
    ],
}


def _ctl(v: Any, nb: int) -> np.ndarray:
    """參數 → 控制格陣列。"""
    if np.ndim(v) == 0:
        return np.full(nb, float(v))
    return np.asarray(v, dtype=np.float64)[::CTL][:nb]


def _level_db(x: np.ndarray, nb: int) -> np.ndarray:
    """每控制格的左右連動峰值（dBFS）。"""
    m = np.max(np.abs(x), axis=0)
    m = np.pad(m, (0, nb * CTL - m.size)).reshape(nb, CTL).max(axis=1)
    return 20.0 * np.log10(m + 1e-9)


def _smooth(target: np.ndarray, sr: int, up_ms: np.ndarray, down_ms: np.ndarray) -> np.ndarray:
    """一階平滑衰減量（dB，正值）：上升用 up_ms、下降用 down_ms。"""
    k = -1000.0 * CTL / sr
    up = np.exp(k / np.maximum(up_ms, 0.05)).tolist()
    dn = np.exp(k / np.maximum(down_ms, 0.05)).tolist()
    out, cur = [], 0.0
    for t, a, b in zip(target.tolist(), up, dn):
        c = a if t > cur else b
        cur = t + (cur - t) * c
        out.append(cur)
    return np.asarray(out)


def _gain(red_db: np.ndarray, n: int) -> np.ndarray:
    centers = np.arange(red_db.size) * CTL + (CTL - 1) / 2.0
    return np.power(10.0, -np.interp(np.arange(n), centers, red_db) / 20.0).astype(np.float32)


def _over(level: np.ndarray, p: dict[str, Any], nb: int) -> np.ndarray:
    """門檻以上依 ratio 算出的衰減量，上限 max_reduction_db。"""
    r = np.maximum(_ctl(p["ratio"], nb), 1.0)
    red = np.maximum(level - _ctl(p["threshold_db"], nb), 0.0) * (1.0 - 1.0 / r)
    return np.minimum(red, _ctl(p["max_reduction_db"], nb))


def _band(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """零相位取頻段，扣回去不會有相位誤差。"""
    ny = sr / 2.0
    lo, hi = float(lo), float(hi)
    if lo > 0 and 0 < hi < ny * 0.98:
        if hi <= lo:
            raise ValueError("high_hz 必須大於 low_hz")
        sos = butter(1, [lo / ny, hi / ny], "band", output="sos")
    elif lo > 0:
        sos = butter(4, min(lo / ny, 0.98), "high", output="sos")
    else:
        sos = butter(2, min(hi / ny, 0.98), "low", output="sos")
    return sosfiltfilt(sos, x, axis=1, padlen=min(256, x.shape[1] - 1)).astype(np.float32)


def _first(v: Any) -> float:
    return float(v) if np.ndim(v) == 0 else float(np.asarray(v)[0])


def _filter(x: np.ndarray, sr: int, p: dict[str, Any]) -> np.ndarray:
    y = x
    for name, btype in (("hp", "high"), ("lp", "low")):
        f = p[f"{name}_hz"]
        order = int(np.clip(round(_first(p[f"{name}_slope"]) / 6.0), 1, 8))
        design = lambda hz: butter(order, float(np.clip(hz, 10.0, sr * 0.49)) / (sr / 2.0), btype, output="sos")  # noqa: E731,B023
        if np.ndim(f) == 0:
            if float(f) > 0:
                y = sosfilt(design(float(f)), y, axis=1).astype(np.float32)
            continue
        sos, last = design(float(f[0])), float(f[0])
        zi = np.zeros((sos.shape[0], 2, 2))
        out = np.empty_like(y)
        for i in range(0, y.shape[1], FILTER_BLOCK):
            hz = float(f[i])
            if abs(hz - last) > 0.002 * max(last, 1.0):
                sos, last = design(hz), hz
            out[:, i : i + FILTER_BLOCK], zi = sosfilt(sos, y[:, i : i + FILTER_BLOCK], axis=1, zi=zi)
        y = out
    return y


def _sat(x: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """tanh 軟飽和，4 倍超取樣；小訊號增益為 1。"""
    n, up = x.shape[1], 4
    out = np.empty_like(x)
    g = np.power(10.0, np.asarray(p["drive_db"], dtype=np.float32) / 20.0)
    g_up = g if np.ndim(g) == 0 else np.repeat(g, up)
    mix = np.asarray(p["mix"], dtype=np.float32)
    for ch in range(x.shape[0]):
        u = resample_poly(x[ch], up, 1)
        d = resample_poly(np.tanh(u * g_up) / g_up - u, 1, up)[:n]  # 只把「多出來的諧波」加回去
        out[ch] = x[ch] + mix * d
    return out


def process(kind: str, x: np.ndarray, sr: int, p: dict[str, Any], key: np.ndarray | None = None) -> np.ndarray:
    """x: (2, n) float32；p：參數（純量或長度 n 的陣列）；key：側鏈觸發訊號（只有 duck 用）。"""
    n = x.shape[1]
    if n < 16:
        return x
    if kind == "filter":
        return _filter(x, sr, p)
    if kind == "sat":
        return _sat(x, p)
    if kind == "width":  # 0 單聲道、1 不變、2 兩倍寬
        mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2 * np.asarray(p["width"], dtype=np.float32)
        return np.stack([mid + side, mid - side]).astype(np.float32)
    if kind in ("tremolo", "autopan"):
        rate = np.broadcast_to(np.asarray(p["rate_hz"], dtype=np.float64), n)
        wave = np.sin(2 * np.pi * np.cumsum(rate) / sr) * p["depth"]
        if kind == "tremolo":
            return (x * (1 - np.asarray(p["depth"]) / 2 + wave / 2)).astype(np.float32)
        ang = (wave + 1) * np.pi / 4
        return (x * np.stack([np.cos(ang), np.sin(ang)]) * np.sqrt(2)).astype(np.float32)
    nb = -(-n // CTL)
    att, rel = _ctl(p["attack_ms"], nb), _ctl(p["release_ms"], nb)
    if kind == "gate":
        lev = _level_db(x, nb)
        hold = max(1, int(round(_first(p["hold_ms"]) * sr / 1000.0 / CTL)))
        lev = maximum_filter1d(lev, size=hold + 1, origin=hold // 2, mode="nearest")  # 只往回看：訊號停了再撐 hold_ms
        under = np.maximum(_ctl(p["threshold_db"], nb) - lev, 0.0) * np.maximum(_ctl(p["ratio"], nb) - 1.0, 0.0)
        red = _smooth(np.minimum(under, _ctl(p["range_db"], nb)), sr, rel, att)  # 開門快（attack）、關門慢（release）
        return x * _gain(red, n)
    if kind == "deess":
        hb = _band(x, sr, _first(p["freq_hz"]), 0.0)
        red = _smooth(_over(_level_db(hb, nb), p, nb), sr, att, rel)
        return x + hb * (_gain(red, n) - 1.0)
    if kind == "duck":
        if key is None:
            return x
        k = key[:, :n]
        red = _smooth(_over(_level_db(k, nb), p, nb), sr, att, rel)
        g = _gain(red, n)
        lo, hi = _first(p["low_hz"]), _first(p["high_hz"])
        if lo <= 0 and hi <= 0:
            return x * g
        return x + _band(x, sr, lo, hi) * (g - 1.0)
    raise ValueError(f"未知效果：{kind}")
