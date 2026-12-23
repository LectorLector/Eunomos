"""U8 音訊片段的伸縮、移調與修音（非破壞：原檔不動，只改渲染結果）。

修音流程：YIN 音高偵測 → 切成一個個音 → 每個音整體平移到最近的音階音（乘強度），保留抖音與滑音。
變調伸縮用 pedalboard 內附的 Rubber Band（保留共振峰）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

HOP_S = 0.01
F_MIN, F_MAX = 65.0, 1100.0


def detect_pitch(x: np.ndarray, sr: int) -> np.ndarray:
    """每 10 ms 一格的 MIDI 音高（float），無音高為 NaN。x: (ch, n)。"""
    from scipy.ndimage import median_filter
    from scipy.signal import resample_poly

    dec = max(1, int(round(sr / 12000)))
    m = resample_poly(x.mean(axis=0), 1, dec) if dec > 1 else x.mean(axis=0)
    fs = sr / dec
    w, tmax, tmin = int(0.045 * fs), int(fs / F_MIN) + 2, max(2, int(fs / F_MAX))
    hop = HOP_S * fs
    k = max(1, int(np.ceil(x.shape[1] / (sr * HOP_S))))
    m = np.pad(m, (w // 2 + tmax // 2, w + 2 * tmax))
    starts = np.round(np.arange(k) * hop).astype(int)
    starts = starts[starts + w + tmax < m.size]
    out = np.full(k, np.nan)
    nfft = 1 << int(np.ceil(np.log2(w + tmax + w)))
    for b in range(0, starts.size, 2000):
        s = starts[b : b + 2000]
        f = m[s[:, None] + np.arange(w + tmax)].astype(np.float64)
        r = np.fft.irfft(np.fft.rfft(f, nfft) * np.conj(np.fft.rfft(f[:, :w], nfft)), nfft)[:, : tmax + 1]
        c = np.concatenate([np.zeros((len(s), 1)), np.cumsum(f * f, axis=1)], axis=1)
        e = c[:, w : w + tmax + 1] - c[:, : tmax + 1]
        d = np.maximum(e[:, :1] + e - 2.0 * r, 0.0)
        cm = np.ones_like(d)
        cm[:, 1:] = d[:, 1:] * np.arange(1, tmax + 1) / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
        inner = cm[:, tmin : tmax]
        is_min = (inner <= cm[:, tmin - 1 : tmax - 1]) & (inner < cm[:, tmin + 1 : tmax + 1]) & (inner < 0.15)
        has = is_min.any(axis=1) & (e[:, 0] / w > 10 ** (-55 / 10))
        t = np.argmax(is_min, axis=1) + tmin
        i = np.arange(len(s))
        a0, a1, a2 = cm[i, t - 1], cm[i, t], cm[i, np.minimum(t + 1, tmax)]
        t_f = t + 0.5 * (a0 - a2) / np.where(np.abs(a0 - 2 * a1 + a2) < 1e-12, 1.0, a0 - 2 * a1 + a2)
        out[b : b + len(s)] = np.where(has, 69.0 + 12.0 * np.log2(fs / np.where(has, t_f, 1.0) / 440.0), np.nan)
    ok = np.isfinite(out)
    if ok.any():  # 去掉單格的八度誤判
        idx = np.flatnonzero(ok)
        out[idx] = median_filter(out[idx], size=5, mode="nearest")
    return out


def segment_notes(pitch: np.ndarray) -> list[dict[str, float]]:
    """把音高曲線切成音：[{t0, t1, pitch}]（秒；pitch 為中位數 MIDI 音高）。"""
    notes: list[dict[str, float]] = []
    cur: list[int] = []
    away: list[int] = []

    def close() -> None:
        if len(cur) >= 6:
            notes.append({"t0": cur[0] * HOP_S, "t1": (cur[-1] + 1) * HOP_S, "pitch": float(np.median(pitch[cur]))})

    gap = 0
    for i, p in enumerate(pitch):
        if not np.isfinite(p):
            gap += 1
            if gap == 4:
                close()
                cur, away = [], []
            continue
        gap = 0
        if cur and abs(p - float(np.median(pitch[cur[-60:]]))) > 0.7:
            away.append(i)
            if len(away) >= 8:  # 80 ms 都不在原音上＝換音；短的偏移視為抖音或滑音
                close()
                cur, away = away, []
            continue
        cur += away + [i]
        away = []
    close()
    return notes


def nearest_in_scale(p: float, pcs: list[int] | None) -> int:
    """最近的音階音（pcs＝允許的音級，None＝半音階）。"""
    c = [q for q in range(int(np.floor(p)) - 6, int(np.floor(p)) + 8) if pcs is None or q % 12 in pcs]
    return min(c, key=lambda q: abs(q - p))


def scale_pcs(name: str | None) -> list[int] | None:
    """`A:minor` → 音級清單；None 或 chromatic → None（半音階）。"""
    if not name or name.lower() == "chromatic":
        return None
    from .midi_edit import SCALES, EditError, parse_pitch

    root, _, mode = name.partition(":")
    mode = (mode or "major").lower()
    if mode not in SCALES:
        raise EditError(f"沒有音階 `{mode}`（可用：{'、'.join(SCALES)}；寫法 A:minor）")
    pc = parse_pitch(f"{root}4") % 12
    return sorted({(pc + iv) % 12 for iv in SCALES[mode]})


def analyse(x: np.ndarray, sr: int) -> list[dict[str, float]]:
    return segment_notes(detect_pitch(x, sr))


def is_skipped(note: dict[str, float], skip: list[list[float]]) -> bool:
    mid = (note["t0"] + note["t1"]) / 2.0
    return any(a <= mid < b for a, b in skip)


def transform(x: np.ndarray, sr: int, stretch: float = 1.0, semitones: float = 0.0, tune: dict[str, Any] | None = None) -> np.ndarray:
    """stretch＝長度倍率（2＝變兩倍長）；tune＝{strength 0..1, scale: 音級清單或 None, skip: [[t0, t1]]}（原檔秒數）。"""
    import pedalboard as pb

    n = x.shape[1]
    pitch: Any = float(semitones)
    if tune and float(tune["strength"]) > 0:
        curve = np.zeros(int(np.ceil(n / (sr * HOP_S))) + 1)
        for nt in analyse(x, sr):
            if not is_skipped(nt, tune.get("skip") or []):
                d = (nearest_in_scale(nt["pitch"], tune.get("scale")) - nt["pitch"]) * float(tune["strength"])
                curve[int(round(nt["t0"] / HOP_S)) : int(round(nt["t1"] / HOP_S))] = d
        curve = np.convolve(np.pad(curve, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        if np.any(np.abs(curve) > 1e-4):
            pitch = np.interp(np.arange(n) / (sr * HOP_S), np.arange(curve.size), curve) + float(semitones)
    if np.ndim(pitch) == 0 and pitch == 0.0 and stretch == 1.0:
        return x
    mono = bool(np.array_equal(x[0], x[-1]))  # 左右相同（單聲道錄音）只算一次
    src = x[:1] if mono else x
    pad = int(0.1 * sr)  # 開頭墊靜音，避開伸縮器暖機造成的起音延遲
    src = np.pad(src, ((0, 0), (pad, pad)))
    factor: Any = 1.0 / float(stretch)
    if np.ndim(pitch):
        pitch = np.pad(pitch, pad, mode="edge")
        factor = np.full(pitch.size, factor)
    y = pb.time_stretch(np.ascontiguousarray(src, dtype=np.float32), float(sr), stretch_factor=factor, pitch_shift_in_semitones=pitch)
    off, want = int(round(pad * float(stretch))), int(round(n * float(stretch)))
    y = y[:, off : off + want]
    y = np.pad(y, ((0, 0), (0, want - y.shape[1])))
    return np.ascontiguousarray(np.repeat(y, x.shape[0], axis=0) if mono else y, dtype=np.float32)
