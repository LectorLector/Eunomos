"""獨立真峰值保護模式（僅在 recipe 明寫 master.mode = "tp_limiter" 時載入）。

本模組與 master.py（純線性增益預設路徑）完全隔離，僅於流行／搖滾明確指定時選用。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import resample_poly

from .measure import lufs, true_peak_db


def apply_tp_ceiling_mode(
    mix: np.ndarray,
    sr: int,
    ceiling_dbtp: float = -1.5,
    lookahead_ms: float = 5.0,
    release_ms: float = 200.0,
    block_size: int = 16,
    tail_trim_threshold_db: float = -80.0,
    tail_pad_s: float = 0.5,
    tail_fade_out_s: float = 0.5,
    target_lufs: float | None = None,
    max_reduction_db: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """前瞻真峰值上限保護，只壓下超過 ceiling_dbtp 的瞬間。

    給了 target_lufs 就先把整首往那個響度推，但峰值最多壓 max_reduction_db，寧可小聲也不壓扁。
    """
    if ceiling_dbtp > -1.5:
        raise ValueError("真峰值上限必須 ≤ -1.5 dBTP")

    x = np.asarray(mix, dtype=np.float64)
    n = x.shape[1]
    tp0 = true_peak_db(x)
    l_mix = lufs(x, sr)

    push_db = 0.0
    if target_lufs is not None and np.isfinite(l_mix):
        push_db = min(float(target_lufs) - l_mix, float(ceiling_dbtp) + float(max_reduction_db) - tp0)
    push = 10.0 ** (push_db / 20.0)
    x = x * push

    ceil_lin = 10.0 ** (float(ceiling_dbtp) / 20.0)
    n_blocks = (n + block_size - 1) // block_size
    # 每一小塊的 4 倍真峰值決定要壓多少。增益最後一定要平滑，相鄰的取樣不能跳階，否則會有爆音。
    peaks = np.zeros(n_blocks)
    for ch in x:
        up = np.abs(resample_poly(ch, 4, 1))[: 4 * n]
        up = np.pad(up, (0, 4 * n_blocks * block_size - up.shape[0]))
        peaks = np.maximum(peaks, up.reshape(n_blocks, 4 * block_size).max(axis=1))
    need = np.minimum(1.0, ceil_lin / np.maximum(peaks, 1e-12))
    half = max(1, int(round(sr * lookahead_ms / 1000.0 / block_size)))  # 平滑窗的半寬，單位是塊
    env = minimum_filter1d(need, 2 * half + 3, mode="nearest").tolist()  # 多留一塊給取樣間的內插
    rel = float(np.exp(-block_size / max(1.0, sr * release_ms / 1000.0)))
    cur = 1.0
    for i, want in enumerate(env):
        cur = want if want < cur else rel * cur + (1.0 - rel) * want
        env[i] = cur
    win = np.hanning(2 * half + 3)[1:-1]
    smooth = np.convolve(np.pad(np.asarray(env), half, mode="edge"), win / win.sum(), mode="valid")
    gain = np.interp(np.arange(n), (np.arange(n_blocks) + 0.5) * block_size, smooth)
    y = x * gain

    # 最終以單一常數微調確保 4x 真峰值嚴格 ≤ ceiling_dbtp
    tp_after = true_peak_db(y)
    if tp_after > ceiling_dbtp:
        y = y * (10.0 ** ((ceiling_dbtp - tp_after) / 20.0))

    if y.shape[1] > 0:
        tail = np.max(np.abs(y), axis=0)
        thr = 10.0 ** (float(tail_trim_threshold_db) / 20.0)
        last = np.where(tail > thr)[0]
        if len(last) > 0:
            end_idx = min(y.shape[1], int(last[-1]) + int(round(tail_pad_s * sr)))
            y = y[:, :end_idx].copy()
        fade_n = min(y.shape[1], int(round(tail_fade_out_s * sr)))
        if fade_n > 1:
            y[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    info = {
        "mode": "tp_limiter",
        "ceiling_dBTP": float(ceiling_dbtp),
        "mix_LUFS_before": round(float(l_mix), 2),
        "mix_TP_before": round(float(tp0), 2),
        "tp_after_dBTP": round(true_peak_db(y), 2),
        "linear_gain_dB": round(float(push_db), 2),
        "linear_gain_scalar": float(push),
        "min_gain_dB": round(float(20.0 * np.log10(max(float(np.min(gain, initial=1.0)), 1e-12))), 2),
        "dur_s": round(y.shape[1] / float(sr), 2),
    }
    return y, info
