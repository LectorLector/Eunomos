"""母帶純線性增益處理。

整首音訊只乘以單一常數，將真峰值對齊至 recipe 指定目標（預設 -1.6 dBTP，永遠 ≤ -1.5 dBTP）。
本模組絕不匯入任何動態處理模組，亦不鎖定固定響度目標。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .measure import lufs, true_peak_db


def _find_tail_end(y: np.ndarray, thr: float) -> int | None:
    """從尾端分塊反向尋找最後一個超過門檻的樣本索引（避免整首複製與掃描）。"""
    n = y.shape[1]
    chunk = 262144
    thr_t = y.dtype.type(thr)
    for end in range(n, 0, -chunk):
        start = max(0, end - chunk)
        seg_l = y[0, start:end]
        seg_r = y[1, start:end]
        mask = (np.abs(seg_l) > thr_t) | (np.abs(seg_r) > thr_t)
        if np.any(mask):
            idx = np.flatnonzero(mask)[-1]
            return int(start + idx)
    return None


def apply_linear_gain_master(
    mix: np.ndarray,
    sr: int,
    tp_target_dbtp: float = -1.6,
    tp_ceiling_dbtp: float = -1.5,
    tail_trim_threshold_db: float = -80.0,
    tail_pad_s: float = 0.5,
    tail_fade_out_s: float = 0.5,
    trim_tail: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """純線性常數增益母帶。

    回傳 (mastered_stereo, master_info_dict)。
    """
    if tp_target_dbtp > -1.5 or tp_ceiling_dbtp > -1.5:
        raise ValueError("真峰值目標與上限必須 ≤ -1.5 dBTP")
    target = min(float(tp_target_dbtp), float(tp_ceiling_dbtp))

    x = np.asarray(mix)
    if x.dtype not in (np.float32, np.float64):
        x = x.astype(np.float64)

    if x.shape[1] >= 262144:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tp = pool.submit(true_peak_db, x)
            f_lu = pool.submit(lufs, x, sr)
            tp0 = f_tp.result()
            l_mix = f_lu.result()
    else:
        tp0 = true_peak_db(x)
        l_mix = lufs(x, sr)

    gain_db = target - tp0
    gain_scalar = 10.0 ** (gain_db / 20.0)
    y = x * x.dtype.type(gain_scalar)

    if trim_tail and y.shape[1] > 0:
        thr = 10.0 ** (float(tail_trim_threshold_db) / 20.0)
        last_idx = _find_tail_end(y, thr)
        if last_idx is not None:
            end_idx = min(y.shape[1], last_idx + int(round(tail_pad_s * sr)))
            if end_idx < y.shape[1]:
                y = y[:, :end_idx].copy()
        fade_n = min(y.shape[1], int(round(tail_fade_out_s * sr)))
        if fade_n > 1:
            y[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=y.dtype)

    info = {
        "mode": "linear_gain",
        "method": "純線性增益（整首乘一個常數），不鎖固定響度",
        "rule": f"真峰值對到 {target:.1f} dBTP",
        "mix_LUFS_before": round(float(l_mix), 2),
        "mix_TP_before": round(float(tp0), 2),
        "linear_gain_dB": round(float(gain_db), 2),
        "linear_gain_scalar": float(gain_scalar),
        "dur_s": round(y.shape[1] / float(sr), 2),
    }
    return y, info
