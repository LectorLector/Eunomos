"""混音層確定性 DSP 基礎函式（EQ、低架、等功率擺位、自動置中、升餘弦包絡、M/S）。"""

from __future__ import annotations

import numpy as np
import pedalboard


def corr(x: np.ndarray) -> float | None:
    """立體聲相位相關係數（只計算有聲樣本 max(|L|,|R|) > 1e-5）。"""
    l_ch = x[0]
    r_ch = x[1]
    n = l_ch.shape[0]
    if n <= 10:
        return None
    # 分塊累加精確計算 Pearson 相關係數，避免在長音檔建立大型臨時陣列
    cnt = 0
    sum_l = 0.0
    sum_r = 0.0
    sum_ll = 0.0
    sum_rr = 0.0
    sum_lr = 0.0
    chunk = 262144
    for i in range(0, n, chunk):
        la = l_ch[i : i + chunk]
        ra = r_ch[i : i + chunk]
        mask = (np.abs(la) > 1e-5) | (np.abs(ra) > 1e-5)
        c = int(mask.sum())
        if c == 0:
            continue
        lv = la[mask].astype(np.float64, copy=False)
        rv = ra[mask].astype(np.float64, copy=False)
        cnt += c
        sum_l += float(lv.sum())
        sum_r += float(rv.sum())
        sum_ll += float(np.dot(lv, lv))
        sum_rr += float(np.dot(rv, rv))
        sum_lr += float(np.dot(lv, rv))
    if cnt <= 10:
        return None
    num = cnt * sum_lr - sum_l * sum_r
    den_l = max(cnt * sum_ll - sum_l * sum_l, 0.0)
    den_r = max(cnt * sum_rr - sum_r * sum_r, 0.0)
    den = float(np.sqrt(den_l * den_r))
    if den <= 1e-30:
        return None
    return round(float(np.clip(num / den, -1.0, 1.0)), 3)


def peq(x: np.ndarray, freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """單頻段參數式峰值等化器。"""
    board = pedalboard.Pedalboard(
        [pedalboard.PeakFilter(cutoff_frequency_hz=float(freq_hz), gain_db=float(gain_db), q=float(q))]
    )
    out = board(x.astype(np.float32, copy=False), int(sr))
    return out.astype(x.dtype, copy=False)


def low_shelf(x: np.ndarray, freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """低架濾波器。"""
    board = pedalboard.Pedalboard(
        [pedalboard.LowShelfFilter(cutoff_frequency_hz=float(freq_hz), gain_db=float(gain_db), q=float(q))]
    )
    out = board(x.astype(np.float32, copy=False), int(sr))
    return out.astype(x.dtype, copy=False)


def high_shelf(x: np.ndarray, freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """高架濾波器。"""
    board = pedalboard.Pedalboard(
        [pedalboard.HighShelfFilter(cutoff_frequency_hz=float(freq_hz), gain_db=float(gain_db), q=float(q))]
    )
    out = board(x.astype(np.float32, copy=False), int(sr))
    return out.astype(x.dtype, copy=False)


def pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    """等功率立體聲擺位（pan ∈ [-1, +1]；pan=0 時左右皆乘 1.0）。"""
    p = float(pan)
    if p == 0.0:
        return x
    ang = (p + 1.0) * np.pi / 4.0
    gl = x.dtype.type(np.cos(ang) * np.sqrt(2.0))
    gr = x.dtype.type(np.sin(ang) * np.sqrt(2.0))
    out = np.empty_like(x)
    np.multiply(x[0], gl, out=out[0])
    np.multiply(x[1], gr, out=out[1])
    return out


def compute_auto_center_pan(x: np.ndarray, after_center: float = 0.0) -> tuple[float, float]:
    """依有聲區間左右能量計算置中擺位並加上偏移量，回傳 (pan, stem_L_minus_R_dB)。"""
    l_ch = x[0]
    r_ch = x[1]
    n = l_ch.shape[0]
    cnt = 0
    sum_ll = 0.0
    sum_rr = 0.0
    chunk = 262144
    for i in range(0, n, chunk):
        la = l_ch[i : i + chunk]
        ra = r_ch[i : i + chunk]
        mask = (np.abs(la) > 1e-4) | (np.abs(ra) > 1e-4)
        c = int(mask.sum())
        if c == 0:
            continue
        lv = la[mask].astype(np.float64, copy=False)
        rv = ra[mask].astype(np.float64, copy=False)
        cnt += c
        sum_ll += float(np.dot(lv, lv))
        sum_rr += float(np.dot(rv, rv))
    if cnt == 0:
        return float(after_center), 0.0
    l_energy = sum_ll / cnt
    r_energy = sum_rr / cnt
    r = float(np.sqrt(l_energy / max(r_energy, 1e-20)))
    pan = float(np.arctan(r) / (np.pi / 4.0) - 1.0) + float(after_center)
    lr_db = round(float(20.0 * np.log10(max(r, 1e-12))), 2)
    return pan, lr_db


def apply_ms_widen(
    x: np.ndarray,
    side_db: float,
    min_corr: float = 0.5,
) -> tuple[np.ndarray, dict[str, float | bool | None]]:
    """M/S 側聲道展開；若原始相關係數低於 min_corr 則拒絕套用並記錄。"""
    c0 = corr(x)
    if c0 is not None and c0 < min_corr:
        return x, {"applied": False, "side_dB": side_db, "corr_before": c0, "corr_after": c0}
    scale = x.dtype.type(10.0 ** (float(side_db) / 20.0))
    half = x.dtype.type(0.5)
    m_sig = (x[0] + x[1]) * half
    s_sig = (x[0] - x[1]) * (half * scale)
    y = np.empty_like(x)
    np.add(m_sig, s_sig, out=y[0])
    np.subtract(m_sig, s_sig, out=y[1])
    return y, {"applied": True, "side_dB": side_db, "corr_before": c0, "corr_after": corr(y)}


def raised_cosine_envelope(n: int, sr: int, window_s: tuple[float, float, float, float]) -> np.ndarray:
    """計算升餘弦段落自動化包絡（0→1→1→0）。"""
    a0, a1, b0, b1 = (float(v) for v in window_s)
    tt = np.arange(n, dtype=np.float64) / float(sr)
    env = np.clip(np.minimum((tt - a0) / (a1 - a0), (b1 - tt) / (b1 - b0)), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * env)
