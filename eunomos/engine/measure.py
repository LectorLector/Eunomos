"""音訊量測與逐音掉音檢查模組。

涵蓋：pyloudnorm LUFS、4x 超取樣真峰值、FFmpeg ebur128、分段 RMS、立體聲相關、
轉單聲道能量損失，以及 MIDI 音符對乾聲分軌的逐音掉音掃描。
"""

from __future__ import annotations

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import firwin, upfirdn

_TP_FIR_4X = (4.0 * firwin(81, 0.25, window=("kaiser", 5.0))).astype(np.float32)

from eunomos.files import NO_WINDOW

from .dsp import corr
from .midi_io import NoteTuple


def lufs(x: np.ndarray, sr: int) -> float:
    """整合響度（LUFS，使用 pyloudnorm）。"""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[1] < int(0.4 * sr):
        arr = np.pad(arr, ((0, 0), (0, int(0.4 * sr) - arr.shape[1])))
    return float(pyln.Meter(int(sr)).integrated_loudness(arr.T))


def _channel_true_peak(ch: np.ndarray) -> float:
    n = ch.shape[0]
    chunk = 131072
    overlap = 32
    peak = float(np.max(np.abs(ch)))
    # 保守跳過上限：4x 內插真峰值不可能超過區段樣本峰值的 2 倍
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        cmax = float(np.max(np.abs(ch[start:end])))
        if cmax * 2.0 <= peak:
            continue
        a = max(0, start - overlap)
        b = min(n, end + overlap)
        up = upfirdn(_TP_FIR_4X, ch[a:b], up=4, down=1)
        trim_l = (start - a) * 4 + 40
        trim_r = trim_l + (end - start) * 4
        p = float(np.max(np.abs(up[trim_l:trim_r])))
        if p > peak:
            peak = p
    return peak


def true_peak_db(x: np.ndarray) -> float:
    """4 倍超取樣真峰值（dBTP，雙聲道平行分塊計算）。"""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return -240.0
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 262144:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_channel_true_peak, arr[0])
            f1 = pool.submit(_channel_true_peak, arr[1])
            peak = max(f0.result(), f1.result())
    else:
        peak = max(_channel_true_peak(arr[c]) for c in range(arr.shape[0]))
    return float(20.0 * np.log10(peak + 1e-12))


def ebur128(path: str | Path, ffmpeg: str = "ffmpeg") -> dict[str, float]:
    """透過 FFmpeg ebur128 量測檔案的整合響度（I_LUFS）、LRA（LRA_LU）與真峰值（TP_dBTP）。"""
    proc = subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **NO_WINDOW,
    )
    stderr = proc.stderr or ""
    idx = stderr.rfind("Summary:")
    if idx < 0:
        raise RuntimeError(f"ffmpeg ebur128 未輸出 Summary：{stderr[-300:]}")
    summary = stderr[idx:]

    def _grab(key: str) -> float:
        m = re.search(key + r":\s+(-?[\d.]+|-inf)", summary)
        if not m:
            raise RuntimeError(f"ffmpeg ebur128 缺少欄位 {key}")
        return float(m.group(1))

    return {
        "I_LUFS": _grab("I"),
        "LRA_LU": _grab("LRA"),
        "TP_dBTP": _grab("Peak"),
    }


def mono_loss_db(x: np.ndarray) -> float:
    """計算立體聲轉單聲道後的能量損失（dB；0 dB 為無損失，負值代表相消損失）。"""
    arr = np.asarray(x, dtype=np.float64)
    stereo_energy = float(np.mean(0.5 * (arr[0] ** 2 + arr[1] ** 2)))
    mono = 0.5 * (arr[0] + arr[1])
    mono_energy = float(np.mean(mono ** 2))
    if stereo_energy <= 1e-20:
        return 0.0
    return round(float(10.0 * np.log10(max(mono_energy, 1e-20) / stereo_energy)), 2)


def measure_sections(
    x: np.ndarray,
    sr: int,
    bar_times: list[float],
    sections: list[dict[str, Any]],
) -> dict[str, Any]:
    """依 MIDI 小節線計算各段落 RMS（dB）、最輕段、最響段與段落動態落差。"""
    arr = np.asarray(x, dtype=np.float64)
    mono2 = np.mean(arr ** 2, axis=0)
    out_secs: list[dict[str, Any]] = []
    for sec in sections:
        b0 = int(sec["bar_start"])
        b1 = int(sec["bar_end"])
        t0 = bar_times[b0 - 1]
        t1 = bar_times[b1]
        a = max(0, int(t0 * sr))
        b = min(len(mono2), int(t1 * sr))
        seg = mono2[a:b] if b > a else np.zeros(1, dtype=np.float64)
        rms_db = round(float(10.0 * np.log10(float(seg.mean()) + 1e-20)), 2)
        seg_pk = np.abs(arr[:, a:b]).max() if b > a else 0.0
        peak_db = round(float(20.0 * np.log10(float(seg_pk) + 1e-10)), 2)
        out_secs.append(
            {
                "段落": sec["name"],
                "小節": f"{b0}–{b1}",
                "時間": f"{int(t0 // 60)}:{t0 % 60:05.2f}–{int(t1 // 60)}:{t1 % 60:05.2f}",
                "RMS_dB": rms_db,
                "Peak_dB": peak_db,
            }
        )
    rms_vals = [s["RMS_dB"] for s in out_secs]
    return {
        "sections": out_secs,
        "最輕段": out_secs[int(np.argmin(rms_vals))]["段落"] if out_secs else None,
        "最響段": out_secs[int(np.argmax(rms_vals))]["段落"] if out_secs else None,
        "最輕到最響_dB": round(max(rms_vals) - min(rms_vals), 2) if out_secs else 0.0,
        "stereo_corr": corr(arr),
        "mono_loss_dB": mono_loss_db(arr),
    }


def check_dropouts(
    parts_notes: dict[str, list[NoteTuple]],
    stems: dict[str, np.ndarray | Path],
    sr: int,
    threshold_db: float = -60.0,
) -> dict[str, Any]:
    """逐音掃描乾聲分軌：每個音起音後 [0.05s, min(0.35s, max(dur, 0.1s))] 峰值與 RMS。

    峰值低於 threshold_db（預設 -60 dBFS）判為掉音。
    """
    dropouts: list[dict[str, Any]] = []
    checked = 0
    for part_name, notes in parts_notes.items():
        if not notes or part_name not in stems:
            continue
        src = stems[part_name]
        if isinstance(src, (str, Path)):
            arr, _ = sf.read(str(src), always_2d=True, dtype="float64")
            x = arr.T
        else:
            x = np.asarray(src, dtype=np.float64)
        n_total = x.shape[1]
        for nt in notes:
            checked += 1
            a = min(n_total, max(0, int((nt[0] + 0.05) * sr)))
            b = min(n_total, max(a + 1, int(min(nt[0] + 0.35, max(nt[1], nt[0] + 0.10)) * sr)))
            seg = x[:, a:b] if b > a else np.zeros((2, 1), dtype=np.float64)
            pk_db = float(20.0 * np.log10(float(np.max(np.abs(seg))) + 1e-12))
            rms_db = float(10.0 * np.log10(float(np.mean(seg ** 2)) + 1e-20))
            if pk_db < threshold_db:
                dropouts.append(
                    {
                        "part": part_name,
                        "time_s": round(nt[0], 2),
                        "pitch": nt[2],
                        "vel": nt[3],
                        "bar": nt[4],
                        "peak_dBFS": round(pk_db, 1),
                        "rms_dBFS": round(rms_db, 1),
                    }
                )
    return {
        "checked_notes": checked,
        "dropout_count": len(dropouts),
        "dropouts": dropouts,
    }


def verify_rendered_stem(
    wav_path: str | Path,
    notes: list[tuple[float, float, int, int]],
    *,
    stem_name: str = "stem",
    sr: int = 48000,
    silent_rms_dbfs: float = -120.0,
    dropout_threshold_dbfs: float = -70.0,
) -> tuple[bool, str, dict[str, Any]]:
    """渲染後驗證單一分軌：(a) 不為全靜音；(b) MIDI 有音符處不掉音。

    回傳 `(ok, reason, details)`。
    """
    p = Path(wav_path)
    if not p.is_file():
        return False, f"分軌檔案不存在：{p}", {"rms_dbfs": -240.0, "dropouts": len(notes)}
    if not notes:
        return True, "無音符（略過檢查）", {"rms_dbfs": -240.0, "dropouts": 0, "checked_notes": 0}

    data, file_sr = sf.read(str(p), always_2d=True, dtype="float64")
    if data.size == 0:
        return False, "分軌音訊長度為 0", {"rms_dbfs": -240.0, "dropouts": len(notes)}

    rms = float(np.sqrt(np.mean(data ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))
    if rms_dbfs <= silent_rms_dbfs:
        return (
            False,
            f"整軌全靜音（RMS={rms_dbfs:.1f} dBFS <= {silent_rms_dbfs:.1f} dBFS）",
            {"rms_dbfs": round(rms_dbfs, 2), "dropouts": len(notes), "checked_notes": len(notes)},
        )

    rep = check_dropouts(
        {stem_name: notes},
        {stem_name: p},
        sr=int(file_sr),
        threshold_db=dropout_threshold_dbfs,
    )
    drop_list = rep.get("dropouts") or []
    checked_n = int(rep.get("total_notes", len(notes)))
    if len(drop_list) > 0:
        sample = drop_list[0]
        return (
            False,
            f"偵測到掉音 {len(drop_list)}/{checked_n} 個音符（首筆：{sample}）",
            {"rms_dbfs": round(rms_dbfs, 2), "dropout_count": len(drop_list), "checked_notes": checked_n, **rep},
        )

    return (
        True,
        f"驗證通過（RMS={rms_dbfs:.1f} dBFS，{checked_n} 音 0 掉音）",
        {"rms_dbfs": round(rms_dbfs, 2), "dropout_count": 0, "checked_notes": checked_n, **rep},
    )
