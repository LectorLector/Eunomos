"""內建取樣器：鼓墊（pads）或單一取樣當旋律樂器（melodic）。純函式、決定性，零亂數。

力度 → 音量：gain = (max(25, min(127, vel)) / 127) ** 1.7（25 以下視同 25；127＝原音量、90≈-5 dB、25≈-24 dB）。
pitch／melodic 依音高重新取樣；choke 同組（>0）互斷，被切掉的聲音做 5 ms 淡出。
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CHOKE_S = 0.005
SAMPLER_VERSION = "sampler-1"
_VEL_EXP = 1.7


def velocity_gain(vel: int) -> float:
    return (max(25, min(127, int(vel))) / 127.0) ** _VEL_EXP


def sample_files(cfg: dict[str, Any]) -> list[str]:
    """設定中引用到的取樣檔（相對專案資料夾），排序去重。"""
    files = [p["file"] for p in (cfg.get("pads") or {}).values()]
    if cfg.get("melodic"):
        files.append(cfg["melodic"]["file"])
    return sorted(set(files))


def _resample(x: np.ndarray, ratio: float) -> np.ndarray:
    """長度變成 1/ratio（ratio>1＝升高音高）。"""
    f = Fraction(ratio).limit_denominator(1000)
    if f == 1:
        return x
    return resample_poly(x, f.denominator, f.numerator, axis=1).astype(np.float32)


def _load(project_dir: Path, rel: str, sr: int) -> np.ndarray:
    path = Path(project_dir) / rel
    if not path.is_file():
        raise FileNotFoundError(f"找不到取樣檔：{rel}（專案資料夾 {project_dir}）")
    arr, src_sr = sf.read(str(path), always_2d=True, dtype="float32")
    x = arr.T
    x = np.vstack([x[0], x[0]]) if x.shape[0] == 1 else x[:2]
    return x if src_sr == sr else _resample(x, src_sr / sr)


def render_sampler(cfg: dict[str, Any], notes: list, project_dir: Path, sr: int, dur: float) -> np.ndarray:
    """notes＝(起秒, 迄秒, 音高, 力度, …) 清單；回傳 (2, n) float32。沒對到墊的音高不出聲。"""
    n_total = int(dur * sr)
    out = np.zeros((2, n_total), dtype=np.float32)
    mel = cfg.get("melodic")
    pads = {int(k): v for k, v in (cfg.get("pads") or {}).items()}
    cache: dict[tuple[str, float], np.ndarray] = {}

    def sample(rel: str, semis: float) -> np.ndarray:
        if (rel, semis) not in cache:
            cache[(rel, semis)] = _resample(_load(project_dir, rel, sr), 2.0 ** (semis / 12.0))
        return cache[(rel, semis)]

    voices: list[list[Any]] = []  # 還可能被切掉的 choke 聲音：[起點樣本, 音訊, choke 組]

    def put(start: int, seg: np.ndarray) -> None:
        e = min(n_total, start + seg.shape[1])
        if e > start:
            out[:, start:e] += seg[:, : e - start]

    for note in sorted(notes, key=lambda x: (x[0], x[2])):
        start, end, pitch, vel = int(round(note[0] * sr)), int(round(note[1] * sr)), int(note[2]), int(note[3])
        if mel:
            seg = sample(mel["file"], float(pitch - int(mel.get("root", 60)))).copy()
            gain, choke = velocity_gain(vel), 0
            held = max(0, end - start)
            rel_n = int(round(float(mel.get("release_s", 0.1)) * sr))
            seg = seg[:, : held + rel_n]
            env = np.ones(seg.shape[1], dtype=np.float32)
            att = int(round(float(mel.get("attack_s", 0.005)) * sr))
            if att > 0:
                env *= np.minimum(1.0, np.arange(seg.shape[1], dtype=np.float32) / att)
            if seg.shape[1] > held and rel_n > 0:
                env[held:] *= 1.0 - np.arange(seg.shape[1] - held, dtype=np.float32) / rel_n
            seg *= env * np.float32(gain)
        else:
            pad = pads.get(pitch)
            if pad is None:
                continue
            seg = sample(pad["file"], float(pad.get("pitch", 0))).copy()
            if not pad.get("oneshot", True):  # 按住多久響多久，尾端 5 ms 收掉
                seg = seg[:, : max(0, end - start) + int(CHOKE_S * sr)]
                _ramp_out(seg, sr)
            pan = float(pad.get("pan", 0.0))
            gain = velocity_gain(vel) * 10.0 ** (float(pad.get("gain_db", 0.0)) / 20.0)
            seg[0] *= np.float32(gain * min(1.0, 1.0 - pan))
            seg[1] *= np.float32(gain * min(1.0, 1.0 + pan))
            choke = int(pad.get("choke", 0))
        if not choke:
            put(start, seg)
            continue
        for v in [v for v in voices if v[2] == choke and v[0] < start]:
            if v[0] + v[1].shape[1] > start:
                v[1] = v[1][:, : start - v[0] + int(CHOKE_S * sr)].copy()
                _ramp_out(v[1], sr)
            put(v[0], v[1])
            voices.remove(v)
        voices.append([start, seg, choke])

    for start, seg, _ in voices:
        put(start, seg)
    return out


def _ramp_out(seg: np.ndarray, sr: int) -> None:
    n = min(seg.shape[1], int(CHOKE_S * sr))
    if n > 0:
        seg[:, seg.shape[1] - n :] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
