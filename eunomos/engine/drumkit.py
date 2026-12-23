"""內建鼓組：用 numpy 合成、完全決定性（噪音來自整數雜湊），第一次使用時寫成專案的 audio/kit/*.wav。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

KIT_DIR = "audio/kit"
# 音高 → (檔名, 顯示名稱, choke 組, 峰值)
KIT: dict[int, tuple[str, str, int, float]] = {
    36: ("kick", "大鼓", 0, 0.90),
    37: ("rim", "邊擊", 0, 0.55),
    38: ("snare", "小鼓", 0, 0.75),
    39: ("clap", "拍手", 0, 0.65),
    42: ("hat_closed", "閉合踏鈸", 1, 0.35),
    45: ("tom_low", "低通鼓", 0, 0.70),
    46: ("hat_open", "開放踏鈸", 1, 0.35),
    47: ("tom_mid", "中通鼓", 0, 0.70),
    49: ("crash", "碎音鈸", 0, 0.45),
    50: ("tom_high", "高通鼓", 0, 0.70),
    51: ("ride", "疊音鈸", 0, 0.35),
    70: ("shaker", "沙鈴", 0, 0.30),
}
_METAL_HZ = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def _noise(n: int, seed: int) -> np.ndarray:
    """splitmix64：第 i 個樣本只由 (seed, i) 決定，回傳 -1..1。"""
    z = (np.arange(n, dtype=np.uint64) + (np.full(n, seed, dtype=np.uint64) << np.uint64(32))) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 52) - 1.0


def _filt(x: np.ndarray, sr: int, kind: str, *freqs: float) -> np.ndarray:
    wn = [min(f, sr * 0.45) for f in freqs]
    return sosfilt(butter(4, wn if len(wn) > 1 else wn[0], kind, fs=sr, output="sos"), x)


def _metal(t: np.ndarray, mult: float) -> np.ndarray:
    return sum(np.sign(np.sin(2 * np.pi * f * mult * t)) for f in _METAL_HZ) / len(_METAL_HZ)


def _sweep(t: np.ndarray, f_hi: float, f_lo: float, tau: float) -> np.ndarray:
    """頻率由 f_hi 指數下滑到 f_lo 的正弦。"""
    return np.sin(2 * np.pi * (f_lo * t + (f_hi - f_lo) * tau * (1.0 - np.exp(-t / tau))))


def synth(name: str, sr: int) -> np.ndarray:
    """單聲道 float32，已依峰值正規化。"""
    length, peak = {
        "kick": 0.6, "rim": 0.12, "snare": 0.45, "clap": 0.4, "hat_closed": 0.15, "hat_open": 0.9,
        "tom_low": 0.7, "tom_mid": 0.6, "tom_high": 0.5, "crash": 2.4, "ride": 2.0, "shaker": 0.2,
    }[name], next(v[3] for v in KIT.values() if v[0] == name)
    n = int(length * sr)
    t = np.arange(n) / sr
    e = lambda tau: np.exp(-t / tau)  # noqa: E731
    if name == "kick":
        y = _sweep(t, 160.0, 48.0, 0.035) * e(0.16) + 0.5 * _filt(_noise(n, 1), sr, "highpass", 1500) * e(0.0025)
    elif name == "rim":
        y = (np.sin(2 * np.pi * 1700 * t) + 0.6 * np.sin(2 * np.pi * 460 * t)) * e(0.018) + 0.5 * _noise(n, 2) * e(0.002)
    elif name == "snare":
        body = _sweep(t, 240.0, 185.0, 0.02) * e(0.07) + 0.5 * np.sin(2 * np.pi * 330 * t) * e(0.05)
        y = 0.7 * body + _filt(_noise(n, 3), sr, "bandpass", 1500, 9000) * e(0.11)
    elif name == "clap":
        env = sum(np.where(t >= d, np.exp(-(t - d) / 0.006), 0.0) for d in (0.0, 0.011, 0.023))
        env = env + np.where(t >= 0.033, np.exp(-(t - 0.033) / 0.08), 0.0)
        y = _filt(_noise(n, 4), sr, "bandpass", 900, 3500) * env
    elif name.startswith("hat"):
        src = 0.8 * _filt(_noise(n, 5), sr, "bandpass", 7000, 12000) + _filt(_metal(t, 4.0), sr, "highpass", 6500)
        y = src * e(0.03 if name == "hat_closed" else 0.22)
    elif name.startswith("tom"):
        f0 = {"tom_low": 90.0, "tom_mid": 130.0, "tom_high": 180.0}[name]
        y = _sweep(t, f0 * 1.6, f0, 0.04) * e(length / 3.5) + 0.2 * _filt(_noise(n, 6), sr, "bandpass", 300, 3000) * e(0.02)
    elif name == "crash":
        y = (_filt(_noise(n, 7), sr, "highpass", 3500) + 0.6 * _filt(_metal(t, 2.7), sr, "highpass", 3000)) * e(0.6)
    elif name == "ride":
        ping = sum(np.sin(2 * np.pi * f * t) for f in (3140.0, 4230.0, 5710.0)) / 3
        y = 0.6 * ping * e(0.35) + 0.5 * _filt(_metal(t, 5.3), sr, "highpass", 5000) * e(0.5)
    else:  # shaker：顆粒甩到底的包絡（起音 15 ms）
        y = _filt(_noise(n, 8), sr, "bandpass", 5000, 11000) * np.minimum(1.0, t / 0.015) * e(0.045)
    tail = int(0.005 * sr)
    y[-tail:] *= np.linspace(1.0, 0.0, tail)
    return (y * (peak / np.max(np.abs(y)))).astype(np.float32)


def kit_pads() -> dict[str, dict[str, Any]]:
    return {
        str(p): {"file": f"{KIT_DIR}/{f}.wav", "name": label, "gain_db": 0.0, "pan": 0.0, "pitch": 0, "choke": choke, "oneshot": True}
        for p, (f, label, choke, _pk) in KIT.items()
    }


def write_kit(project_dir: Path, sr: int) -> None:
    """缺哪個寫哪個；已存在的檔案不覆蓋（使用者可自行替換）。"""
    d = Path(project_dir) / KIT_DIR
    d.mkdir(parents=True, exist_ok=True)
    for name, *_ in KIT.values():
        path = d / f"{name}.wav"
        if not path.is_file():
            sf.write(str(path), synth(name, sr), sr, subtype="FLOAT")
