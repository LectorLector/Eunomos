"""內建空間殘響：用算出來的廳堂脈衝響應做卷積，不需要任何插件。

脈衝響應由固定種子的雜訊組成，同樣的參數永遠得到同樣的聲音。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, oaconvolve, sosfilt

ROOM_VERSION = "room-1"
# 頻帶上限（Hz）→ 這個頻帶的殘響時間倍數：真實空間的高頻衰減得比較快
BANDS = ((250, 1.1), (1000, 1.0), (3000, 0.85), (7000, 0.6), (None, 0.38))
# 早期反射：（毫秒、左、右），越晚越密、越小聲
EARLY = (
    (7.1, 0.80, 0.42), (11.3, 0.38, 0.76), (17.9, 0.62, 0.50), (23.7, 0.44, 0.60), (31.1, 0.52, 0.34),
    (38.9, 0.30, 0.47), (47.3, 0.36, 0.28), (55.9, 0.24, 0.33), (66.1, 0.26, 0.20), (77.9, 0.17, 0.23),
)


@lru_cache(maxsize=8)
def room_response(sr: int, rt60_s: float, lowcut_hz: float, highcut_hz: float) -> np.ndarray:
    n = int(sr * min(12.0, max(0.3, rt60_s * 1.25)))
    t = np.arange(n) / sr
    rng = np.random.default_rng(20260101)
    tail = np.zeros((2, n))
    low = 20.0
    for top, factor in BANDS:
        noise = rng.standard_normal((2, n))
        if top is None or top >= sr * 0.45:
            sos = butter(2, low, btype="highpass", fs=sr, output="sos")
        else:
            sos = butter(2, [low, top], btype="bandpass", fs=sr, output="sos")
        tail += sosfilt(sos, noise, axis=1) * 10.0 ** (-3.0 * t / (rt60_s * factor))
        if top is None or top >= sr * 0.45:
            break
        low = top
    rise = int(0.03 * sr)  # 尾音慢慢長出來，才不會蓋住起音
    tail[:, :rise] *= np.linspace(0.0, 1.0, rise) ** 2
    tail /= np.sqrt(np.mean(np.sum(tail**2, axis=1)))
    out = tail
    for ms, left, right in EARLY:
        i = int(ms * sr / 1000)
        out[0, i] += 0.35 * left
        out[1, i] += 0.35 * right
    high = min(highcut_hz, sr * 0.45)
    out = sosfilt(butter(2, max(10.0, min(lowcut_hz, high * 0.8)), btype="highpass", fs=sr, output="sos"), out, axis=1)
    out = sosfilt(butter(2, high, btype="lowpass", fs=sr, output="sos"), out, axis=1)
    out = out.astype(np.float32)
    out.setflags(write=False)
    return out


def render_room(
    audio: np.ndarray, sample_rate: int, rt60_s: float, predelay_ms: float, lowcut_hz: float, highcut_hz: float
) -> np.ndarray:
    """回傳與輸入等長的 100% 濕聲 (2, N)。"""
    ir = room_response(int(sample_rate), float(rt60_s), float(lowcut_hz), float(highcut_hz))
    n = audio.shape[1]
    delay = int(sample_rate * predelay_ms / 1000)
    x = np.asarray(audio, dtype=np.float32)
    out = np.zeros((2, n), dtype=np.float32)
    if n <= delay or not np.any(x):
        return out
    # 左右各有自己的尾音，再混一點對側，讓偏一邊的樂器也充滿整個空間
    feed = 0.8 * x + 0.2 * x[::-1]
    out[:, delay:] = oaconvolve(feed, ir, axes=1)[:, : n - delay]
    return out
