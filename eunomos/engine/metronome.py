"""節拍器：依速度／拍號地圖算出拍點與點擊聲。只給即時播放用，永遠不進離線混音。"""

from __future__ import annotations

from typing import Any

import numpy as np

ACCENT_HZ, BEAT_HZ, CLICK_S = 1760.0, 1175.0, 0.03


def click_positions(model: Any, sr: int, n_samples: int) -> tuple[list[tuple[int, bool]], list[int]]:
    """回傳 ([(樣本位置, 是否重拍)], [各小節起點樣本])；小節起點最後一個 >= n_samples。"""
    clicks: list[tuple[int, bool]] = []
    bars: list[int] = []
    sigs = model.timesig_events()
    bar = 1
    while True:
        t0 = model.bar_to_tick(bar)
        bars.append(int(round(model.tick_to_seconds(t0) * sr)))
        if bars[-1] >= n_samples and bar > 1:
            return clicks, bars
        den = 4
        for tick, _num, d in sigs:
            if tick <= t0:
                den = d
        step = max(1, model.tpb * 4 // den)
        for k, tick in enumerate(range(t0, t0 + model.bar_length_ticks(bar), step)):
            clicks.append((int(round(model.tick_to_seconds(tick) * sr)), k == 0))
        bar += 1


def render_clicks(model: Any, sr: int, n_samples: int) -> tuple[np.ndarray, list[int]]:
    """單聲道點擊聲（長度＝最後一個小節起點）與各小節起點。"""
    clicks, bars = click_positions(model, sr, n_samples)
    t = np.arange(int(CLICK_S * sr)) / sr
    env = np.exp(-t * 150.0)
    hi = (0.5 * env * np.sin(2 * np.pi * ACCENT_HZ * t + np.pi / 2)).astype(np.float32)
    lo = (0.3 * env * np.sin(2 * np.pi * BEAT_HZ * t + np.pi / 2)).astype(np.float32)
    out = np.zeros(bars[-1], dtype=np.float32)
    for pos, accent in clicks:
        seg = (hi if accent else lo)[: max(0, len(out) - pos)]
        out[pos : pos + len(seg)] += seg
    return out, bars
