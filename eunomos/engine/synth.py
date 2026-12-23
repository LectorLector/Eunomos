"""內建合成器：兩個振盪器、雜訊、濾波器、兩組包絡和一個低頻振盪。純函式，同樣的音符每次都做出一樣的聲音。"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import lfilter, sosfilt

SYNTH_VERSION = "synth-1"
WAVES = ("sine", "triangle", "saw", "square")
LFO_TARGETS = ("pitch", "cutoff", "volume")
STEP = 64  # 濾波器每 64 個樣本更新一次

# 參數：預設值、最小、最大
PARAMS: dict[str, tuple[float, float, float]] = {
    "mix": (0.4, 0, 1), "semi": (0, -24, 24), "detune": (8, 0, 100), "unison": (1, 1, 7), "width": (0.5, 0, 1),
    "sub": (0, 0, 1), "noise": (0, 0, 1),
    "cutoff": (6000, 40, 18000), "reso": (0.15, 0, 0.95), "env": (0, -48, 60), "key": (0.4, 0, 1),
    "attack": (0.01, 0.001, 8), "decay": (0.3, 0.001, 8), "sustain": (0.7, 0, 1), "release": (0.3, 0.005, 10),
    "f_attack": (0.005, 0.001, 8), "f_decay": (0.4, 0.001, 8), "f_sustain": (0.2, 0, 1), "f_release": (0.3, 0.005, 10),
    "lfo_rate": (5, 0.05, 20), "lfo_depth": (0, 0, 1), "glide": (0, 0, 1), "drive": (0, 0, 1), "volume": (0, -24, 12),
}
CHOICES: dict[str, tuple[str, ...]] = {"wave1": WAVES, "wave2": WAVES, "lfo": LFO_TARGETS, "mode": ("poly", "mono")}
DEFAULT: dict[str, Any] = {**{k: v[0] for k, v in PARAMS.items()}, "wave1": "saw", "wave2": "saw", "lfo": "pitch", "mode": "poly"}

PRESETS: dict[str, dict[str, Any]] = {
    "soft_pad": {"wave1": "saw", "wave2": "triangle", "unison": 5, "detune": 14, "cutoff": 1400, "env": 8, "attack": 1.2, "decay": 1.5,
                 "sustain": 0.8, "release": 2.5, "f_attack": 1.8, "f_sustain": 0.5, "lfo": "cutoff", "lfo_rate": 0.18, "lfo_depth": 0.25, "volume": -3},
    "round_bass": {"wave1": "square", "wave2": "sine", "semi": -12, "mix": 0.5, "sub": 0.4, "cutoff": 500, "env": 18, "decay": 0.5, "sustain": 0.6,
                   "release": 0.12, "f_decay": 0.25, "f_sustain": 0.1, "mode": "mono", "width": 0, "volume": -2},
    "bright_lead": {"wave1": "saw", "wave2": "square", "unison": 3, "detune": 10, "cutoff": 5200, "reso": 0.25, "env": 12, "sustain": 0.85,
                    "release": 0.25, "lfo_depth": 0.12, "glide": 0.06, "mode": "mono", "volume": -4},
    "pluck": {"wave1": "saw", "wave2": "triangle", "detune": 5, "cutoff": 900, "env": 40, "decay": 0.5, "sustain": 0, "release": 0.4, "f_decay": 0.16, "f_sustain": 0},
    "glass_bell": {"wave1": "sine", "wave2": "sine", "semi": 19, "mix": 0.35, "cutoff": 12000, "decay": 2.2, "sustain": 0, "release": 1.8, "detune": 3},
    "warm_keys": {"wave1": "triangle", "wave2": "sine", "semi": 12, "mix": 0.25, "cutoff": 2600, "env": 14, "decay": 1.4, "sustain": 0.25, "release": 0.5, "f_decay": 0.6},
    "string_ensemble": {"wave1": "saw", "wave2": "saw", "semi": 12, "mix": 0.3, "unison": 7, "detune": 18, "cutoff": 3200, "attack": 0.35, "sustain": 0.9, "release": 0.9, "volume": -5},
    "chip": {"wave1": "square", "wave2": "square", "mix": 0, "cutoff": 18000, "decay": 0.12, "sustain": 0.5, "release": 0.03, "width": 0, "detune": 0, "volume": -6},
    "wind_noise": {"wave1": "sine", "mix": 0, "noise": 0.9, "cutoff": 900, "reso": 0.7, "attack": 0.8, "release": 1.5, "lfo": "cutoff", "lfo_rate": 0.25, "lfo_depth": 0.6, "volume": -4},
    "sync_drive": {"wave1": "saw", "wave2": "square", "semi": 7, "mix": 0.45, "unison": 3, "detune": 12, "cutoff": 2400, "reso": 0.4, "env": 24, "drive": 0.7, "volume": -6},
}
PRESET_NAMES = {"soft_pad": "柔軟鋪底", "round_bass": "圓低音", "bright_lead": "亮主奏", "pluck": "撥弦", "glass_bell": "玻璃鈴", "warm_keys": "暖鍵盤",
                "string_ensemble": "合奏弦", "chip": "八位元", "wind_noise": "風聲", "sync_drive": "粗獷"}


def settle(cfg: dict[str, Any]) -> dict[str, Any]:
    """補上沒寫的參數，數值限制在範圍內。"""
    p = {**DEFAULT, **{k: v for k, v in cfg.items() if k in DEFAULT}}
    for k, (_, low, high) in PARAMS.items():
        p[k] = min(high, max(low, float(p[k])))
    return p


def _wave(kind: str, phase: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """phase：第幾個週期（會一直累加）；dt：每個樣本走幾個週期。鋸齒和方波把轉折磨平，減少高頻雜音。"""
    x = phase % 1.0
    if kind == "sine":
        return np.sin(2 * np.pi * x)
    if kind == "triangle":
        return 4 * np.abs(x - 0.5) - 1

    def blep(t: np.ndarray) -> np.ndarray:
        out = np.zeros_like(t)
        a, b = t < dt, t > 1 - dt
        u = t[a] / dt[a]
        out[a] = 2 * u - u * u - 1
        u = (t[b] - 1) / dt[b]
        out[b] = u * u + 2 * u + 1
        return out

    if kind == "saw":
        return 2 * x - 1 - blep(x)
    return np.where(x < 0.5, 1.0, -1.0) + blep(x) - blep((x + 0.5) % 1.0)


def _adsr(n: int, held: int, sr: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """起音是直線，衰減和放開是指數，聽起來比較自然。"""
    t = np.arange(n) / sr
    on = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) * 4.6 / d))
    level = on[min(held, n) - 1] if held > 0 else 0.0
    off = level * np.exp(-(t - held / sr) * 4.6 / r)
    return np.where(np.arange(n) < held, on, off)


def _lowpass(x: np.ndarray, cut: np.ndarray, reso: float, sr: int) -> np.ndarray:
    """兩級低通，截止頻率隨時間變。x: (2, n)。"""
    out = np.empty_like(x)
    zi = np.zeros((2, 2, 2))
    q1, q2 = 0.54 + 6.0 * reso**2, 1.31
    for i in range(0, x.shape[1], STEP):
        w = 2 * np.pi * min(cut[i], sr * 0.45) / sr
        c, s = np.cos(w), np.sin(w)
        sos = []
        for q in (q1, q2):
            al = s / (2 * q)
            sos.append([(1 - c) / 2 / (1 + al), (1 - c) / (1 + al), (1 - c) / 2 / (1 + al), 1.0, -2 * c / (1 + al), (1 - al) / (1 + al)])
        out[:, i:i + STEP], zi = sosfilt(np.array(sos), x[:, i:i + STEP], axis=1, zi=zi)
    return out


def _voice(p: dict[str, Any], pitch: float, before: float | None, vel: int, held: int, n: int, sr: int, rng: np.random.Generator, t0: float,
           bend: np.ndarray | None = None) -> np.ndarray:
    t = np.arange(n) / sr
    lfo = np.sin(2 * np.pi * p["lfo_rate"] * (t + t0)) * p["lfo_depth"]
    semis = np.full(n, float(pitch)) + (bend / 4096 if bend is not None else 0.0)  # 彎音上下兩個半音
    if before is not None and p["glide"] > 0:
        semis += (before - pitch) * np.exp(-t * 4.6 / max(0.005, p["glide"]))
    if p["lfo"] == "pitch":
        semis += lfo * np.clip(t / 0.4, 0, 1)  # 抖音慢慢進來
    hz = 440.0 * 2.0 ** ((semis - 69) / 12)
    voices = int(round(p["unison"]))
    out = np.zeros((2, n))
    for osc, (kind, up, gain) in enumerate(((p["wave1"], 0.0, 1 - p["mix"]), (p["wave2"], p["semi"], p["mix"]))):
        if gain <= 0:
            continue
        for v in range(voices):
            place = 0.0 if voices == 1 else 2 * v / (voices - 1) - 1  # -1～1：左右和音準都散開
            cents = p["detune"] * (place if voices > 1 else (0.5 if osc else -0.5))
            dt = hz * 2 ** ((up + cents / 100) / 12) / sr
            w = _wave(kind, np.cumsum(dt) + rng.random(), dt) * gain / np.sqrt(voices)
            side = place * p["width"]
            out[0] += w * np.sqrt((1 - side) / 2) * np.sqrt(2)
            out[1] += w * np.sqrt((1 + side) / 2) * np.sqrt(2)
    if p["sub"] > 0:
        out += np.sin(2 * np.pi * np.cumsum(hz / 2 / sr)) * p["sub"]
    if p["noise"] > 0:
        out += rng.standard_normal((2, n)) * 0.35 * p["noise"]
    octaves = p["env"] / 12 * _adsr(n, held, sr, p["f_attack"], p["f_decay"], p["f_sustain"], p["f_release"]) * (0.4 + 0.6 * vel / 127)
    if p["lfo"] == "cutoff":
        octaves = octaves + 2 * lfo
    cut = np.clip(p["cutoff"] * 2.0 ** (octaves + p["key"] * (pitch - 60) / 12), 30, 20000)
    if cut.min() < 17000 or p["reso"] > 0:
        out = _lowpass(out, cut, p["reso"], sr)
    if p["drive"] > 0:
        g = 1 + 9 * p["drive"]
        out = np.tanh(out * g) / np.tanh(g) * (0.9 - 0.3 * p["drive"])
    amp = _adsr(n, held, sr, p["attack"], p["decay"], p["sustain"], p["release"])
    if p["lfo"] == "volume":
        amp = amp * (1 - 0.5 * p["lfo_depth"] + 0.5 * lfo)
    return out * amp * (vel / 127) ** 1.5


def _curve(ctrl: list, which: int | str, t: np.ndarray, rest: float) -> np.ndarray | None:
    """控制器隨時間的值；第一個點之前是 rest。"""
    pts = [(c[0], float(c[2])) for c in ctrl if c[1] == which]
    if not pts:
        return None
    when = np.array([-1.0, *(p[0] for p in pts)])
    return np.array([rest, *(p[1] for p in pts)])[np.searchsorted(when, t, side="right") - 1]


def render_synth(cfg: dict[str, Any], notes: list, sr: int, dur: float, ctrl: list | None = None) -> np.ndarray:
    """notes：（開始秒、結束秒、音高、力度…）；ctrl：（秒、控制器編號或 "bend"、值）。回傳 (2, 樣本數)。"""
    p = settle(cfg)
    total = int(dur * sr)
    out = np.zeros((2, total), dtype=np.float64)
    notes = sorted(notes, key=lambda x: (x[0], x[2]))
    if p["mode"] == "mono":  # 單音：後面的音一來，前面的就讓開
        notes = [(a[0], min(a[1], b[0]), *a[2:4]) if b else a for a, b in zip(notes, [*notes[1:], None])]
        notes = [n for n in notes if n[1] > n[0]]
    clock = np.arange(total) / sr
    bend = _curve(ctrl or [], "bend", clock, 0.0)
    before = None
    for i, note in enumerate(notes):
        start, held = int(round(note[0] * sr)), max(16, int(round((note[1] - note[0]) * sr)))
        n = min(total - start, held + int(p["release"] * sr) + 64)
        if n <= 16:
            continue
        out[:, start:start + n] += _voice(p, note[2], before, note[3], held, n, sr, np.random.default_rng(i), start / sr,
                                        bend[start:start + n] if bend is not None else None)
        before = float(note[2])
    for number, rest in ((7, 127.0), (11, 127.0)):
        level = _curve(ctrl or [], number, clock, rest)
        if level is not None:
            out *= lfilter([0.002], [1, -0.998], level / 127, zi=[level[0] / 127 * 0.998])[0]  # 稍微抹平，不會有爆音
    out = lfilter([1, -1], [1, -0.9995], out, axis=1)  # 去掉直流
    return (out * 0.22 * 10 ** (p["volume"] / 20)).astype(np.float32)
