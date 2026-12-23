"""U6 錄音：收集輸入音訊與 MIDI 事件，停止後換算到專案時間軸。

延遲補償：輸出端每個區塊記下「哪個時間軸位置在什麼時刻被聽到」，輸入端每個區塊記下「第一個樣本在什麼時刻被收到」，
停止後各配一條直線，就得到每個輸入樣本對應的時間軸位置；兩張音效卡的時脈差也一併由斜率修正。
時間軸位置用「展開位置」u 表示：循環播放時不回頭、持續累加，之後再拆成一輪一輪。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable

import numpy as np

from .midi_in import Event, pair_notes

MIN_PASS_S = 0.5  # 循環錄音最後不到這個長度的殘段不留


class Recorder:
    def __init__(self, sample_rate: int, start: int, loop: tuple[int, int] | None = None, offset_ms: float = 0.0) -> None:
        self.sr, self.start = int(sample_rate), int(start)
        self.loop = loop if loop and loop[0] < loop[1] and start < loop[1] else None
        self.offset_s = float(offset_ms) / 1000.0  # 使用者微調：正值＝把錄音再往前移
        self.out: list[tuple[float, float]] = []
        self.blocks: list[tuple[float, np.ndarray]] = []
        self.events: list[Event] = []
        self.peak = 0.0
        self.end_u = float(start)

    # 以下三個在音訊／MIDI 執行緒呼叫，只做附加
    def on_out(self, t_heard: float, u: int, frames: int) -> None:
        self.out.append((t_heard, float(u)))
        self.end_u = float(u + frames)

    def on_in(self, t_first: float, x: np.ndarray) -> None:
        self.blocks.append((t_first, x))
        self.peak = max(float(np.max(np.abs(x), initial=0.0)), self.peak * 0.9)

    def on_midi(self, ev: Event) -> None:
        self.events.append(ev)

    def _line(self) -> tuple[float, float, float]:
        """(t0, u0, 每秒樣本數)：u = u0 + rate·(t − t0)。"""
        if not self.out:
            raise ValueError("沒有播放位置可對齊（錄音時間太短）")
        a = np.array(self.out)
        t0 = float(a[0, 0])
        rate = float(self.sr)
        t = a[:, 0] - t0
        if t[-1] > 2.0:
            r = float(np.polyfit(t, a[:, 1], 1)[0])
            if abs(r / self.sr - 1.0) < 0.002:
                rate = r
        return t0, float(np.median(a[:, 1] - rate * t)), rate

    def audio(self) -> tuple[np.ndarray, float]:
        """(音訊 (ch, n) float32, 第一個樣本的展開位置)。"""
        if not self.blocks:
            raise ValueError("沒有收到輸入音訊")
        t0, u0, rate = self._line()
        x = np.concatenate([b for _, b in self.blocks], axis=1)
        idx = np.cumsum([0] + [b.shape[1] for _, b in self.blocks[:-1]]).astype(np.float64)
        pos = u0 + rate * (np.array([t for t, _ in self.blocks]) - t0 - self.offset_s)
        step = 1.0
        if x.shape[1] > 5 * self.sr:
            s = float(np.polyfit(idx, pos, 1)[0])
            if abs(s - 1.0) < 0.002:
                step = s
        first = float(np.median(pos - step * idx))
        if abs(step - 1.0) * x.shape[1] > self.sr * 0.001:  # 時脈差累積超過 1 ms 才重新取樣
            from scipy.ndimage import map_coordinates

            grid = np.arange(int(x.shape[1] * step)) / step
            x = np.stack([map_coordinates(c, [grid], order=3, mode="nearest") for c in x]).astype(np.float32)
        return x, first

    def passes(self, u_end: float) -> list[tuple[float, float, float]]:
        """錄音範圍拆成 [(展開起點, 展開終點, 時間軸起點)]（樣本）；沒有循環就只有一段。"""
        if self.loop is None:
            return [(float(self.start), u_end, float(self.start))] if u_end > self.start else []
        a, b = self.loop
        out = [(float(self.start), min(u_end, float(b)), float(self.start))]
        u = float(b)
        while u < u_end:
            out.append((u, min(u_end, u + b - a), float(a)))
            u += b - a
        keep = [p for p in out if p[1] - p[0] >= MIN_PASS_S * self.sr]
        return keep or out[:1]

    def midi_notes(self) -> list[tuple[float, float, int, int]]:
        """[(時間軸秒, 長度秒, 音高, 力度)]；循環錄音的各輪疊在一起。預備拍期間提早彈的第一個音收進起點。"""
        if not self.events:
            return []
        t0, u0, rate = self._line()
        t_end = t0 + (self.end_u - u0) / rate
        res = []
        for t, d, p, v in pair_notes(self.events, t_end):
            at = self._place(t, t0, u0, rate)
            if at is not None:
                res.append((at[0], min(d, at[1]), p, v))
        return sorted(res)

    def _place(self, t: float, t0: float, u0: float, rate: float) -> tuple[float, float] | None:
        """這個時刻在時間軸的第幾秒，以及這一輪還剩幾秒。"""
        u = u0 + rate * (t - t0 - self.offset_s)
        if u < self.start - 0.15 * self.sr or u > self.end_u:
            return None
        u = max(u, float(self.start))
        return next((((place + u - a) / self.sr, (b - u) / self.sr) for a, b, place in self.passes(self.end_u) or [] if a <= u < b), None)

    def midi_controls(self) -> list[tuple[float, int | str, int]]:
        """[(時間軸秒, 控制器編號或 "bend", 值)]。踏板已經換成音的長度，所以不在裡面。"""
        if not self.events:
            return []
        t0, u0, rate = self._line()
        out = []
        for t, st, a, b in self.events:
            kind = st & 0xF0
            which = "bend" if kind == 0xE0 else a if kind == 0xB0 and a < 120 and a != 64 else None
            at = self._place(t, t0, u0, rate) if which is not None else None
            if at is not None:
                out.append((at[0], which, a + (b << 7) - 8192 if which == "bend" else b))
        return sorted(out, key=lambda x: x[0])


# ───────────── 裝置 ─────────────
def _wasapi(sd: Any, kind: str, name: str | None) -> tuple[int | None, Any]:
    """優先用 WASAPI（延遲低、時間戳準）；回傳 (裝置編號, 額外設定)，沒有就 (None, None)＝系統預設。"""
    for api in sd.query_hostapis():
        if "WASAPI" not in api["name"]:
            continue
        ch = f"max_{kind}_channels"
        ids = [i for i in api["devices"] if sd.query_devices(i)[ch] > 0]
        pick = next((i for i in ids if name and sd.query_devices(i)["name"] == name), None)
        if pick is None:
            pick = api[f"default_{kind}_device"]
        if pick is not None and pick >= 0:
            return pick, sd.WasapiSettings(auto_convert=True)
    if name:
        for i, d in enumerate(sd.query_devices()):
            if d["name"] == name and d[f"max_{kind}_channels"] > 0:
                return i, None
    return None, None


def input_device_names() -> list[str]:
    return _device_names("input")


def output_device_names() -> list[str]:
    return _device_names("output")


def _device_names(kind: str) -> list[str]:
    """可選的裝置（有 WASAPI 時只列 WASAPI 的，避免同一個裝置出現好幾次）。"""
    try:
        import sounddevice as sd

        devs = list(sd.query_devices())
        apis = sd.query_hostapis()
    except Exception:
        return []
    ins = [d for d in devs if d[f"max_{kind}_channels"] > 0]
    was = [d for d in ins if "WASAPI" in apis[d["hostapi"]]["name"]]
    return list(dict.fromkeys(d["name"] for d in (was or ins)))


def pick_channels(x: np.ndarray, mode: str) -> np.ndarray:
    """mode：stereo／left／right／mono（左右平均）；單聲道結果為 (1, n)。"""
    if x.shape[0] == 1 or mode == "stereo":
        return x
    return {"left": x[:1], "right": x[1:2]}.get(mode, x.mean(axis=0, keepdims=True))


class AudioInput:
    """錄音輸入串流。cb(第一個樣本的時刻 perf_counter 秒, (ch, n) float32)。"""

    def __init__(self, sample_rate: int, cb: Callable[[float, np.ndarray], None], device: str | None = None) -> None:
        import sounddevice as sd

        self.overflows = 0
        dev, extra = _wasapi(sd, "input", device)
        info = sd.query_devices(dev, "input")

        def _cb(indata: np.ndarray, frames: int, ti: Any, status: Any) -> None:
            now = time.perf_counter()
            if status and status.input_overflow:
                self.overflows += 1
            lag = ti.currentTime - ti.inputBufferAdcTime
            if not 0.0 < lag < 1.0:
                lag = float(self._stream.latency) if self._stream is not None else 0.0
            cb(now - lag, indata.T.copy())

        self._stream: Any = None
        self._stream = sd.InputStream(samplerate=sample_rate, device=dev, channels=min(2, int(info["max_input_channels"])),
                                      dtype="float32", latency="high", extra_settings=extra, callback=_cb)
        self._stream.start()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


# ───────────── 試彈 ─────────────
class LiveVoices:
    """MIDI 鍵盤即時發聲：播放預先渲染好的單音（bank：音高 → (2, n) float32，力度 100）。"""

    RELEASE_S = 0.12
    MAX_VOICES = 48

    def __init__(self, bank: dict[int, np.ndarray], sample_rate: int, oneshot: bool = False, gain: float = 1.0) -> None:
        self.bank, self.sr, self.oneshot, self.gain = bank, sample_rate, oneshot, gain
        self._q: deque[Event] = deque()
        self._v: list[list[Any]] = []  # [音訊, 位置, 增益, 音高, 收尾剩餘樣本（None＝按著）]
        self._pedal = False
        self._held: set[int] = set()

    def note(self, ev: Event) -> None:
        self._q.append(ev)

    def _release(self, pitch: int) -> None:
        if not self.oneshot:
            for v in self._v:
                if v[3] == pitch and v[4] is None:
                    v[4] = int(self.RELEASE_S * self.sr)

    def mix(self, out: np.ndarray) -> None:
        """加進輸出區塊（音訊執行緒）。"""
        while self._q:
            _, st, p, vel = self._q.popleft()
            kind = st & 0xF0
            if kind == 0x90 and vel > 0:
                self._held.discard(p)
                self._release(p)
                if p in self.bank:
                    self._v.append([self.bank[p], 0, self.gain * (vel / 100.0) ** 1.5, p, None])
                    self._v = self._v[-self.MAX_VOICES:]
            elif kind in (0x80, 0x90):
                if self._pedal:
                    self._held.add(p)
                else:
                    self._release(p)
            elif kind == 0xB0 and p == 64:
                self._pedal = vel >= 64
                if not self._pedal:
                    for q in self._held:
                        self._release(q)
                    self._held.clear()
        rel = int(self.RELEASE_S * self.sr)
        keep = []
        for v in self._v:
            seg = v[0][:, v[1] : v[1] + out.shape[1]]
            n = seg.shape[1]
            if v[4] is None:
                out[:, :n] += seg * np.float32(v[2])
            else:
                env = np.clip((v[4] - np.arange(n, dtype=np.float32)) / rel, 0.0, 1.0)
                out[:, :n] += seg * (env * np.float32(v[2]))
                v[4] -= n
            v[1] += n
            if v[1] < v[0].shape[1] and (v[4] is None or v[4] > 0):
                keep.append(v)
        self._v = keep
