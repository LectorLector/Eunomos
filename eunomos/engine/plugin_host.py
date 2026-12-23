"""PluginHost 抽象層：支援真實 Pedalboard VST3 與雲端確定性測試替身。

沒有任何隨機。非 ASCII 路徑自動中轉至暫存資料夾。
"""

from __future__ import annotations

import gc
import hashlib
import os
import shutil
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, sosfilt

from eunomos.files import plain_path

from .room import render_room


def stage_ascii_path(src: str | Path, subdir: str = "eunomos") -> Path:
    """若路徑含非 ASCII 或 '&' 字元，中轉複製到系統暫存目錄以避開插件路徑相容性問題。

    VST3 是資料夾（bundle）時改用裡面的 Windows 執行檔：pedalboard 載不了部分插件的資料夾路徑。
    """
    p = Path(src)
    inner = p / "Contents" / "x86_64-win" / p.name
    if inner.is_file():
        p = inner
    s = plain_path(p)
    if s.isascii() and "&" not in s:
        return Path(s)
    base = Path(plain_path(tempfile.gettempdir()))
    if not str(base).isascii():  # 使用者名稱是中文，又沒有短名字可用
        base = Path(os.environ.get("ProgramData", base)) / "Eunomos"
    base = base / subdir
    base.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
    dst = base / f"{digest}_{p.suffix.lstrip('.') or 'bin'}{p.suffix}"
    if p.is_file():
        if not dst.exists() or dst.stat().st_size != p.stat().st_size:
            shutil.copy2(p, dst)
    return dst


def measure_rt60_schroeder(ir: np.ndarray, sr: int) -> float:
    """以 Schroeder 反向積分估算 T60（-5 dB 至 -35 dB 時間乘 2）。"""
    e = np.sum(ir.astype(np.float64) ** 2, axis=0)
    s = np.cumsum(e[::-1])[::-1]
    if s[0] <= 0.0:
        return 0.0
    s_db = 10.0 * np.log10(s / s[0] + 1e-20)
    i5 = np.where(s_db <= -5.0)[0]
    i35 = np.where(s_db <= -35.0)[0]
    if len(i5) == 0 or len(i35) == 0:
        return 0.0
    return float(2.0 * (i35[0] - i5[0]) / sr)

_T = TypeVar("_T")


class PluginAffinityExecutor:
    """單一固定插件執行緒：確保所有 VST3 pedalboard.load_plugin 皆在同一 OS 執行緒執行。"""

    def __init__(self, thread_name_prefix: str = "eunomos-vst3") -> None:
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._thread_id: int | None = None
        self._prefix = thread_name_prefix

    def _ensure_started(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=self._prefix,
                )
                self._thread_id = self._executor.submit(threading.get_ident).result()
            return self._executor

    @property
    def thread_id(self) -> int | None:
        return self._thread_id

    def run(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        ex = self._ensure_started()
        if threading.get_ident() == self._thread_id:
            return fn(*args, **kwargs)
        return ex.submit(fn, *args, **kwargs).result()


_DEFAULT_PLUGIN_EXECUTOR = PluginAffinityExecutor()


def run_on_plugin_thread(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """在行程內唯一的專用插件執行緒上執行函式（支援重入而不死鎖）。"""
    return _DEFAULT_PLUGIN_EXECUTOR.run(fn, *args, **kwargs)


def get_plugin_thread_id() -> int | None:
    """回傳目前專用插件執行緒的 OS 執行緒 ID（尚未啟動時為 None）。"""
    return _DEFAULT_PLUGIN_EXECUTOR.thread_id


def shutdown_plugin_thread(wait: bool = True) -> None:
    """於專用插件執行緒上執行垃圾回收並關閉執行緒池，避免子行程結束時原生插件死結。"""
    with _DEFAULT_PLUGIN_EXECUTOR._lock:
        ex = _DEFAULT_PLUGIN_EXECUTOR._executor
        tid = _DEFAULT_PLUGIN_EXECUTOR._thread_id
        _DEFAULT_PLUGIN_EXECUTOR._executor = None
        _DEFAULT_PLUGIN_EXECUTOR._thread_id = None
    if ex is None:
        return
    try:
        if threading.get_ident() != tid:
            ex.submit(gc.collect).result(timeout=10.0)
        else:
            gc.collect()
    except Exception:
        pass
    ex.shutdown(wait=wait)


class _ThreadAffinePluginHandle:
    """測試用模擬原生插件物件：只能在建立它的執行緒銷毀，否則阻塞模擬 JUCE／VST3 死結。"""

    def __init__(self, created_thread_id: int, block_s: float = 30.0) -> None:
        self.created_thread_id = int(created_thread_id)
        self.block_s = float(block_s)
        self.destroyed_on_owner = False

    def __del__(self) -> None:
        cur = threading.get_ident()
        if cur == self.created_thread_id:
            self.destroyed_on_owner = True
        else:
            # 模擬原生插件在錯誤執行緒銷毀時發生死結阻塞
            threading.Event().wait(self.block_s)


class PluginHost(ABC):
    """插件宿主抽象介面（真實 VST3 與測試替身共用）。"""

    host_version: str = "unknown"

    @abstractmethod
    def render_instrument(
        self,
        preset_path: str | Path | None,
        events: list[tuple[bytes, float]],
        duration_s: float,
        sample_rate: int,
        params: dict[str, Any] | None = None,
        probe_note: int = 60,
        buffer_size: int = 512,
    ) -> np.ndarray:
        """渲染立體聲 (2, N) float32 樂器音訊。"""

    @abstractmethod
    def render_reverb(
        self,
        audio: np.ndarray,
        sample_rate: int,
        rt60_s: float = 1.8,
        predelay_ms: float = 22.0,
        lowcut_hz: float = 250.0,
        highcut_hz: float = 5000.0,
    ) -> tuple[np.ndarray, float]:
        """渲染 100% 濕聲立體聲 (2, N) 與實測 RT60（秒）。"""

    def release_plugins(self) -> None:
        """於插件執行緒上明確釋放快取與插件參照並執行 gc.collect()。"""
        return None


class FakePluginHost(PluginHost):
    """確定性測試替身：零隨機合成器與零隨機立體聲卷積殘響。"""

    host_version: str = "fake-1.0.0"

    def __init__(
        self,
        fail_preset_names: set[str] | None = None,
        enforce_thread_affinity: bool = False,
        use_plugin_thread: bool = False,
        block_on_wrong_thread_destroy: bool = False,
    ) -> None:
        self.fail_preset_names = set(fail_preset_names or ())
        self.enforce_thread_affinity = bool(enforce_thread_affinity)
        self.use_plugin_thread = bool(use_plugin_thread)
        self.block_on_wrong_thread_destroy = bool(block_on_wrong_thread_destroy)
        self._bound_thread_id: int | None = None
        self.observed_thread_ids: list[int] = []
        self._held_plugin_handle: _ThreadAffinePluginHandle | None = None
        self._ir_cache: dict[
            tuple[int, float, float, float],
            tuple[np.ndarray, int, int, float],
        ] = {}

    def release_plugins(self) -> None:
        def _clear() -> None:
            self._held_plugin_handle = None
            self._ir_cache.clear()
            gc.collect()

        if self.use_plugin_thread:
            run_on_plugin_thread(_clear)
        else:
            _clear()

    def _check_thread_affinity(self, plugin_label: str) -> None:
        tid = threading.get_ident()
        self.observed_thread_ids.append(tid)
        if not self.enforce_thread_affinity:
            return
        if self._bound_thread_id is None:
            self._bound_thread_id = tid
        elif self._bound_thread_id != tid:
            raise RuntimeError(
                f"Plugin {plugin_label} must be reloaded on the main thread. "
                "Please pass `reset=False` if calling this plugin from a non-main thread."
            )

    def render_instrument(
        self,
        preset_path: str | Path | None,
        events: list[tuple[bytes, float]],
        duration_s: float,
        sample_rate: int,
        params: dict[str, Any] | None = None,
        probe_note: int = 60,
        buffer_size: int = 512,
    ) -> np.ndarray:
        if self.use_plugin_thread:
            return run_on_plugin_thread(
                self._render_instrument_impl,
                preset_path,
                events,
                duration_s,
                sample_rate,
                params,
                probe_note,
                buffer_size,
            )
        return self._render_instrument_impl(
            preset_path, events, duration_s, sample_rate, params, probe_note, buffer_size
        )

    def _render_instrument_impl(
        self,
        preset_path: str | Path | None,
        events: list[tuple[bytes, float]],
        duration_s: float,
        sample_rate: int,
        params: dict[str, Any] | None = None,
        probe_note: int = 60,
        buffer_size: int = 512,
    ) -> np.ndarray:
        self._check_thread_affinity(str(preset_path or "FakeInstrument.vst3"))
        if self.block_on_wrong_thread_destroy:
            self._held_plugin_handle = _ThreadAffinePluginHandle(threading.get_ident())
        preset_str = str(preset_path) if preset_path else "default"
        preset_stem = Path(preset_str).stem if preset_path else "default"
        if preset_stem in self.fail_preset_names or os.environ.get("EUNOMOS_FAKE_CRASH") == preset_stem:
            os._exit(139)

        h = hashlib.sha256()
        if preset_path and Path(preset_path).is_file():
            h.update(Path(preset_path).read_bytes())
        else:
            h.update(preset_str.encode("utf-8"))
        if params:
            for k in sorted(params):
                h.update(f"{k}={params[k]};".encode("utf-8"))
        digest = h.digest()
        harmonic_mix = 0.15 + (digest[0] / 255.0) * 0.25
        stereo_bias = -0.15 + (digest[1] / 255.0) * 0.30
        pan_l = float(np.cos((stereo_bias + 1.0) * np.pi / 4.0) * np.sqrt(2.0))
        pan_r = float(np.sin((stereo_bias + 1.0) * np.pi / 4.0) * np.sqrt(2.0))

        n_total = int(round(duration_s * sample_rate))
        out = np.zeros((2, n_total), dtype=np.float64)

        active: dict[int, list[tuple[float, int]]] = {}
        notes: list[tuple[float, float, int, int]] = []
        cc1_pts: list[tuple[float, int]] = []
        for raw, t_s in events:
            status = raw[0] & 0xF0
            if status == 0x90 and raw[2] > 0:
                active.setdefault(raw[1], []).append((t_s, raw[2]))
            elif status in (0x80, 0x90) and active.get(raw[1]):
                t0, vel = active[raw[1]].pop(0)
                notes.append((t0, t_s, raw[1], vel))
            elif status == 0xB0 and raw[1] == 1:
                cc1_pts.append((t_s, raw[2]))

        cc1_gain = 1.0
        if cc1_pts:
            mean_cc1 = sum(v for _, v in cc1_pts) / len(cc1_pts)
            cc1_gain = 0.4 + 0.6 * (mean_cc1 / 127.0)

        rel_ms = float((params or {}).get("release", 50.0)) * 2.5
        rel_s = max(0.03, rel_ms / 1000.0)

        for t0, t1, pitch, vel in notes:
            a = int(round(t0 * sample_rate))
            hold = max(1, int(round((t1 - t0) * sample_rate)))
            rel_n = int(round(rel_s * sample_rate))
            seg_len = hold + rel_n
            if a >= n_total or seg_len <= 0:
                continue
            b = min(n_total, a + seg_len)
            actual_len = b - a
            tt = np.arange(actual_len, dtype=np.float64) / sample_rate
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            amp = 0.12 * (vel / 127.0) * cc1_gain
            wave = np.sin(2.0 * np.pi * freq * tt) + harmonic_mix * np.sin(
                4.0 * np.pi * freq * tt
            )
            env = np.ones(actual_len, dtype=np.float64)
            atk_n = min(int(0.01 * sample_rate), actual_len)
            if atk_n > 1:
                env[:atk_n] = np.linspace(0.0, 1.0, atk_n)
            if hold < actual_len:
                r_len = actual_len - hold
                rt = np.arange(r_len, dtype=np.float64) / sample_rate
                env[hold:] *= np.exp(-3.0 * rt / rel_s)
            sig = wave * env * amp
            out[0, a:b] += sig * pan_l
            out[1, a:b] += sig * pan_r

        return out.astype(np.float32)

    def _get_ir_fft(
        self,
        sample_rate: int,
        rt60_s: float,
        lowcut_hz: float,
        highcut_hz: float,
    ) -> tuple[np.ndarray, int, int, float]:
        key = (int(sample_rate), float(rt60_s), float(lowcut_hz), float(highcut_hz))
        cached = self._ir_cache.get(key)
        if cached is not None:
            return cached

        ir_len = min(int(sample_rate * max(rt60_s * 1.2, 0.5)), sample_rate * 4)
        t = np.arange(ir_len, dtype=np.float64) / sample_rate
        decay = np.exp(-6.907755278982137 * t / max(rt60_s, 0.05))
        carrier_l = (
            np.cos(2.0 * np.pi * 113.0 * t)
            + 0.6 * np.cos(2.0 * np.pi * 271.0 * t + 0.7)
            + 0.4 * np.cos(2.0 * np.pi * 547.0 * t + 1.9)
        )
        carrier_r = (
            np.cos(2.0 * np.pi * 127.0 * t + 0.4)
            + 0.6 * np.cos(2.0 * np.pi * 293.0 * t + 1.3)
            + 0.4 * np.cos(2.0 * np.pi * 599.0 * t + 2.5)
        )
        ir = np.stack([decay * carrier_l, decay * carrier_r], axis=0)
        measured_rt = round(measure_rt60_schroeder(ir, sample_rate), 2)

        nyq = sample_rate * 0.5
        lo = max(10.0, min(lowcut_hz, nyq * 0.9))
        hi = max(lo + 50.0, min(highcut_hz, nyq * 0.95))
        sos = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        ir_filt = np.stack([sosfilt(sos, ir[0]), sosfilt(sos, ir[1])], axis=0).astype(np.float32)

        nfft = next_fast_len(max(262144, ir_len * 2), real=True)
        step = nfft - ir_len + 1
        ir_h = rfft(ir_filt, n=nfft, axis=1)
        self._ir_cache[key] = (ir_h, nfft, step, measured_rt)
        return ir_h, nfft, step, measured_rt

    def render_reverb(
        self,
        audio: np.ndarray,
        sample_rate: int,
        rt60_s: float = 1.8,
        predelay_ms: float = 22.0,
        lowcut_hz: float = 250.0,
        highcut_hz: float = 5000.0,
    ) -> tuple[np.ndarray, float]:
        if self.use_plugin_thread:
            return run_on_plugin_thread(
                self._render_reverb_impl,
                audio,
                sample_rate,
                rt60_s,
                predelay_ms,
                lowcut_hz,
                highcut_hz,
            )
        return self._render_reverb_impl(audio, sample_rate, rt60_s, predelay_ms, lowcut_hz, highcut_hz)

    def _render_reverb_impl(
        self,
        audio: np.ndarray,
        sample_rate: int,
        rt60_s: float = 1.8,
        predelay_ms: float = 22.0,
        lowcut_hz: float = 250.0,
        highcut_hz: float = 5000.0,
    ) -> tuple[np.ndarray, float]:
        self._check_thread_affinity("reverb")
        x = np.asarray(audio, dtype=np.float32)
        n = x.shape[1]
        ir_h, nfft, step, measured_rt = self._get_ir_fft(sample_rate, rt60_s, lowcut_hz, highcut_hz)
        pad = int(round(sample_rate * predelay_ms / 1000.0))

        def _oa_channel(sig: np.ndarray, h_ch: np.ndarray) -> np.ndarray:
            total = sig.shape[0] + pad
            n_blocks = (total + step - 1) // step
            out = np.zeros(n + nfft, dtype=np.float32)
            buf = np.zeros(nfft, dtype=np.float32)
            for b in range(n_blocks):
                s0 = b * step - pad
                s1 = s0 + step
                buf.fill(0.0)
                src0 = max(0, s0)
                src1 = min(sig.shape[0], s1)
                if src1 > src0:
                    dst0 = src0 - s0
                    buf[dst0 : dst0 + (src1 - src0)] = sig[src0:src1]
                y_blk = irfft(rfft(buf) * h_ch, n=nfft)
                o0 = b * step
                if o0 < n:
                    o1 = min(n, o0 + nfft)
                    out[o0:o1] += y_blk[: o1 - o0]
            return out[:n]

        if n >= 262144:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(_oa_channel, x[0], ir_h[0])
                f1 = pool.submit(_oa_channel, x[1], ir_h[1])
                c0 = f0.result()
                c1 = f1.result()
        else:
            c0 = _oa_channel(x[0], ir_h[0])
            c1 = _oa_channel(x[1], ir_h[1])

        out = np.empty((2, n), dtype=np.float32)
        out[0] = c0 + np.float32(0.35) * c1
        out[1] = c1 + np.float32(0.35) * c0
        return out, measured_rt


class PedalboardPluginHost(PluginHost):
    """真實 Windows VST3 插件宿主（透過 Spotify Pedalboard）。"""

    host_version: str = "pedalboard-vst3-1.0.0"

    def __init__(
        self,
        instrument_vst3_path: str | Path | None = None,
    ) -> None:
        path, _, self.instrument_name = str(instrument_vst3_path or "").partition("::")  # 「路徑::插件名」
        self.instrument_vst3_path = Path(path) if path else None

    def render_instrument(
        self,
        preset_path: str | Path | None,
        events: list[tuple[bytes, float]],
        duration_s: float,
        sample_rate: int,
        params: dict[str, Any] | None = None,
        probe_note: int = 60,
        buffer_size: int = 512,
    ) -> np.ndarray:
        return run_on_plugin_thread(
            self._render_instrument_on_plugin_thread,
            preset_path,
            events,
            duration_s,
            sample_rate,
            params,
            probe_note,
            buffer_size,
        )

    def _render_instrument_on_plugin_thread(
        self,
        preset_path: str | Path | None,
        events: list[tuple[bytes, float]],
        duration_s: float,
        sample_rate: int,
        params: dict[str, Any] | None = None,
        probe_note: int = 60,
        buffer_size: int = 512,
    ) -> np.ndarray:
        if self.instrument_vst3_path is None:
            raise RuntimeError("未設定樂器 VST3 路徑")
        from .plugin_scan import open_plugin

        plugin = open_plugin(self.instrument_vst3_path, f"::{self.instrument_name}")
        if preset_path is not None:
            plugin.raw_state = Path(preset_path).read_bytes()

        probe_ev = [
            (bytes([0x90, int(probe_note), 90]), 0.05),
            (bytes([0x80, int(probe_note), 0]), 1.0),
        ]
        for _ in range(10):
            probe_audio = plugin(
                probe_ev,
                duration=2.0,
                sample_rate=sample_rate,
                num_channels=2,
                reset=True,
            )
            if float(np.max(np.abs(probe_audio))) > 1e-4:
                break
            time.sleep(3)
        else:
            raise RuntimeError(f"VST3 {preset_path} 試音 10 次仍無聲")

        for k, v in (params or {}).items():
            setattr(plugin, k, v)

        pitches = sorted(
            {b[1] for b, _ in events if (b[0] & 0xF0) == 0x90 and b[2] > 0}
        )
        warm: list[tuple[bytes, float]] = []
        for idx, pitch in enumerate(pitches):
            warm.append((bytes([0x90, pitch, 80]), 0.05 + 0.12 * idx))
            warm.append((bytes([0x80, pitch, 0]), 0.15 + 0.12 * idx))
        if warm:
            plugin(
                warm,
                duration=0.5 + 0.12 * len(pitches),
                sample_rate=sample_rate,
                num_channels=2,
                reset=True,
            )
            time.sleep(3)

        try:
            audio = plugin(
                events,
                duration=duration_s,
                sample_rate=sample_rate,
                num_channels=2,
                buffer_size=buffer_size,
                reset=True,
            )
            return np.asarray(audio, dtype=np.float32)
        finally:
            del plugin
            gc.collect()

    def render_reverb(
        self,
        audio: np.ndarray,
        sample_rate: int,
        rt60_s: float = 1.8,
        predelay_ms: float = 22.0,
        lowcut_hz: float = 250.0,
        highcut_hz: float = 5000.0,
    ) -> tuple[np.ndarray, float]:
        """全曲共用的空間殘響：用內建的，不需要插件。"""
        return render_room(audio, sample_rate, rt60_s, predelay_ms, lowcut_hz, highcut_hz), round(float(rt60_s), 2)

    def release_plugins(self) -> None:
        run_on_plugin_thread(gc.collect)
