"""Phase 3 即時混音與播放引擎（方案 A：每軌預渲染殘響回送分軌）。

特點：
- 離線階段先替每軌算好 100% 濕聲的殘響回送 R_i，播放時只做加總。
- 以 N×N Gram 矩陣（G_send、G_wet）在 O(N^2) 微秒級精確計算共用殘響能量對齊係數 alpha，
  使任意推桿／群組增益／濕度變動下的即時區塊輸出與離線 mix_stems 殘差 ≤ -90 dBFS（G3.2）。
- 參數變更於下一個音訊區塊（block_size ≤ 1024，預設 512 樣本）立即生效（G3.3），
  並於該變動區塊前 ramp_samples = 64 樣本（48 kHz 下約 1.33 ms）做線性平滑過渡避免爆音。
- 提供 NullAudioBackend（雲端虛擬機測試）與 SoundDeviceBackend（本機即時播放）。
"""

from __future__ import annotations

import threading
import time
from bisect import bisect_right
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from eunomos.engine.dsp import apply_ms_widen, compute_auto_center_pan, pan_stereo
from eunomos.engine.fxchain import FxContext, audible_map, key_dependents, process_track, render_buses, track_uses_u3, with_keys
from eunomos.engine.mixer import _apply_auto_slice, _apply_eq_chain, _track_balance_sig
from eunomos.engine.plugin_host import PluginHost
from eunomos.files import NO_WINDOW

KNEE = 0.84  # −1.5 dBFS，超過才壓


class AudioBackend(ABC):
    """即時音訊輸出後端抽象介面。"""

    @abstractmethod
    def start(self, sample_rate: int, block_size: int, callback: Callable[[int], np.ndarray]) -> None:
        """啟動音訊輸出串流。"""

    @abstractmethod
    def stop(self) -> None:
        """停止音訊輸出串流。"""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """回傳是否正在輸出。"""


class NullAudioBackend(AudioBackend):
    """空輸出後端：供雲端虛擬機與自動化測試逐區塊驅動與收集音訊。"""

    def __init__(self) -> None:
        self._running = False
        self._sample_rate = 48000
        self._block_size = 512
        self._callback: Callable[[int], np.ndarray] | None = None
        self.collected_blocks: list[np.ndarray] = []

    def start(self, sample_rate: int, block_size: int, callback: Callable[[int], np.ndarray]) -> None:
        self._sample_rate = sample_rate
        self._block_size = block_size
        self._callback = callback
        self._running = True

    def stop(self) -> None:
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def pull_block(self, frames: int | None = None) -> np.ndarray:
        """手動拉取下一個音訊區塊並記錄於 collected_blocks。"""
        if self._callback is None:
            raise RuntimeError("NullAudioBackend 尚未啟動（請先呼叫 start）")
        n = frames if frames is not None else self._block_size
        blk = self._callback(n)
        self.collected_blocks.append(blk.copy())
        return blk

    def get_collected_audio(self) -> np.ndarray:
        if not self.collected_blocks:
            return np.zeros((2, 0), dtype=np.float32)
        return np.concatenate(self.collected_blocks, axis=1)


class SoundDeviceBackend(AudioBackend):
    """真實本機音效卡後端（透過 sounddevice.OutputStream）。"""

    def __init__(self) -> None:
        self._stream: Any = None
        self._running = False
        self.low_latency = False
        self.device: Callable[[], str | None] = lambda: None  # 使用者選的播放裝置名稱
        self.t_heard: float | None = None

    def start(self, sample_rate: int, block_size: int, callback: Callable[[int], np.ndarray]) -> None:
        import sounddevice as sd

        self.stop()

        def _sd_cb(outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            lead = time_info.outputBufferDacTime - time_info.currentTime
            if not 0.0 < lead < 1.0:
                lead = float(self._stream.latency) if self._stream is not None else 0.0
            self.t_heard = time.perf_counter() + lead
            blk = callback(frames)
            if blk.shape[1] < frames:
                blk = np.pad(blk, ((0, 0), (0, frames - blk.shape[1])))
            outdata[:] = blk[:, :frames].T.astype(np.float32)

        kw: dict[str, Any] = dict(samplerate=sample_rate, blocksize=block_size, channels=2, dtype="float32", callback=_sd_cb)
        name = self.device()
        if self.low_latency or name:
            from eunomos.engine.recorder import _wasapi

            try:
                dev, extra = _wasapi(sd, "output", name)
                latency = 0.02 if self.low_latency else "high"
                self._stream = sd.OutputStream(device=dev, extra_settings=extra, latency=latency, **kw)
                self._stream.start()
                self._running = True
                return
            except Exception:  # 選的裝置或低延遲開不了就用系統預設
                self._stream = None
        self._stream = sd.OutputStream(**kw)
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running


def _prepare_track_audio(
    stem: np.ndarray,
    tr: dict[str, Any],
    auto_blocks: list[dict[str, Any]],
    sr: int,
    n_samples: int,
    fx_ctx: FxContext | None = None,
    pre_out: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """依 recipe 規則對單軌套用靜態 EQ、擺位（含自動置中）、M/S 與段落自動化。"""
    x = np.asarray(stem, dtype=np.float32)
    if x.shape[1] < n_samples:
        x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
    elif x.shape[1] > n_samples:
        x = x[:, :n_samples]

    tmix = tr["mix"]
    eq_list = tmix.get("eq") or []
    if eq_list:
        x = _apply_eq_chain(x, eq_list, sr)

    pan_spec = tmix.get("pan", 0.0)
    if pan_spec == "center":
        offset = float(tmix.get("pan_after_center", 0.0))
        pan_val, _ = compute_auto_center_pan(x, after_center=offset)
    else:
        pan_val = float(pan_spec)
    if "pan" in (tr.get("lanes") or {}):
        pan_val = 0.0  # U3：聲像車道取代靜態 pan

    if pan_val != 0.0:
        x = pan_stereo(x, pan_val)

    side_db = tmix.get("side_db")
    if side_db is not None:
        min_corr = float(tmix.get("side_min_corr", 0.5))
        x, _ = apply_ms_widen(x, float(side_db), min_corr=min_corr)

    tid = tr["id"]
    for blk in auto_blocks:
        sh_cfg = (blk.get("low_shelf") or {}).get(tid)
        gdb_auto = (blk.get("gain_db") or {}).get(tid)
        if sh_cfg is not None or gdb_auto is not None:
            win = tuple(float(v) for v in blk["window_s"])
            x = _apply_auto_slice(x, sr, win, sh_cfg, gdb_auto)  # type: ignore[arg-type]

    if track_uses_u3(tr):
        x, x_pre = process_track(x, tr, sr, fx_ctx)
        if pre_out is not None:
            pre_out[tid] = x_pre

    return np.ascontiguousarray(x, dtype=np.float32)


def _dot_stereo_f64(a: np.ndarray, b: np.ndarray) -> float:
    """分塊 float64 雙聲道內積，消除長檔 float32 累加飄移。"""
    acc = 0.0
    step = 262144
    n = min(a.shape[1], b.shape[1])
    for i in range(0, n, step):
        ba = a[:, i : i + step].astype(np.float64)
        bb = b[:, i : i + step].astype(np.float64)
        acc += float(np.sum(ba * bb))
    return acc



def discover_reference_audio(recipe: dict[str, Any] | None, project_dir: str | Path | None) -> Path | None:
    """依優先順序尋找 A/B 比較參考音檔：
    1. recipe 頂層可選欄位 `reference_audio`（相對於專案目錄或絕對路徑）
    2. 專案目錄下的 `*試聽*.wav` 或 `*試聽*.mp3`（依檔名排序取第一筆）
    3. 找不到則回傳 None
    """
    if project_dir is None:
        return None
    pdir = Path(project_dir)
    if recipe and isinstance(recipe.get("reference_audio"), str) and recipe["reference_audio"].strip():
        raw_ref = Path(recipe["reference_audio"].strip())
        cand = raw_ref if raw_ref.is_absolute() else (pdir / raw_ref)
        if cand.is_file():
            return cand
    if pdir.is_dir():
        matches: list[Path] = []
        for p in sorted(pdir.iterdir(), key=lambda x: x.name.lower()):
            if p.is_file() and "試聽" in p.stem and p.suffix.lower() in (".wav", ".mp3"):
                matches.append(p)
        if matches:
            return matches[0]
    return None


def _decode_audio_stereo_f32(audio_path: Path, target_sr: int, ffmpeg: str = "ffmpeg") -> np.ndarray:
    """讀取 WAV/FLAC/MP3 為 (2, N) float32 陣列，必要時重取樣或以 ffmpeg 解碼。"""
    import subprocess
    from math import gcd
    from scipy.signal import resample_poly

    try:
        arr, a_sr = sf.read(str(audio_path), always_2d=True, dtype="float32")
        x = arr.T
        if x.shape[0] == 1:
            x = np.vstack([x, x])
        elif x.shape[0] > 2:
            x = x[:2]
        if int(a_sr) != int(target_sr):
            g = gcd(int(a_sr), int(target_sr))
            x = resample_poly(x, int(target_sr) // g, int(a_sr) // g, axis=1).astype(np.float32)
        return np.ascontiguousarray(x, dtype=np.float32)
    except Exception:
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            str(int(target_sr)),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True, **NO_WINDOW)
        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        n_frames = raw.size // 2
        if n_frames <= 0:
            return np.zeros((2, 0), dtype=np.float32)
        x = raw[: n_frames * 2].reshape(n_frames, 2).T
        return np.ascontiguousarray(x, dtype=np.float32)

class RealtimeMixerEngine:
    """方案 A 即時混音引擎：每軌預渲染殘響回送分軌＋Gram 矩陣精確能量對齊。"""

    RAMP_SAMPLES: int = 64  # 參數變動時於單一區塊開頭平滑過渡的樣本數（48 kHz 下 1.33 ms）

    def __init__(
        self,
        sample_rate: int = 48000,
        block_size: int = 512,
        backend: AudioBackend | None = None,
    ) -> None:
        if block_size <= 0 or block_size > 1024:
            raise ValueError(f"block_size 必須介於 1..1024 之間（收到 {block_size}）")
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.backend: AudioBackend = backend if backend is not None else NullAudioBackend()

        self._lock = threading.RLock()  # 音訊回呼也要拿：只在換上新資料的瞬間持有
        self._edit_lock = threading.RLock()  # 改參數的人排隊用；重算效果時不擋播放
        self._proc_sigs: dict[str, str] = {}
        self._meter_dry = np.zeros(0, dtype=np.float64)
        self._recipe: dict[str, Any] | None = None
        self._reverb_host: PluginHost | None = None
        self._raw_stems: dict[str, np.ndarray] = {}
        self._track_ids: list[str] = []
        self._track_index: dict[str, int] = {}
        self._proc_stems: list[np.ndarray] = []
        self._reverb_returns: list[np.ndarray] = []
        self._pre_stems: dict[str, np.ndarray] = {}
        self._fx_ctx: FxContext | None = None
        self._bus_return: np.ndarray | None = None
        self._gram_send: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._gram_wet: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._n_samples: int = 0

        # 即時參數狀態（供下一個區塊立即生效）
        self._dry_gains: np.ndarray = np.zeros(0, dtype=np.float64)
        self._wet_gains: np.ndarray = np.zeros(0, dtype=np.float64)
        self._prev_dry_gains: np.ndarray = np.zeros(0, dtype=np.float64)
        self._prev_wet_gains: np.ndarray = np.zeros(0, dtype=np.float64)
        self._wet_alpha: float = 1.0
        self._prev_wet_alpha: float = 1.0
        self._master_gain: float = 1.0
        self._soft_top = False  # 母帶會擋峰值的歌，即時播放也擋
        self._prev_master_gain: float = 1.0
        self._params_dirty: bool = False

        self._mute: dict[str, bool] = {}
        self._solo: dict[str, bool] = {}
        self._playhead: int = 0
        self._playing: bool = False
        self._ab_mode: str = "A"  # "A" = 即時混音, "B" = 雲端預聽參考
        self._ab_reference: np.ndarray | None = None
        self._ab_raw_reference: np.ndarray | None = None
        self._ab_reference_path: Path | None = None
        self._ab_ref_lufs: float | None = None
        self._ab_gain_db: float = 0.0
        self._last_peak_db: dict[str, float] = {}
        self._last_master_peak_db: float = -120.0
        # U5 節拍器（只加在即時播放的輸出；render_block_at 與離線混音不含）
        self._click: np.ndarray | None = None
        self._click_bars: list[int] = []
        self._metro_on: bool = False
        self._countin: int = 0
        self._pre: np.ndarray | None = None
        self._pre_pos: int = 0
        # U6：循環播放、錄音、試彈、輸入監聽
        self._loop: tuple[int, int] | None = None
        self._recorder: Any = None
        self._u: int = 0  # 展開位置（循環時不回頭），錄音對齊用
        self.live: Any = None
        self._mon: list[np.ndarray] = []
        self.volume: float = 1.0  # 監聽音量：只影響喇叭，不影響輸出的檔案與電平表

    @property
    def loop(self) -> tuple[int, int] | None:
        return self._loop

    @property
    def playhead(self) -> int:
        return self._playhead

    def set_loop(self, start_s: float | None, end_s: float | None = None) -> None:
        """循環播放範圍（秒）；start_s＝None 關閉。播放頭在範圍終點之前才會循環。"""
        with self._lock:
            if start_s is None or end_s is None or end_s <= start_s:
                self._loop = None
            else:
                self._loop = (int(round(start_s * self.sample_rate)), int(round(end_s * self.sample_rate)))

    def set_live(self, voices: Any) -> None:
        """試彈音源（recorder.LiveVoices 或 None）。打開時後端會持續運作，停止播放也聽得到。"""
        with self._lock:
            self.live = voices
        if voices is not None:
            self._start_backend(low_latency=True)

    def push_monitor(self, x: np.ndarray) -> None:
        """輸入監聽：錄音輸入執行緒丟進來，下一個輸出區塊混進去；積太多就丟舊的，避免延遲越拖越長。"""
        self._mon.append(np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2])
        del self._mon[:-4]

    def _start_backend(self, low_latency: bool = False) -> None:
        be = self.backend
        if be.is_running and getattr(be, "low_latency", False) == low_latency:
            return
        if be.is_running:
            if not low_latency and self.live is not None:
                return
            be.stop()
        be.low_latency = low_latency  # type: ignore[attr-defined]
        be.start(self.sample_rate, self.block_size, self._render_block_callback)

    def end_record(self) -> None:
        with self._lock:
            self._recorder = None
            self._playing = False
            self._pre = None
            self._mon.clear()
            self._playhead = min(self._playhead, self._n_samples)

    def set_metronome(self, click: np.ndarray | None, bar_starts: list[int], on: bool, countin: int) -> None:
        with self._lock:
            self._click, self._click_bars = click, list(bar_starts)
            self._metro_on, self._countin = bool(on), int(countin)

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @property
    def duration_s(self) -> float:
        return self._n_samples / float(self.sample_rate) if self._n_samples > 0 else 0.0

    @property
    def playhead_s(self) -> float:
        return self._playhead / float(self.sample_rate)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def ab_mode(self) -> str:
        return self._ab_mode

    @property
    def last_master_peak_db(self) -> float:
        return self._last_master_peak_db

    @property
    def last_track_peaks_db(self) -> dict[str, float]:
        return dict(self._last_peak_db)

    def peek_levels(self, window_s: float = 0.05) -> dict[str, Any]:
        """讀取播放頭前 `window_s` 秒的左右聲道峰值（dBFS，推桿後）。

        與音訊後端無關（NullAudioBackend 也能用）：直接由已渲染的分軌、殘響回送與目前增益計算，
        供混音台雙聲道電平表與母帶條使用。回傳 {"tracks": {id: (L, R)}, "master": (L, R)}。
        """
        floor = -120.0
        res: dict[str, Any] = {"tracks": {}, "master": (floor, floor), "tracks_rms": {}, "master_rms": (floor, floor)}

        def _db(x: float) -> float:
            return max(floor, round(float(20.0 * np.log10(x + 1e-12)), 2))

        def _rms(seg: np.ndarray) -> tuple[float, float]:
            r = np.sqrt(np.mean(seg * seg, axis=1))
            return (_db(float(r[0])), _db(float(r[1])))

        with self._lock:
            if self._n_samples <= 0 or not self._track_ids:
                return res
            end = min(self._n_samples, self._playhead)
            start = max(0, end - max(1, int(window_s * self.sample_rate)))
            if end <= start:
                for tid in self._track_ids:
                    res["tracks"][tid] = (floor, floor)
                return res
            mix = np.zeros((2, end - start), dtype=np.float64)
            for i, tid in enumerate(self._track_ids):
                gd = float(self._meter_dry[i])
                gw = float(self._wet_gains[i]) * float(self._wet_alpha)
                if gd == 0.0 and gw == 0.0:
                    res["tracks"][tid] = (floor, floor)
                    continue
                dry = self._proc_stems[i][:, start:end].astype(np.float64) * gd
                seg = dry
                if gw != 0.0:
                    seg = seg + self._reverb_returns[i][:, start:end].astype(np.float64) * gw
                mix += seg if self._dry_gains[i] != 0.0 else seg - dry  # 改走匯流排的軌：乾聲已算在匯流排裡
                pk = np.max(np.abs(seg), axis=1)
                res["tracks"][tid] = (_db(float(pk[0])), _db(float(pk[1])))
                res["tracks_rms"][tid] = _rms(seg)
            if self._bus_return is not None:
                mix += self._bus_return[:, start:end].astype(np.float64)
            mix *= self._master_gain
            mk = np.max(np.abs(mix), axis=1)
            res["master"] = (_db(float(mk[0])), _db(float(mk[1])))
            res["master_rms"] = _rms(mix)
        return res

    def peek_master_window(self, window_s: float = 3.0) -> np.ndarray:
        """播放頭前 `window_s` 秒的母帶總和（float32, (2, N)，推桿後），供短期 LUFS 量測；無資料回傳 (2, 0)。"""
        with self._lock:
            end = min(self._n_samples, self._playhead)
            start = max(0, end - max(1, int(window_s * self.sample_rate)))
            mix = np.zeros((2, max(0, end - start)), dtype=np.float64)
            if end <= start or not self._track_ids:
                return mix.astype(np.float32)
            for i in range(len(self._track_ids)):
                gd = float(self._dry_gains[i])
                gw = float(self._wet_gains[i]) * float(self._wet_alpha)
                if gd != 0.0:
                    mix += self._proc_stems[i][:, start:end].astype(np.float64) * gd
                if gw != 0.0:
                    mix += self._reverb_returns[i][:, start:end].astype(np.float64) * gw
            if self._bus_return is not None:
                mix += self._bus_return[:, start:end].astype(np.float64)
            return (mix * self._master_gain).astype(np.float32)

    def load_project_stems(
        self,
        stems: dict[str, np.ndarray],
        recipe: dict[str, Any],
        reverb_host: PluginHost,
        master_gain_scalar: float = 1.0,
        fx_ctx: FxContext | None = None,
    ) -> None:
        """載入乾聲分軌並為每軌預渲染殘響回送分軌（殘響）。

        耗時的每軌殘響預渲染在鎖外完成（可安全於背景執行緒呼叫），最後再原子置換狀態。
        """
        sr = int(recipe["project"]["sample_rate"])
        raw_stems = {k: np.asarray(v, dtype=np.float32) for k, v in stems.items()}
        n_samples = max((arr.shape[1] for arr in raw_stems.values()), default=0)

        fx_ctx = with_keys(fx_ctx, raw_stems)
        auto_blocks = recipe.get("automation") or []
        rev_cfg = recipe["reverb"]
        track_ids: list[str] = []
        track_index: dict[str, int] = {}
        proc_stems: list[np.ndarray] = []
        reverb_returns: list[np.ndarray] = []
        pre_stems: dict[str, np.ndarray] = {}

        for tr in recipe["tracks"]:
            tid = tr["id"]
            if tid not in raw_stems:
                continue
            idx = len(track_ids)
            track_ids.append(tid)
            track_index[tid] = idx

            y_proc = _prepare_track_audio(
                raw_stems[tid], tr, auto_blocks, sr, n_samples, fx_ctx, pre_stems
            )
            # 方案 A：每軌單獨送進殘響宿主預渲染 100% 濕聲回送分軌
            # （真實 Windows 下 PedalboardPluginHost.render_reverb 於單一固定插件執行緒完整暖機）
            wet_i, _ = reverb_host.render_reverb(
                y_proc,
                sample_rate=sr,
                rt60_s=float(rev_cfg["rt60_s"]),
                predelay_ms=float(rev_cfg["predelay_ms"]),
                lowcut_hz=float(rev_cfg["lowcut_hz"]),
                highcut_hz=float(rev_cfg["highcut_hz"]),
            )
            wet_f32 = np.ascontiguousarray(wet_i, dtype=np.float32)
            proc_stems.append(y_proc)
            reverb_returns.append(wet_f32)

        k = len(track_ids)
        gram_send = np.zeros((k, k), dtype=np.float64)
        gram_wet = np.zeros((k, k), dtype=np.float64)
        denom = float(max(2 * n_samples, 1))
        for i in range(k):
            for j in range(i, k):
                gs = _dot_stereo_f64(proc_stems[i], proc_stems[j]) / denom
                gw = _dot_stereo_f64(reverb_returns[i], reverb_returns[j]) / denom
                gram_send[i, j] = gram_send[j, i] = gs
                gram_wet[i, j] = gram_wet[j, i] = gw

        with self._edit_lock, self._lock:
            self._recipe = recipe
            self._proc_sigs = {t["id"]: _track_balance_sig(t, 0.0, auto_blocks) for t in recipe["tracks"]}
            self._reverb_host = reverb_host
            self.sample_rate = sr
            self._raw_stems = raw_stems
            self._n_samples = n_samples
            self._track_ids = track_ids
            self._track_index = track_index
            for tid in track_ids:
                self._mute.setdefault(tid, False)
                self._solo.setdefault(tid, False)
            self._proc_stems = proc_stems
            self._reverb_returns = reverb_returns
            self._pre_stems = pre_stems
            self._fx_ctx = fx_ctx
            self._gram_send = gram_send
            self._gram_wet = gram_wet
            self._master_gain = float(master_gain_scalar)
            self._soft_top = recipe["master"].get("mode") == "tp_limiter"
            self._prev_master_gain = self._master_gain
            self._dry_gains = np.zeros(k, dtype=np.float64)
            self._wet_gains = np.zeros(k, dtype=np.float64)
            self._recompute_gains_from_recipe(snap_prev=True)
            self._playhead = 0

    def _recompute_gains_from_recipe(self, snap_prev: bool = False) -> None:
        if self._recipe is None:
            return
        k = len(self._track_ids)
        if k == 0:
            return
        group_gains = self._recipe["mix"]["group_gains_db"]
        tr_map = {t["id"]: t for t in self._recipe["tracks"]}
        aud = audible_map(self._recipe, self._mute, self._solo)  # 靜音／獨奏／獨奏安全（recipe 旗標＋即時旗標）

        new_dry = np.zeros(k, dtype=np.float64)
        new_wet = np.zeros(k, dtype=np.float64)
        meter_dry = np.zeros(k, dtype=np.float64)
        for i, tid in enumerate(self._track_ids):
            if not aud.get(tid, True):
                continue
            tr = tr_map[tid]
            tmix = tr["mix"]
            grp = tr.get("group", "orchestra")
            g_db = float(group_gains.get(grp, 0.0)) + float(tmix.get("extra_db", 0.0))
            g_lin = 10.0 ** (g_db / 20.0)
            w = float(tmix.get("wet", 0.0))
            meter_dry[i] = (1.0 - w) * g_lin
            new_dry[i] = 0.0 if tr.get("out") else meter_dry[i]
            new_wet[i] = w * g_lin

        if self._recipe["reverb"].get("energy_match_send", True) and np.any(new_wet != 0.0):
            send_energy = float(new_wet @ self._gram_send @ new_wet)
            wet_energy = float(new_wet @ self._gram_wet @ new_wet)
            new_alpha = float(np.sqrt(max(send_energy, 0.0) / max(wet_energy, 1e-20)))
        else:
            new_alpha = 1.0

        bus = self._compute_bus(aud, tr_map)
        with self._lock:
            if snap_prev or self._prev_dry_gains.shape != new_dry.shape:
                self._prev_dry_gains = new_dry.copy()
                self._prev_wet_gains = new_wet.copy()
                self._prev_wet_alpha = new_alpha
                self._prev_master_gain = self._master_gain
                self._params_dirty = False
            else:
                if (
                    not np.allclose(new_dry, self._dry_gains, rtol=0.0, atol=1e-12)
                    or not np.allclose(new_wet, self._wet_gains, rtol=0.0, atol=1e-12)
                    or abs(new_alpha - self._wet_alpha) > 1e-12
                ):
                    self._prev_dry_gains = self._dry_gains.copy()
                    self._prev_wet_gains = self._wet_gains.copy()
                    self._prev_wet_alpha = self._wet_alpha
                    self._params_dirty = True

            self._dry_gains = new_dry
            self._wet_gains = new_wet
            self._wet_alpha = new_alpha
            self._meter_dry = meter_dry
            self._bus_return = bus

    def _compute_bus(self, aud: dict[str, bool], tr_map: dict[str, dict[str, Any]]) -> np.ndarray | None:
        """重算所有匯流排輸出（與離線 render_buses 同一函式）。有送出的專案每次推桿／靜音變動都會重算匯流排效果。"""
        rec = self._recipe
        if rec is None or not rec.get("buses"):
            return None
        gg = rec["mix"]["group_gains_db"]
        src = []
        for i, tid in enumerate(self._track_ids):
            tr = tr_map[tid]
            if not (tr.get("sends") or tr.get("out")) or not aud.get(tid, True):
                continue
            g_db = float(gg.get(tr.get("group", "orchestra"), 0.0)) + float(tr["mix"].get("extra_db", 0.0))
            y = self._proc_stems[i]
            src.append((tr, y, self._pre_stems.get(tid, y), float(10.0 ** (g_db / 20.0))))
        return render_buses(rec, src, self.sample_rate, self._fx_ctx) if src else None

    def update_recipe_params(
        self,
        recipe: dict[str, Any],
        recompute_track_ids: list[str] | None = None,
        master_gain_scalar: float | None = None,
    ) -> None:
        """同步最新 recipe 參數至即時引擎（推桿／群組／濕度於下一個區塊立即生效）。"""
        with self._edit_lock:
            with self._lock:
                self._recipe = recipe
                self._soft_top = recipe["master"].get("mode") == "tp_limiter"
                if master_gain_scalar is not None and abs(float(master_gain_scalar) - self._master_gain) > 1e-12:
                    self._prev_master_gain = self._master_gain
                    self._master_gain = float(master_gain_scalar)
                    self._params_dirty = True

            # 處理鏈（EQ／聲像／效果槽／車道／段落自動化）有變的軌自動重算；指定的軌一定重算
            auto_blocks = recipe.get("automation") or []
            tr_map = {t["id"]: t for t in recipe["tracks"]}
            sigs = {tid: _track_balance_sig(t, 0.0, auto_blocks) for tid, t in tr_map.items()}
            forced = set(recompute_track_ids or [])
            todo = [t for t in self._track_ids if t in tr_map and t in self._raw_stems and (t in forced or sigs[t] != self._proc_sigs.get(t))]
            if todo and self._reverb_host is not None:
                rev_cfg = recipe["reverb"]
                denom = float(max(2 * self._n_samples, 1))
                for tid in todo:
                    idx = self._track_index[tid]
                    pre: dict[str, np.ndarray] = {}
                    y_proc = _prepare_track_audio(
                        self._raw_stems[tid], tr_map[tid], auto_blocks, self.sample_rate, self._n_samples, self._fx_ctx, pre,
                    )
                    wet_i, _ = self._reverb_host.render_reverb(
                        y_proc,
                        sample_rate=self.sample_rate,
                        rt60_s=float(rev_cfg["rt60_s"]),
                        predelay_ms=float(rev_cfg["predelay_ms"]),
                        lowcut_hz=float(rev_cfg["lowcut_hz"]),
                        highcut_hz=float(rev_cfg["highcut_hz"]),
                    )
                    with self._lock:
                        self._pre_stems.pop(tid, None)
                        self._pre_stems.update(pre)
                        self._proc_stems[idx] = y_proc
                        self._reverb_returns[idx] = np.ascontiguousarray(wet_i, dtype=np.float32)
                    for j in range(len(self._track_ids)):
                        gs = _dot_stereo_f64(self._proc_stems[idx], self._proc_stems[j]) / denom
                        gw = _dot_stereo_f64(self._reverb_returns[idx], self._reverb_returns[j]) / denom
                        self._gram_send[idx, j] = self._gram_send[j, idx] = gs
                        self._gram_wet[idx, j] = self._gram_wet[j, idx] = gw
                self._proc_sigs = sigs

            self._recompute_gains_from_recipe(snap_prev=False)

    def update_track_stem(self, recipe: dict[str, Any], track_id: str, stem: np.ndarray) -> bool:
        """U4：音訊軌片段改動後，換掉該軌乾聲並重算該軌（含 FX、殘響回送）。recipe 內有但尚未載入的新軌會即時加一個分軌槽；
        recipe 沒有該軌或還沒有打開專案時回傳 False。分軌長度與已打開的不同時，請改呼叫 `load_project_stems` 重新讀取。"""
        stem = np.asarray(stem, dtype=np.float32)
        if track_id not in self._track_index:
            if self._reverb_host is None or self._n_samples <= 0 or not any(t["id"] == track_id for t in recipe["tracks"]):
                return False
            with self._lock:
                k = len(self._track_ids) + 1
                self._track_index[track_id] = k - 1
                self._track_ids.append(track_id)
                self._mute.setdefault(track_id, False)
                self._solo.setdefault(track_id, False)
                self._proc_stems.append(np.zeros((2, self._n_samples), dtype=np.float32))
                self._reverb_returns.append(np.zeros((2, self._n_samples), dtype=np.float32))
                self._gram_send = np.pad(self._gram_send, ((0, 1), (0, 1)))
                self._gram_wet = np.pad(self._gram_wet, ((0, 1), (0, 1)))
                self._dry_gains = np.zeros(k, dtype=np.float64)
                self._wet_gains = np.zeros(k, dtype=np.float64)
                self._meter_dry = np.zeros(k, dtype=np.float64)
        elif self._raw_stems.get(track_id) is stem:
            return True  # 同一個陣列＝內容沒變
        self._raw_stems[track_id] = stem
        self.update_recipe_params(recipe, recompute_track_ids=[track_id, *key_dependents(recipe, {track_id})])
        return True

    @property
    def track_ids(self) -> list[str]:
        return list(self._track_ids)

    def set_mute(self, track_id: str, muted: bool) -> None:
        with self._edit_lock:
            self._mute[track_id] = bool(muted)
            self._recompute_gains_from_recipe(snap_prev=False)

    def set_solo(self, track_id: str, soloed: bool) -> None:
        with self._edit_lock:
            self._solo[track_id] = bool(soloed)
            self._recompute_gains_from_recipe(snap_prev=False)

    def set_ab_mode(self, mode: str) -> None:
        m = mode.upper()
        if m not in ("A", "B"):
            raise ValueError(f"A/B 模式僅支援 'A' 或 'B'（收到 {mode}）")
        with self._lock:
            self._ab_mode = m

    @property
    def has_ab_reference(self) -> bool:
        with self._lock:
            return self._ab_reference is not None and self._ab_reference.shape[1] > 0

    @property
    def ab_gain_db(self) -> float:
        with self._lock:
            return float(self._ab_gain_db)

    @property
    def ab_reference_path(self) -> Path | None:
        with self._lock:
            return self._ab_reference_path

    def clear_ab_reference(self) -> None:
        """清除 A/B 參考音檔並切回 A 通道。"""
        with self._lock:
            self._ab_reference = None
            self._ab_raw_reference = None
            self._ab_reference_path = None
            self._ab_ref_lufs = None
            self._ab_gain_db = 0.0
            self._ab_mode = "A"

    def load_ab_reference(
        self,
        audio_path: str | Path,
        *,
        target_lufs: float | None = None,
        ffmpeg: str = "ffmpeg",
    ) -> dict[str, Any]:
        """載入預聽參考音檔（支援 WAV/MP3）供 B 通道切換，並可依目標 LUFS 線性響度對齊（僅供試聽）。"""
        from eunomos.engine.measure import lufs as measure_lufs

        p = Path(audio_path)
        x = _decode_audio_stereo_f32(p, self.sample_rate, ffmpeg=ffmpeg)
        ref_lufs: float | None = None
        try:
            val = float(measure_lufs(x.astype(np.float64), self.sample_rate))
            if np.isfinite(val) and val > -70.0:
                ref_lufs = val
        except Exception:
            ref_lufs = None

        gain_db = 0.0
        matched = x
        if target_lufs is not None and ref_lufs is not None and np.isfinite(target_lufs) and target_lufs > -70.0:
            gain_db = float(np.clip(float(target_lufs) - ref_lufs, -24.0, 24.0))
            gain_lin = float(10.0 ** (gain_db / 20.0))
            matched = np.ascontiguousarray(x * gain_lin, dtype=np.float32)

        with self._lock:
            self._ab_raw_reference = x
            self._ab_reference = matched
            self._ab_reference_path = p
            self._ab_ref_lufs = ref_lufs
            self._ab_gain_db = gain_db
        return {
            "path": str(p),
            "ref_lufs": ref_lufs,
            "target_lufs": target_lufs,
            "gain_db": gain_db,
            "n_samples": int(x.shape[1]),
        }

    def match_ab_loudness(self, target_lufs: float | None) -> float:
        """在不重讀音檔的情況下，依最新混音整合響度（LUFS）線性對齊 B 通道預聽增益。"""
        with self._lock:
            if self._ab_raw_reference is None:
                return 0.0
            if (
                target_lufs is None
                or self._ab_ref_lufs is None
                or not np.isfinite(target_lufs)
                or float(target_lufs) <= -70.0
            ):
                self._ab_reference = self._ab_raw_reference
                self._ab_gain_db = 0.0
                return 0.0
            gain_db = float(np.clip(float(target_lufs) - self._ab_ref_lufs, -24.0, 24.0))
            gain_lin = float(10.0 ** (gain_db / 20.0))
            self._ab_reference = np.ascontiguousarray(self._ab_raw_reference * gain_lin, dtype=np.float32)
            self._ab_gain_db = gain_db
            return gain_db

    def seek(self, sec: float) -> None:
        self.seek_seconds(sec)

    def seek_seconds(self, sec: float) -> None:
        with self._lock:
            if self._recorder is not None:
                return  # 錄音中不能跳位置，否則對不齊
            idx = int(round(max(0.0, float(sec)) * self.sample_rate))
            self._playhead = min(idx, max(0, self._n_samples))

    def play(self, recorder: Any = None) -> None:
        with self._lock:
            self._recorder, self._u = recorder, self._playhead
            if not self._playing and self._countin and self._click is not None and len(self._click_bars) > 1:
                i = max(0, min(bisect_right(self._click_bars, self._playhead) - 1, len(self._click_bars) - 2))
                self._pre = np.tile(self._click[self._click_bars[i] : self._click_bars[i + 1]], self._countin)
                self._pre_pos = 0
            self._playing = True
        self._start_backend(low_latency=self.live is not None)

    def pause(self) -> None:
        with self._lock:
            self._playing = False
            self._pre = None

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pre = None
            self._playhead = 0
            idle = self.live is None
        if idle and self.backend.is_running:  # 在鎖外停，避免和音訊回呼互等
            self.backend.stop()

    def _render_block_callback(self, frames: int) -> np.ndarray:
        with self._lock:
            out = np.zeros((2, frames), dtype=np.float32)
            if self._playing and (self._n_samples > 0 or self._recorder is not None):
                self._render_playing(out, frames)
            if self.volume != 1.0:
                out *= self.volume
            if self.live is not None:
                self.live.mix(out)
            if self._mon:
                x = np.concatenate(self._mon, axis=1)
                n = min(frames, x.shape[1])
                out[:, :n] += x[:, :n]
                self._mon[:] = [x[:, n:]] if x.shape[1] > n else []
            return out

    def _render_playing(self, out: np.ndarray, frames: int) -> None:
        done = 0
        if self._recorder is not None:
            wait = len(self._pre) - self._pre_pos if self._pre is not None else 0
            t = getattr(self.backend, "t_heard", None)
            self._recorder.on_out(time.perf_counter() if t is None else t, self._u - wait, frames)
        if self._pre is not None:  # 預備拍：播放頭不動，只出點擊聲
            seg = self._pre[self._pre_pos : self._pre_pos + frames]
            out[:, : len(seg)] = seg
            self._pre_pos += len(seg)
            done = len(seg)
            if self._pre_pos >= len(self._pre):
                self._pre = None
        while done < frames and self._playing:
            k, loop = frames - done, self._loop
            if loop is not None and self._playhead < loop[1]:
                k = min(k, loop[1] - self._playhead)
            out[:, done : done + k] = self.render_block_at(self._playhead, k)
            if self._metro_on and self._click is not None:
                seg = self._click[self._playhead : self._playhead + k]
                out[:, done : done + len(seg)] += seg
            self._playhead += k
            self._u += k
            done += k
            if loop is not None and self._playhead == loop[1]:
                self._playhead = loop[0]
            elif self._playhead >= self._n_samples and self._recorder is None:
                self._playhead = self._n_samples
                self._playing = False

    def render_block_at(self, start_sample: int, frames: int) -> np.ndarray:
        """渲染從 start_sample 開始的單一區塊（float32, shape (2, frames)）。"""
        with self._lock:
            out = np.zeros((2, frames), dtype=np.float32)
            if self._n_samples <= 0 or start_sample >= self._n_samples:
                self._last_master_peak_db = -120.0
                return out

            end_sample = min(self._n_samples, start_sample + frames)
            m = end_sample - start_sample

            if self._ab_mode == "B" and self._ab_reference is not None:
                ref_n = self._ab_reference.shape[1]
                if start_sample < ref_n:
                    rm = min(m, ref_n - start_sample)
                    out[:, :rm] = self._ab_reference[:, start_sample : start_sample + rm]
                pk = float(np.max(np.abs(out)))
                self._last_master_peak_db = round(float(20.0 * np.log10(pk + 1e-12)), 2)
                return out

            k = len(self._track_ids)
            if k == 0:
                return out

            if self._bus_return is not None:
                bus_blk = self._bus_return[:, start_sample:end_sample].astype(np.float64)
            else:
                bus_blk = np.zeros((2, m), dtype=np.float64)

            if self._params_dirty:
                # 變動區塊：前 ramp_samples 個樣本線性平滑過渡，其餘樣本使用新參數
                r_len = min(self.RAMP_SAMPLES, m)
                ramp = np.linspace(0.0, 1.0, r_len, endpoint=False, dtype=np.float64)
                dry_blk = np.zeros((2, m), dtype=np.float64)
                wet_blk = np.zeros((2, m), dtype=np.float64)
                for i, tid in enumerate(self._track_ids):
                    y_seg = self._proc_stems[i][:, start_sample:end_sample].astype(np.float64)
                    r_seg = self._reverb_returns[i][:, start_sample:end_sample].astype(np.float64)
                    gd0, gd1 = self._prev_dry_gains[i], self._dry_gains[i]
                    gw0, gw1 = self._prev_wet_gains[i], self._wet_gains[i]
                    if r_len > 0:
                        gd_env = gd0 + (gd1 - gd0) * ramp
                        gw_env = gw0 + (gw1 - gw0) * ramp
                        dry_blk[:, :r_len] += y_seg[:, :r_len] * gd_env
                        wet_blk[:, :r_len] += r_seg[:, :r_len] * gw_env
                    if r_len < m:
                        dry_blk[:, r_len:] += y_seg[:, r_len:] * gd1
                        wet_blk[:, r_len:] += r_seg[:, r_len:] * gw1
                    tpk = float(np.max(np.abs(y_seg))) * max(abs(self._meter_dry[i]), abs(gw1))
                    self._last_peak_db[tid] = round(float(20.0 * np.log10(tpk + 1e-12)), 2)

                if r_len > 0:
                    a_env = self._prev_wet_alpha + (self._wet_alpha - self._prev_wet_alpha) * ramp
                    mg_env = self._prev_master_gain + (self._master_gain - self._prev_master_gain) * ramp
                    mix_ramp = (dry_blk[:, :r_len] + wet_blk[:, :r_len] * a_env + bus_blk[:, :r_len]) * mg_env
                    out[:, :r_len] = mix_ramp.astype(np.float32)
                if r_len < m:
                    mix_steady = (dry_blk[:, r_len:] + wet_blk[:, r_len:] * self._wet_alpha + bus_blk[:, r_len:]) * self._master_gain
                    out[:, r_len:] = mix_steady.astype(np.float32)

                self._prev_dry_gains = self._dry_gains.copy()
                self._prev_wet_gains = self._wet_gains.copy()
                self._prev_wet_alpha = self._wet_alpha
                self._prev_master_gain = self._master_gain
                self._params_dirty = False
            else:
                dry_blk = np.zeros((2, m), dtype=np.float64)
                wet_blk = np.zeros((2, m), dtype=np.float64)
                for i, tid in enumerate(self._track_ids):
                    gd = self._dry_gains[i]
                    gw = self._wet_gains[i]
                    if self._meter_dry[i] == 0.0 and gw == 0.0:
                        self._last_peak_db[tid] = -120.0
                        continue
                    y_seg = self._proc_stems[i][:, start_sample:end_sample].astype(np.float64)
                    if gd != 0.0:
                        dry_blk += y_seg * gd
                    if gw != 0.0:
                        r_seg = self._reverb_returns[i][:, start_sample:end_sample].astype(np.float64)
                        wet_blk += r_seg * gw
                    tpk = float(np.max(np.abs(y_seg))) * max(abs(self._meter_dry[i]), abs(gw))
                    self._last_peak_db[tid] = round(float(20.0 * np.log10(tpk + 1e-12)), 2)

                mix_seg = (dry_blk + wet_blk * self._wet_alpha + bus_blk) * self._master_gain
                out[:, :m] = mix_seg.astype(np.float32)

            pk = float(np.max(np.abs(out)))
            if self._soft_top and pk > KNEE:  # 成品會擋住的瞬間峰值，即時播放也順順地壓下去，不讓它破音
                a = np.abs(out)
                out = np.where(a > KNEE, np.sign(out) * (KNEE + (0.98 - KNEE) * np.tanh((a - KNEE) / (0.98 - KNEE))), out).astype(np.float32)
                pk = float(np.max(np.abs(out)))
            self._last_master_peak_db = round(float(20.0 * np.log10(pk + 1e-12)), 2)
            return out
