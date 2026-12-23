"""MIDI 讀取、速度地圖、長音切分與事件序列建立。

沒有任何隨機；保留完整的 MIDI 速度地圖，不拉平成單一 BPM。
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido
import numpy as np

# 單一音符元組：(t0_s, t1_s, pitch, vel, bar_1based, beat_1based, length_beats)
NoteTuple = tuple[float, float, int, int, int, float, float]
Control = tuple[float, "int | str", int]  # 秒、控制器編號或 "bend"、值


@dataclass(frozen=True)
class TempoMap:
    """保留 MIDI 全部 set_tempo 事件的速度地圖（支援漸慢與變速）。"""

    ticks_per_beat: int
    events: tuple[tuple[int, int], ...]
    starts_s: tuple[float, ...]
    _ticks_arr: np.ndarray
    sigs: tuple[tuple[int, int, int], ...] = ((0, 4, 4),)  # (tick, 分子, 分母)

    @classmethod
    def from_midi(cls, mid: mido.MidiFile) -> "TempoMap":
        tm: list[tuple[int, int]] = []
        sigs: dict[int, tuple[int, int, int]] = {0: (0, 4, 4)}
        for track in mid.tracks:
            tick = 0
            for msg in track:
                tick += msg.time
                if msg.type == "set_tempo":
                    tm.append((tick, int(msg.tempo)))
                elif msg.type == "time_signature":
                    sigs[tick] = (tick, int(msg.numerator), int(msg.denominator))
        tm.sort(key=lambda item: item[0])
        if not tm or tm[0][0] != 0:
            tm.insert(0, (0, 500000))
        starts = [0.0]
        for (t0, tp0), (t1, _) in zip(tm, tm[1:]):
            starts.append(starts[-1] + mido.tick2second(t1 - t0, mid.ticks_per_beat, tp0))
        return cls(
            ticks_per_beat=mid.ticks_per_beat,
            events=tuple(tm),
            starts_s=tuple(starts),
            _ticks_arr=np.array([t for t, _ in tm], dtype=np.int64),
            sigs=tuple(sigs[t] for t in sorted(sigs)),
        )

    def tick_to_seconds(self, tick: int) -> float:
        i = int(np.searchsorted(self._ticks_arr, tick, side="right") - 1)
        i = max(0, i)
        base_tick, tempo = self.events[i]
        return float(
            self.starts_s[i]
            + mido.tick2second(tick - base_tick, self.ticks_per_beat, tempo)
        )

    def bar_ticks(self, max_bar: int) -> list[int]:
        """第 0..max_bar 小節線的 tick，照檔案裡的拍號（可以中途改）。"""
        out, tick, k = [], 0, 0
        for _ in range(max_bar + 1):
            while k + 1 < len(self.sigs) and self.sigs[k + 1][0] <= tick:
                k += 1
            out.append(tick)
            tick += self.ticks_per_beat * 4 * self.sigs[k][1] // self.sigs[k][2]
        return out

    def bar_times(self, max_bar: int) -> list[float]:
        """回傳第 0..max_bar 小節線的精確秒數（0-based index 對應第 1 小節起點）。"""
        return [self.tick_to_seconds(t) for t in self.bar_ticks(max_bar)]


def open_midi(path: str | Path) -> mido.MidiFile:
    """讀 MIDI 檔。軌名先當 UTF-8 讀，讀不懂再試繁體中文的舊編碼，最後是西文。"""
    for charset in ("utf-8", "cp950", "latin1"):
        try:
            mid = mido.MidiFile(str(path), charset=charset)
            break
        except UnicodeDecodeError:
            pass
    if not 0 < mid.ticks_per_beat < 0x8000:
        raise ValueError("這個 MIDI 檔用影片格數計時，不是用拍子，沒辦法編輯")
    for tr in mid.tracks:
        for i, x in enumerate(tr):
            if x.type == "time_signature" and x.numerator < 1:
                tr[i] = x.copy(numerator=4)
    return mid


def load_midi(
    midi_path: str | Path,
) -> tuple[dict[str, dict[str, Any]], float, TempoMap]:
    """讀取多軌 MIDI，回傳 (tracks_dict, length_s, tempo_map)。

    tracks_dict[track_name] = {
        "notes": [(t0, t1, note, vel, bar, beat, length_beats), ...],
        "cc1": [(t_s, val), ...],
        "ctrl": [(t_s, 控制器編號或 "bend", 值), ...]，
    }
    """
    mid = open_midi(midi_path)
    tmap = TempoMap.from_midi(mid)
    tpb = mid.ticks_per_beat
    end = max((sum(m.time for m in t) for t in mid.tracks), default=0)
    lines = tmap.bar_ticks(int(end / (tpb * 4 * min(n / d for _, n, d in tmap.sigs))) + 1)

    out: dict[str, dict[str, Any]] = {}
    for track in mid.tracks:
        tick = 0
        on: dict[int, list[tuple[int, int]]] = {}
        notes: list[NoteTuple] = []
        cc1: list[tuple[float, int]] = []
        ctrl: list[Control] = []
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                on.setdefault(msg.note, []).append((tick, int(msg.velocity)))
            elif msg.type in ("note_off", "note_on") and on.get(msg.note):
                start_tick, vel = on[msg.note].pop(0)
                notes.append(
                    (
                        tmap.tick_to_seconds(start_tick),
                        tmap.tick_to_seconds(tick),
                        int(msg.note),
                        vel,
                        bisect_right(lines, start_tick),
                        float((start_tick - lines[bisect_right(lines, start_tick) - 1]) / tpb + 1.0),
                        float((tick - start_tick) / tpb),
                    )
                )
            elif msg.type == "control_change":
                ctrl.append((tmap.tick_to_seconds(tick), msg.control, int(msg.value)))
                if msg.control == 1:
                    cc1.append((tmap.tick_to_seconds(tick), int(msg.value)))
            elif msg.type == "pitchwheel":
                ctrl.append((tmap.tick_to_seconds(tick), "bend", int(msg.pitch)))
        if notes:
            out[track.name] = {"notes": sorted(notes), "cc1": cc1, "ctrl": ctrl}
    return out, float(mid.length), tmap


def split_long(
    notes: list[NoteTuple],
    max_len_s: float = 12.0,
    chunk_s: float = 10.0,
    overlap_s: float = 1.5,
) -> tuple[list[NoteTuple], list[NoteTuple]]:
    """將超過 max_len_s 秒的長音切成每段 chunk_s 秒、重疊 overlap_s 秒，奇偶交替分配兩軌。

    未超過 max_len_s 的音符全數留在偶數軌（index 0）。
    """
    if chunk_s <= overlap_s:
        raise ValueError("chunk_s 必須大於 overlap_s")
    even_lane: list[NoteTuple] = []
    odd_lane: list[NoteTuple] = []
    step = chunk_s - overlap_s

    for note in sorted(notes):
        t0, t1, pitch, vel, bar, beat, beats = note
        dur = t1 - t0
        if dur <= max_len_s:
            even_lane.append(note)
            continue
        idx = 0
        cur = t0
        while cur < t1 - 1e-6:
            seg_end = min(t1, cur + chunk_s)
            seg_beats = beats * ((seg_end - cur) / dur) if dur > 0 else beats
            seg_note: NoteTuple = (cur, seg_end, pitch, vel, bar, beat, seg_beats)
            if idx % 2 == 0:
                even_lane.append(seg_note)
            else:
                odd_lane.append(seg_note)
            if seg_end >= t1 - 1e-6:
                break
            cur += step
            idx += 1

    return sorted(even_lane), sorted(odd_lane)


def check_pitch_range(
    notes: list[NoteTuple],
    pitch_range: tuple[int, int],
    transpose: int = 0,
) -> list[dict[str, Any]]:
    """檢查音符（含移調後）是否超出樂器合法音域，回傳違規清單。"""
    lo, hi = pitch_range
    violations: list[dict[str, Any]] = []
    for t0, t1, pitch, vel, bar, beat, _ in notes:
        eff = pitch + transpose
        if not (lo <= eff <= hi):
            violations.append(
                {
                    "time_s": round(t0, 3),
                    "bar": bar,
                    "beat": round(beat, 2),
                    "pitch": pitch,
                    "transposed_pitch": eff,
                    "allowed_range": [lo, hi],
                }
            )
    return violations


def held_by_pedal(notes: list[NoteTuple], ctrl: list[Control]) -> list[NoteTuple]:
    """踩著延音踏板時放開的音，延長到踏板放開為止。給不認得踏板的內建樂器用。"""
    pedal = [(t, v >= 64) for t, which, v in ctrl if which == 64]
    if not pedal:
        return notes
    out = []
    for n in sorted(notes):
        down = [on for t, on in pedal if t <= n[1]]
        end = n[1]
        if down and down[-1]:
            end = next((t for t, on in pedal if t > n[1] and not on), end + 4.0)
            again = next((x[0] for x in sorted(notes) if x[2] == n[2] and x[0] > n[0]), end)  # 同一個音再彈就重新開始
            end = max(n[1], min(end, again))
        out.append((n[0], end, *n[2:]))
    return out


def build_midi_events(
    notes: list[NoteTuple],
    cc1: list[tuple[float, int]] | None = None,
    transpose: int = 0,
    end_time_s: float | None = None,
    append_end_reset: bool = True,
    ctrl: list[Control] | None = None,
) -> list[tuple[bytes, float]]:
    """將音符與 CC1 轉成 (raw_midi_bytes, time_s)。

    同時間排序優先權：CC (0xB0) → note-off (0x80) → note-on (0x90) → pitch-bend (0xE0)。
    曲末自動補上 CC64=0（延音踏板歸零）與彎音歸零（0xE0, 0x00, 0x40）。
    """
    ev: list[tuple[bytes, float]] = []
    max_t = 0.0
    for note in notes:
        p = int(note[2]) + int(transpose)
        if not (0 <= p <= 127):
            raise ValueError(f"移調後 MIDI 音高 {p} 超出 0..127 範圍")
        t0, t1 = float(note[0]), float(note[1])
        ev.append((bytes([0x90, p, int(note[3])]), t0))
        ev.append((bytes([0x80, p, 0]), t1))
        if t1 > max_t:
            max_t = t1

    if cc1:
        ev.append((bytes([0xB0, 1, int(cc1[0][1])]), 0.0))
        for t_cc, val in cc1:
            t_f = float(t_cc)
            ev.append((bytes([0xB0, 1, int(val)]), t_f))
            if t_f > max_t:
                max_t = t_f

    for t_c, which, val in ctrl or []:
        if which == "bend":
            ev.append((bytes([0xE0, (val + 8192) & 0x7F, (val + 8192) >> 7]), float(t_c)))
        else:
            ev.append((bytes([0xB0, int(which), int(val)]), float(t_c)))

    if append_end_reset:
        reset_t = float(end_time_s) if end_time_s is not None else max_t + 0.01
        ev.append((bytes([0xB0, 64, 0]), reset_t))      # CC64 = 0（踏板歸零）
        ev.append((bytes([0xE0, 0x00, 0x40]), reset_t))  # Pitch Bend 歸中（8192）

    def _pri(raw: bytes) -> int:
        status = raw[0] & 0xF0
        if status == 0xB0:
            return 0
        if status == 0x80:
            return 1
        if status == 0x90:
            return 2
        return 3

    ev.sort(key=lambda item: (item[1], _pri(item[0])))
    return ev
