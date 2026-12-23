"""可編輯 MIDI 模型（U2）：音符穩定 id、速度／拍號地圖、位置與音名解析、寫回新 MIDI。

設計重點
- 原始 MIDI 檔永遠不被修改；`to_midi()` 一律寫到呼叫者指定的新路徑。
- 速度事件（含漸慢的密集事件）、拍號與所有非音符事件原樣保留；`tempo set` 只在該 tick 插入或改一個事件。
- 零隨機：所有運算皆為整數／Fraction 的決定性計算。
- 模型採「複製後修改」：呼叫 `clone()` 取得副本再改，舊物件可直接當作 undo 快照。

單位約定
- 位置 `小節.拍[.tick]`：1 起算；拍的單位為拍號分母（4/4 的拍＝四分音符，6/8 的拍＝八分音符）。
- 長度與移動量的數字＝四分音符數（可小數）；分數 `1/8` 為全音符分數；`t` 結尾＝三連音、`.` 結尾＝附點。
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import mido
import numpy as np

from .midi_io import TempoMap, open_midi


class EditError(ValueError):
    """編輯執行錯誤（找不到音符、超出範圍等）。"""


class EditSyntaxError(EditError):
    """位置、音名、長度等文字格式錯誤。"""


# ───────────────────────────── 文字解析 ─────────────────────────────
_NOTE_RE = re.compile(r"^([A-Ga-g])([#bB]?)(-?\d+)?$")
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def parse_pitch(text: str, default_octave: int | None = None) -> int:
    """數字（0..127）或音名（C4＝60、F#3、Bb5）。"""
    t = str(text).strip()
    if re.fullmatch(r"\d+", t):
        v = int(t)
    else:
        m = _NOTE_RE.match(t)
        if not m:
            raise EditSyntaxError(f"無法解析音高 `{text}`（請用 0..127 或音名，如 C4、F#3、Bb5）")
        letter, acc, octv = m.group(1).upper(), m.group(2), m.group(3)
        if octv is None:
            if default_octave is None:
                raise EditSyntaxError(f"音名 `{text}` 缺少八度（例：{t}4）")
            octv = str(default_octave)
        adj = 1 if acc == "#" else (-1 if acc in ("b", "B") else 0)
        v = _PC[letter] + adj + (int(octv) + 1) * 12
    if not 0 <= v <= 127:
        raise EditSyntaxError(f"音高 `{text}` 超出 MIDI 範圍 0..127")
    return v


def pitch_name(p: int) -> str:
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def parse_length_quarters(text: str) -> Fraction:
    """長度 → 四分音符數（Fraction）。數字＝四分音符數；`1/8`＝八分音符；`1/16t` 三連音；`1/8.` 附點。"""
    t = str(text).strip().lower()
    try:
        if "/" in t:
            mult = Fraction(1)
            if t.endswith("t"):
                mult, t = Fraction(2, 3), t[:-1]
            elif t.endswith("."):
                mult, t = Fraction(3, 2), t[:-1]
            a, b = t.split("/")
            if int(b) <= 0:
                raise ValueError
            return Fraction(4 * int(a), int(b)) * mult
        return Fraction(t)
    except (ValueError, ZeroDivisionError) as exc:
        raise EditSyntaxError(f"無法解析長度 `{text}`（例：1、0.5、1/8、1/16t）") from exc


def parse_grid_quarters(text: str) -> Fraction:
    q = parse_length_quarters(text)
    if "/" not in str(text) or q <= 0:
        raise EditSyntaxError(f"量化格 `{text}` 格式錯誤（1/4 1/8 1/16 1/32 1/8t 1/16t…）")
    return q


def split_range(text: str, parse_one) -> tuple[Any, Any]:
    """把 `a-b` 切成兩段；容許音名內含負號（C-1）。"""
    for i, ch in enumerate(text):
        if ch == "-" and i > 0:
            try:
                return parse_one(text[:i]), parse_one(text[i + 1 :])
            except EditError:
                continue
    raise EditSyntaxError(f"無法解析範圍 `{text}`（格式 起點-終點）")


def _round_half_up(x: Fraction) -> int:
    return int((x + Fraction(1, 2)).__floor__())


# ───────────────────────────── 資料結構 ─────────────────────────────
@dataclass(frozen=True)
class EditNote:
    id: int
    src: str  # 所屬 MIDI 軌名
    start: int  # tick
    dur: int  # tick
    pitch: int
    vel: int
    ch: int = 0
    off_vel: int = 0
    own: bool = False  # 使用者自己改過或鎖住的音，AI 重寫時不動

    @property
    def end(self) -> int:
        return self.start + self.dur


@dataclass
class TrackData:
    key: str
    title: str | None
    notes: list[EditNote] = field(default_factory=list)
    other: list[tuple[int, Any]] = field(default_factory=list)  # (abs tick, mido message copy, time=0)
    end_tick: int = 0


def make_tempo_map(tpb: int, events: Iterable[tuple[int, int]]) -> TempoMap:
    """與 TempoMap.from_midi 相同的建構規則，但來源是事件清單。"""
    tm = sorted(((int(t), int(tp)) for t, tp in events), key=lambda x: x[0])
    if not tm or tm[0][0] != 0:
        tm.insert(0, (0, 500000))
    starts = [0.0]
    for (t0, tp0), (t1, _) in zip(tm, tm[1:]):
        starts.append(starts[-1] + mido.tick2second(t1 - t0, tpb, tp0))
    return TempoMap(
        ticks_per_beat=tpb,
        events=tuple(tm),
        starts_s=tuple(starts),
        _ticks_arr=np.array([t for t, _ in tm], dtype=np.int64),
    )


CHORD_TYPES: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}
SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "chromatic": tuple(range(12)),
}
_SKIP_META = {"end_of_track", "set_tempo", "time_signature", "track_name"}


class EditModel:
    """編輯中的 MIDI：每軌音符（穩定 id）、速度事件、拍號事件。"""

    def __init__(self, ticks_per_beat: int = 480, midi_type: int = 1) -> None:
        self.tpb = int(ticks_per_beat)
        self.midi_type = int(midi_type)
        self.tracks: dict[str, TrackData] = {}
        self.tempo: list[tuple[int, int, str | None]] = []  # (tick, µs/beat, 來源軌 key)
        self.timesig: list[tuple[int, int, int, str | None]] = []  # (tick, num, den, 來源軌 key)
        self.groups: dict[str, list[str]] = {}  # 編輯軌 key（recipe 軌 id 或 MIDI 軌名）→ MIDI 軌名清單
        self.next_ids: dict[str, int] = {}

    # ---------- 載入 ----------
    @classmethod
    def from_midi(cls, path: str | Path, groups: dict[str, list[str]] | None = None) -> "EditModel":
        mid = open_midi(path)
        m = cls(mid.ticks_per_beat, mid.type)
        used: set[str] = set()
        for i, tr in enumerate(mid.tracks):
            title = tr.name if tr.name else None
            key = title if title and title not in used else f"track{i}"
            used.add(key)
            td = TrackData(key=key, title=title)
            tick = 0
            eot: int | None = None
            on: dict[int, list[tuple[int, int, int]]] = {}
            for msg in tr:
                tick += msg.time
                if msg.type == "note_on" and msg.velocity > 0:
                    on.setdefault(msg.note, []).append((tick, int(msg.velocity), int(msg.channel)))
                elif msg.type in ("note_off", "note_on") and on.get(msg.note):
                    st, vel, ch = on[msg.note].pop(0)
                    off_vel = int(msg.velocity) if msg.type == "note_off" else 0
                    td.notes.append(EditNote(0, key, st, tick - st, int(msg.note), vel, ch, off_vel))
                elif msg.type == "set_tempo":
                    m.tempo.append((tick, int(msg.tempo), key))
                elif msg.type == "time_signature":
                    m.timesig.append((tick, int(msg.numerator), int(msg.denominator), key))
                elif msg.type == "end_of_track":
                    eot = tick
                elif msg.type == "track_name":
                    pass
                else:
                    td.other.append((tick, msg.copy(time=0)))
            td.end_tick = eot if eot is not None else tick
            # 未配對的 note_on 當作「其他事件」原樣保留
            for note, lst in on.items():
                for st, vel, ch in lst:
                    td.other.append((st, mido.Message("note_on", note=note, velocity=vel, channel=ch, time=0)))
            td.other.sort(key=lambda x: x[0])
            m.tracks[key] = td
        m.tempo.sort(key=lambda x: x[0])
        m.timesig.sort(key=lambda x: x[0])
        m.set_groups(groups or {})
        return m

    # ---------- 複製與雜湊 ----------
    def clone(self) -> "EditModel":
        c = EditModel(self.tpb, self.midi_type)
        c.tracks = {
            k: TrackData(t.key, t.title, list(t.notes), list(t.other), t.end_tick) for k, t in self.tracks.items()
        }
        c.tempo = list(self.tempo)
        c.timesig = list(self.timesig)
        c.groups = {k: list(v) for k, v in self.groups.items()}
        c.next_ids = dict(self.next_ids)
        return c

    def content_hash(self) -> str:
        """音樂內容雜湊（不含 id）：同內容必得同雜湊。"""
        payload = {
            "tpb": self.tpb,
            "tempo": [[t, tp] for t, tp, _ in self.tempo],
            "timesig": [[t, n, d] for t, n, d, _ in self.timesig],
            "tracks": [
                [
                    t.key,
                    t.title,
                    t.end_tick,
                    sorted([n.start, n.dur, n.pitch, n.vel, n.ch, n.off_vel] for n in t.notes),
                    [[tk, str(msg)] for tk, msg in t.other],
                ]
                for t in self.tracks.values()
            ],
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    # ---------- 編輯軌（群組）與 id ----------
    def set_groups(self, groups: dict[str, list[str]]) -> None:
        """依 recipe 設定「編輯軌 → MIDI 軌」對應；為新群組的音符配發穩定 id（已有 id 不變）。"""
        g: dict[str, list[str]] = {}
        claimed: set[str] = set()
        for key, srcs in groups.items():
            g[key] = list(srcs)
            claimed.update(srcs)
        for src, td in self.tracks.items():
            if src not in claimed and (td.notes or src in self.groups):
                g.setdefault(src, [src])
        self.groups = g
        for key, srcs in g.items():
            if key in self.next_ids:
                continue
            allnotes = [(n.start, n.pitch, si, n) for si, s in enumerate(srcs) if s in self.tracks for n in self.tracks[s].notes]
            allnotes.sort(key=lambda x: (x[0], x[1], x[2]))
            nid = 1
            for _st, _p, _si, n in allnotes:
                self._swap_note(n, replace(n, id=nid))
                nid += 1
            self.next_ids[key] = nid

    # ---------- 使用者自己的音 ----------
    def own(self, key: str, ids: Iterable[int], on: bool = True) -> int:
        """標成自己的音（或取消）。回傳真的變了幾個。"""
        n = 0
        for x in self._pick(key, ids):
            if x.own != on:
                self._swap_note(x, replace(x, own=on))
                n += 1
        return n

    def own_places(self) -> dict[str, list[list[int]]]:
        """每一軌自己的音在哪裡，存進專案用（MIDI 檔記不了這件事）。"""
        out = {k: sorted([n.start, n.pitch] for n in self.notes(k) if n.own) for k in self.groups}
        return {k: v for k, v in out.items() if v}

    def put_own(self, places: dict[str, list[list[int]]]) -> None:
        for k, at in places.items():
            if k in self.groups:
                want = {(a, b) for a, b in at}
                self.own(k, [n.id for n in self.notes(k) if (n.start, n.pitch) in want])

    def _swap_note(self, old: EditNote, new: EditNote) -> None:
        lst = self.tracks[old.src].notes
        for i, n in enumerate(lst):
            if n is old:
                lst[i] = new
                return
        raise EditError("內部錯誤：找不到音符")

    def keys(self) -> list[str]:
        return list(self.groups.keys())

    def resolve_key(self, name: str) -> str:
        if name in self.groups:
            return name
        low = name.lower()
        exact = [k for k in self.groups if k.lower() == low]
        if len(exact) == 1:
            return exact[0]
        pref = [k for k in self.groups if k.lower().startswith(low)]
        if len(pref) == 1:
            return pref[0]
        for k, srcs in self.groups.items():
            if name in srcs:
                return k
        sub = [k for k in self.groups if low in k.lower()]
        if len(sub) == 1:
            return sub[0]
        if pref or sub:
            raise EditError(f"軌道名稱 `{name}` 不唯一（候選：{', '.join(pref or sub)}）")
        raise EditError(f"找不到軌道 `{name}`（目前軌道：{', '.join(self.groups)}）")

    def notes(self, key: str) -> list[EditNote]:
        """某編輯軌的所有音符（依 開始、音高、id 排序）。"""
        k = self.resolve_key(key)
        out = [n for s in self.groups[k] if s in self.tracks for n in self.tracks[s].notes]
        out.sort(key=lambda n: (n.start, n.pitch, n.id))
        return out

    def get(self, key: str, nid: int) -> EditNote:
        for n in self.notes(key):
            if n.id == nid:
                return n
        raise EditError(f"軌道 `{key}` 沒有音符 id {nid}")

    def _target_src(self, key: str) -> str:
        k = self.resolve_key(key)
        srcs = self.groups[k]
        for s in srcs:
            if s in self.tracks:
                return s
        name = srcs[0] if srcs else k
        self.add_src(name)
        if not srcs:
            self.groups[k] = [name]
        return name

    def add_src(self, name: str) -> None:
        if name not in self.tracks:
            self.tracks[name] = TrackData(key=name, title=name)

    def add_group(self, key: str, srcs: list[str] | None = None) -> None:
        srcs = srcs or [key]
        for s in srcs:
            self.add_src(s)
        self.groups[key] = list(srcs)
        self.next_ids.setdefault(key, 1)

    def del_group(self, key: str) -> None:
        k = self.resolve_key(key)
        srcs = self.groups.pop(k)
        self.next_ids.pop(k, None)
        still = {s for ss in self.groups.values() for s in ss}
        for s in srcs:
            if s not in still and s in self.tracks:
                del self.tracks[s]

    def rename_group(self, old: str, new: str, rename_src: bool) -> None:
        k = self.resolve_key(old)
        srcs = self.groups.pop(k)
        if rename_src and srcs == [k] and k in self.tracks:
            td = self.tracks[k]
            items = list(self.tracks.items())
            self.tracks = {}
            for kk, vv in items:
                if kk == k:
                    td.key, td.title = new, new
                    td.notes = [replace(n, src=new) for n in td.notes]
                    self.tracks[new] = td
                else:
                    self.tracks[kk] = vv
            self.tempo = [(t, tp, new if s == k else s) for t, tp, s in self.tempo]
            self.timesig = [(t, a, b, new if s == k else s) for t, a, b, s in self.timesig]
            srcs = [new]
        self.groups[new] = srcs
        self.next_ids[new] = self.next_ids.pop(k, 1)

    # ---------- 速度／拍號地圖 ----------
    def tempo_map(self) -> TempoMap:
        return make_tempo_map(self.tpb, [(t, tp) for t, tp, _ in self.tempo])

    def tempo_events(self) -> list[tuple[int, float]]:
        """(tick, BPM)；含隱含的 tick 0。"""
        tm = self.tempo_map()
        return [(t, 60_000_000 / tp) for t, tp in tm.events]

    def seconds_to_tick(self, sec: float) -> int:
        tm = self.tempo_map()
        i = max(0, bisect_right(tm.starts_s, sec) - 1)
        tick, tempo = tm.events[i]
        return tick + int(round(max(0.0, sec - tm.starts_s[i]) * 1_000_000.0 * tm.ticks_per_beat / tempo))

    def tick_to_seconds(self, tick: int) -> float:
        return self.tempo_map().tick_to_seconds(int(tick))

    def timesig_events(self) -> list[tuple[int, int, int]]:
        ev = [(t, n, d) for t, n, d, _ in self.timesig]
        if not ev or ev[0][0] != 0:
            ev.insert(0, (0, 4, 4))
        return ev

    def _bar_segments(self) -> list[tuple[int, int, int, int]]:
        """[(起始 tick, 起始小節(1 起算), 每小節 tick, 拍 tick)]"""
        evs = self.timesig_events()
        segs: list[tuple[int, int, int, int]] = []
        base = 1
        for i, (t, n, d) in enumerate(evs):
            blen = self.tpb * 4 * n // d
            if i > 0:
                pt, pbase, pblen, _ = segs[-1]
                base = pbase + -(-(t - pt) // pblen)
            segs.append((t, base, blen, self.tpb * 4 // d))
        return segs

    def bar_to_tick(self, bar: int) -> int:
        if bar < 1:
            raise EditSyntaxError(f"小節必須 >= 1（收到 {bar}）")
        segs = self._bar_segments()
        use = segs[0]
        for i, s in enumerate(segs):
            if s[1] <= bar:
                use = s
        return use[0] + (bar - use[1]) * use[2]

    def locate(self, tick: int) -> tuple[int, int, int]:
        """tick → (小節, 拍, 拍內 tick)，皆 1 起算（tick 為 0 起算）。"""
        segs = self._bar_segments()
        use = segs[0]
        for s in segs:
            if s[0] <= tick:
                use = s
        t0, base, blen, btick = use
        rel = max(0, tick - t0)
        bar = base + rel // blen
        within = rel % blen
        return bar, within // btick + 1, within % btick

    def bar_length_ticks(self, bar: int) -> int:
        return self.tick_to_bar_len(self.bar_to_tick(bar))

    def tick_to_bar_len(self, tick: int) -> int:
        segs = self._bar_segments()
        use = segs[0]
        for s in segs:
            if s[0] <= tick:
                use = s
        return use[2]

    def format_position(self, tick: int) -> str:
        bar, beat, sub = self.locate(int(tick))
        return f"{bar}.{beat}" + (f".{sub}" if sub else "")

    def parse_position(self, text: str) -> int:
        """`小節`、`小節.拍`、`小節.拍.tick` → 絕對 tick。"""
        parts = str(text).strip().split(".")
        if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+", p) for p in parts):
            raise EditSyntaxError(f"無法解析位置 `{text}`（格式 小節.拍 或 小節.拍.tick，1 起算）")
        bar = int(parts[0])
        beat = int(parts[1]) if len(parts) > 1 else 1
        sub = int(parts[2]) if len(parts) > 2 else 0
        t0 = self.bar_to_tick(bar)
        segs = self._bar_segments()
        use = segs[0]
        for s in segs:
            if s[0] <= t0:
                use = s
        blen, btick = use[2], use[3]
        if beat < 1 or (beat - 1) * btick >= blen:
            raise EditSyntaxError(f"位置 `{text}` 的拍超出該小節範圍（拍 1..{-(-blen // btick)}）")
        if sub < 0 or sub >= btick:
            raise EditSyntaxError(f"位置 `{text}` 的 tick 必須在 0..{btick - 1}（PPQ={self.tpb}）")
        return t0 + (beat - 1) * btick + sub

    def quarters_to_ticks(self, q: Fraction) -> int:
        return _round_half_up(Fraction(q) * self.tpb)

    def end_tick(self) -> int:
        """全曲最後事件 tick。"""
        e = 0
        for t in self.tracks.values():
            e = max([e, t.end_tick] + [n.end for n in t.notes] + [tk for tk, _ in t.other])
        return e

    def total_bars(self) -> int:
        return self.locate(max(0, self.end_tick() - 1))[0]

    # ---------- 音符編輯 ----------
    def _new_id(self, key: str) -> int:
        nid = self.next_ids.get(key, 1)
        self.next_ids[key] = nid + 1
        return nid

    def _check_note(self, start: int, dur: int, pitch: int, vel: int) -> None:
        if start < 0:
            raise EditError("音符開始時間不可為負")
        if dur <= 0:
            raise EditError("音符長度必須 > 0")
        if not 0 <= pitch <= 127:
            raise EditError(f"音高 {pitch} 超出 0..127")
        if not 1 <= vel <= 127:
            raise EditError(f"力度 {vel} 超出 1..127")

    def add_note(self, key: str, start: int, pitch: int, dur: int, vel: int = 80, ch: int = 0) -> int:
        k = self.resolve_key(key)
        self._check_note(start, dur, pitch, vel)
        src = self._target_src(k)
        nid = self._new_id(k)
        self.tracks[src].notes.append(EditNote(nid, src, int(start), int(dur), int(pitch), int(vel), ch))
        return nid

    def _pick(self, key: str, ids: Iterable[int]) -> list[EditNote]:
        by_id = {n.id: n for n in self.notes(key)}
        out: list[EditNote] = []
        for i in dict.fromkeys(ids):
            if i not in by_id:
                raise EditError(f"軌道 `{key}` 沒有音符 id {i}")
            out.append(by_id[i])
        return out

    def delete_notes(self, key: str, ids: Iterable[int]) -> int:
        picked = self._pick(key, ids)
        drop = {id(n) for n in picked}
        for td in self.tracks.values():
            td.notes = [n for n in td.notes if id(n) not in drop]
        return len(picked)

    def select_range(self, key: str, t0: int, t1: int, p0: int | None = None, p1: int | None = None) -> list[int]:
        out = []
        for n in self.notes(key):
            if t0 <= n.start < t1 and (p0 is None or p0 <= n.pitch <= p1):
                out.append(n.id)
        return out

    def move_notes(self, key: str, ids: Iterable[int], dtick: int, dsemi: int) -> None:
        picked = self._pick(key, ids)
        for n in picked:
            new = replace(n, start=n.start + dtick, pitch=n.pitch + dsemi)
            self._check_note(new.start, new.dur, new.pitch, new.vel)
        for n in picked:
            self._swap_note(n, replace(n, start=n.start + dtick, pitch=n.pitch + dsemi))

    def set_length(self, key: str, ids: Iterable[int], dur: int) -> None:
        picked = self._pick(key, ids)
        if dur <= 0:
            raise EditError("音符長度必須 > 0")
        for n in picked:
            self._swap_note(n, replace(n, dur=dur))

    def set_velocity(self, key: str, ids: Iterable[int], vel: int) -> None:
        picked = self._pick(key, ids)
        if not 1 <= vel <= 127:
            raise EditError(f"力度 {vel} 超出 1..127")
        for n in picked:
            self._swap_note(n, replace(n, vel=vel))

    def copy_notes(self, key: str, ids: Iterable[int], dest_tick: int, dest_key: str | None = None) -> list[int]:
        picked = sorted(self._pick(key, ids), key=lambda n: (n.start, n.pitch, n.id))
        if not picked:
            raise EditError("沒有要複製的音符")
        dk = self.resolve_key(dest_key or key)
        delta = dest_tick - picked[0].start
        src = self._target_src(dk)
        new_ids = []
        for n in picked:
            self._check_note(n.start + delta, n.dur, n.pitch, n.vel)
        for n in picked:
            nid = self._new_id(dk)
            self.tracks[src].notes.append(replace(n, id=nid, src=src, start=n.start + delta))
            new_ids.append(nid)
        return new_ids

    def quantize(
        self,
        key: str,
        grid_quarters: Fraction,
        strength_pct: Fraction = Fraction(100),
        rng: tuple[int, int] | None = None,
    ) -> int:
        if not 0 < strength_pct <= 100:
            raise EditError("量化強度必須在 (0, 100]")
        grid = Fraction(grid_quarters) * self.tpb
        if grid <= 0:
            raise EditError("量化格必須 > 0")
        count = 0
        for n in self.notes(key):
            if rng is not None and not (rng[0] <= n.start < rng[1]):
                continue
            bar_t0 = self.bar_to_tick(self.locate(n.start)[0])
            rel = n.start - bar_t0
            target = _round_half_up(Fraction(rel) / grid) * grid
            new_rel = Fraction(rel) + (target - rel) * strength_pct / 100
            new_start = bar_t0 + _round_half_up(new_rel)
            if new_start != n.start:
                self._swap_note(n, replace(n, start=max(0, new_start)))
                count += 1
        return count

    def add_chord(self, key: str, start: int, root: int, kind: str, dur: int, vel: int = 80) -> list[int]:
        if kind not in CHORD_TYPES:
            raise EditError(f"未知和弦型態 `{kind}`（支援：{' '.join(CHORD_TYPES)}）")
        pitches = [root + iv for iv in CHORD_TYPES[kind]]
        for p in pitches:
            self._check_note(start, dur, p, vel)
        return [self.add_note(key, start, p, dur, vel) for p in pitches]

    # ---------- 速度／拍號編輯 ----------
    def set_tempo(self, tick: int, bpm: float) -> None:
        if not 10 <= bpm <= 400:
            raise EditError(f"BPM {bpm} 超出 10..400")
        us = int(round(60_000_000 / bpm))
        keep = [e for e in self.tempo if e[0] != tick]
        src = next((e[2] for e in self.tempo if e[0] == tick), None)
        keep.append((tick, us, src))
        keep.sort(key=lambda e: e[0])
        self.tempo = keep

    def del_tempo(self, tick: int) -> None:
        if tick == 0:
            raise EditError("不能刪除第 1 小節第 1 拍的起始速度（改用 tempo set 修改）")
        if not any(e[0] == tick for e in self.tempo):
            near = sorted(self.tempo, key=lambda e: abs(e[0] - tick))[:3]
            hint = "、".join(f"{self.format_position(e[0])}" for e in near)
            raise EditError(f"該位置沒有速度事件（最近的事件：{hint or '無'}）")
        self.tempo = [e for e in self.tempo if e[0] != tick]

    def set_timesig(self, tick: int, num: int, den: int) -> None:
        if num < 1 or den not in (1, 2, 4, 8, 16, 32):
            raise EditError(f"拍號 {num}/{den} 不合法（分母需為 1 2 4 8 16 32）")
        keep = [e for e in self.timesig if e[0] != tick]
        src = next((e[3] for e in self.timesig if e[0] == tick), None)
        keep.append((tick, num, den, src))
        keep.sort(key=lambda e: e[0])
        self.timesig = keep

    # ---------- 寫回 ----------
    def to_midi(self, path: str | Path) -> Path:
        out = Path(path)
        mid = mido.MidiFile(type=self.midi_type, ticks_per_beat=self.tpb, charset="utf-8")
        keys = list(self.tracks.keys())
        if not keys:
            self.tracks["track0"] = TrackData("track0", None)
            keys = ["track0"]
        lanes: dict[str, list[tuple[int, int, int, Any]]] = {k: [] for k in keys}
        seq = 0

        def add(k: str, tick: int, prio: int, msg: Any) -> None:
            nonlocal seq
            lanes[k if k in lanes else keys[0]].append((tick, prio, seq, msg))
            seq += 1

        for k in keys:
            td = self.tracks[k]
            if td.title is not None:
                add(k, 0, -1, mido.MetaMessage("track_name", name=td.title, time=0))
            for tk, msg in td.other:
                add(k, tk, 0, msg.copy(time=0))
            for n in sorted(td.notes, key=lambda x: (x.start, x.pitch, x.id)):
                add(k, n.start, 2, mido.Message("note_on", note=n.pitch, velocity=n.vel, channel=n.ch, time=0))
                add(k, n.end, 1, mido.Message("note_off", note=n.pitch, velocity=n.off_vel, channel=n.ch, time=0))
        for tk, tp, src in self.tempo:
            add(src or keys[0], tk, 0, mido.MetaMessage("set_tempo", tempo=tp, time=0))
        for tk, nn, dd, src in self.timesig:
            add(src or keys[0], tk, 0, mido.MetaMessage("time_signature", numerator=nn, denominator=dd, time=0))
        for k in keys:
            evs = sorted(lanes[k], key=lambda e: (e[0], e[1], e[2]))
            track = mido.MidiTrack()
            prev = 0
            for tk, _p, _s, msg in evs:
                msg.time = tk - prev
                prev = tk
                track.append(msg)
            end = max(self.tracks[k].end_tick, prev)
            track.append(mido.MetaMessage("end_of_track", time=end - prev))
            mid.tracks.append(track)
        out.parent.mkdir(parents=True, exist_ok=True)
        mid.save(str(out))
        return out
