"""哼歌輸入：把哼出來的聲音變成整齊的 MIDI 旋律。

抓音高沿用修音功能的 YIN 偵測。人哼歌的音高會慢慢飄，每一句的快慢也不一樣，所以每個音各自扣掉
當時的偏差，每一句各自對拍子。每一項猜測都可以由使用者指定。原始的音高與時間會一併保留。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from eunomos.engine.tune import HOP_S, detect_pitch, segment_notes

from .plan import ROOTS, SCALES
from .score import Note

# Krumhansl 與 Kessler 的調性輪廓
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
SHORTEST = 0.07  # 秒；更短的多半是滑音或雜音
SCOOP = 0.125  # 秒；緊接著往上走、比這短的音，是起音前的滑音
BREATH = 0.45  # 秒；停這麼久才算換一句
DRIFTS = np.arange(-1.2, 1.21, 0.1)  # 哼的音可能偏掉幾個半音


class HumError(ValueError):
    """聽不出旋律。"""


@dataclass(frozen=True)
class RawNote:
    start: float  # 秒
    end: float
    pitch: float  # 帶小數的 MIDI 音高


@dataclass
class Melody:
    """整理好的旋律。音符以拍為單位，program 固定為 0，之後再決定由誰演奏。"""

    notes: list[Note]
    bpm: float
    beats: int
    root: str
    mode: str
    detune: float  # 哼的人整體偏高（正）或偏低（負）幾個半音
    raw: list[RawNote] = field(default_factory=list)
    step: float = 0.5  # 整理時最小的格子，單位是拍
    moved: int = 0  # 整理之後又移了幾個半音
    first: float = 0.0  # 第一個音離小節開頭幾拍；弱起拍的旋律不是從第一拍開始
    exact: bool = False  # 一個一個放進去的，長度本來就是準的，不用再整理
    heads: list[int] = field(default_factory=lambda: [0])  # 每一句從第幾個音開始
    uneven: bool = False  # 每一句快慢不同，各自對過拍子

    @property
    def phrases(self) -> list[list[Note]]:
        return [self.notes[a:b] for a, b in zip(self.heads, [*self.heads[1:], len(self.notes)])]

    @property
    def bars(self) -> int:
        end = max((n.end for n in self.notes), default=0.0)
        return max(1, math.ceil(end / self.beats - 1e-6))

    def begin(self, beat: float) -> "Melody":
        """第一個音放在第 beat 拍（1 起算），整條跟著移。"""
        by = beat - 1 - self.first
        return replace(self, notes=[replace(n, start=round(n.start + by, 4)) for n in self.notes], first=beat - 1)

    def transpose(self, semitones: int) -> "Melody":
        """整條移高或移低，調跟著走。"""
        notes = [replace(n, pitch=n.pitch + semitones) for n in self.notes]
        if any(not 0 <= n.pitch <= 127 for n in notes):
            raise HumError(f"移動 {semitones} 個半音會超出 MIDI 的音域")
        return replace(self, notes=notes, moved=self.moved + semitones, root=ROOTS[(ROOTS.index(self.root) + semitones) % 12])

    def into_range(self, low: int, high: int) -> "Melody":
        """移八度，讓旋律盡量落在某件樂器的音域裡。"""
        best = min(
            (12 * k for k in range(-5, 6)),
            key=lambda s: (sum(not low <= n.pitch + s <= high for n in self.notes), abs(s)),
        )
        return self.transpose(best)


def listen(audio: np.ndarray, sr: int) -> list[RawNote]:
    """音訊（聲道, 樣本）→ 一個個音。同一個音高連續哼兩次時，靠音量的凹陷分開。"""
    x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
    peak = float(np.max(np.abs(x), initial=0.0))
    if peak < 1e-3:
        raise HumError("錄到的聲音太小，請靠近麥克風再哼一次")
    x = x / peak * 0.9
    found = segment_notes(detect_pitch(x, sr))
    hop = int(round(HOP_S * sr))
    mono = x.mean(axis=0)
    n = mono.size // hop
    level = np.sqrt(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1))
    level = np.convolve(level, np.ones(3) / 3, mode="same")
    out: list[RawNote] = []
    for f in found:
        cuts = _dips(level, int(f["t0"] / HOP_S), int(f["t1"] / HOP_S))
        edges = [f["t0"], *(c * HOP_S for c in cuts), f["t1"]]
        out += [RawNote(a, b, f["pitch"]) for a, b in zip(edges, edges[1:]) if b - a >= SHORTEST]
    if len(out) < 2:
        raise HumError("聽不出旋律，請用「噠」或「嗚」哼清楚一點")
    return _no_scoops(out)


def _no_scoops(raw: list[RawNote]) -> list[RawNote]:
    """起音前從下面滑上來的一小截，併進它後面的音。"""
    out: list[RawNote] = []
    for n in raw:
        last = out[-1] if out else None
        if last and last.end - last.start < SCOOP and n.start - last.end < 0.02 and n.pitch > last.pitch + 0.6:
            out[-1] = RawNote(last.start, n.end, n.pitch)
        else:
            out.append(n)
    return out if len(out) > 1 else raw


def split(raw: list[RawNote]) -> list[int]:
    """在換氣的地方分句，回傳每一句的第一個音。太短的一句併進離它比較近的那一句。"""
    if not raw:
        return [0]
    usual = float(np.median([b.start - a.start for a, b in zip(raw, raw[1:])])) if len(raw) > 1 else 0.0
    gap = [0.0, *(b.start - a.end for a, b in zip(raw, raw[1:]))]
    heads = [0, *(i for i in range(1, len(raw)) if gap[i] > max(BREATH, 1.2 * usual))]
    while len(heads) > 1:
        ends = [*heads[1:], len(raw)]
        k = next((k for k, (a, b) in enumerate(zip(heads, ends)) if b - a < 5 and raw[b - 1].end - raw[a].start < 8 * usual), None)
        if k is None:
            break
        after = gap[heads[k + 1]] if k + 1 < len(heads) else math.inf
        heads.pop(k if k and gap[heads[k]] <= after else k + 1)
    return heads


def _dips(level: np.ndarray, a: int, b: int) -> list[int]:
    """音量先掉到兩側的一半以下再回來的地方。"""
    cuts, last = [], a
    for i in range(a + 8, b - 8):
        if level[i] != level[max(a, i - 4): i + 5].min():
            continue
        left, right = level[last:i].max(initial=0.0), level[i: min(b, i + 25)].max(initial=0.0)
        if level[i] < 0.5 * min(left, right) and i - last >= 8:
            cuts.append(i)
            last = i
    return cuts


def drift(raw: list[RawNote], scale: set[int]) -> tuple[list[float], float]:
    """每個音當時偏掉多少，還有照這個音階唱要彎多少（越小越像這個音階）。偏差只能慢慢變，不能一個音一個音亂跳。"""
    size = np.array([min(0.5, n.end - n.start) for n in raw])
    near = np.array([min(abs(k - q) for q in (s + 12 * o for s in scale for o in (-1, 0, 1))) for k in np.arange(0, 12, 0.1)])
    miss = np.array([[near[round((n.pitch - o) % 12 * 10) % 120] ** 2 for o in DRIFTS] for n in raw]) * 4 * size[:, None]
    turn = 4.8 * (DRIFTS[:, None] - DRIFTS[None, :]) ** 2
    cost, back = miss[0] + 0.15 * DRIFTS**2, []
    for row in miss[1:]:
        ways = cost[:, None] + turn
        back.append(ways.argmin(0))
        cost = ways.min(0) + row + 0.02 * DRIFTS**2
    at = int(cost.argmin())
    path = [at]
    for b in reversed(back):
        at = int(b[at])
        path.append(at)
    return [float(DRIFTS[i]) for i in reversed(path)], float(cost.min() / max(size.sum(), 1e-6))


def guess_key(raw: list[RawNote], offset: float | None = None) -> tuple[str, str]:
    """offset：已經知道整體偏多少（例如彈的，就是 0）；沒給就讓每個音慢慢飄，挑最不用硬彎的調。"""
    best, key = -99.0, ("C", "major")
    for low in range(12):  # 大調和它的關係小調用同一組音
        scale = {(low + i) % 12 for i in SCALES["major"]}
        path, bend = ([offset] * len(raw), 0.0) if offset is not None else drift(raw, scale)
        hist = np.zeros(12)
        for n, o in zip(raw, path):
            hist[round(n.pitch - o) % 12] += n.end - n.start
        last = round(raw[-1].pitch - path[-1]) % 12
        for r, profile, mode in ((low, MAJOR, "major"), ((low + 9) % 12, MINOR, "minor")):
            c = float(np.corrcoef(hist, np.roll(profile, r))[0, 1]) - 5 * bend
            c += 0.08 * (last == r)  # 哼完常常停在主音
            if c > best:
                best, key = c, (ROOTS[r], mode)
    return key


def guess_bpm(raw: list[RawNote], heads: list[int] | None = None) -> float:
    """讓每個音的起點最貼近半拍格線的速度；差不多好的時候，選接近 95 的。每一句從自己的第一個音算起。"""
    heads = heads or [0]
    zero = np.repeat([raw[h].start for h in heads], np.diff([*heads, len(raw)]))
    t = np.array([n.start for n in raw]) - zero
    best, bpm = -9.0, 95.0
    for cand in np.arange(56.0, 168.0, 0.5):
        beat = 60.0 / cand
        eighth = np.mean(np.cos(2 * np.pi * t / (beat / 2)))
        whole = np.mean(np.cos(2 * np.pi * t / beat))
        score = eighth + 0.45 * whole - 0.45 * abs(math.log2(cand / 95.0))
        if score > best:
            best, bpm = float(score), float(cand)
    return bpm


def _own_pace(raw: list[RawNote], heads: list[int], beat: float) -> list[float]:
    """每一句自己的一拍幾秒。差不多就跟整首一樣，明顯唱快或唱慢了才分開算。"""
    out = []
    for a, b in zip(heads, [*heads[1:], len(raw)]):
        t = np.array([n.start for n in raw[a:b]]) - raw[a].start

        def fits(size: float) -> float:
            return float(np.mean(np.cos(4 * np.pi * t / size)) - 0.8 * abs(math.log2(size / beat)))

        best = max((beat * k for k in np.arange(0.8, 1.26, 0.01)), key=fits)
        out.append(best if b - a >= 5 and fits(best) > fits(beat) + 0.15 else beat)
    return out


def tidy(
    raw: list[RawNote], bpm: float | None = None, beats: int = 4, key: tuple[str, str] | None = None,
    step: float = 0.5, strength: float = 1.0,
) -> Melody:
    """修整齊：起點貼到格線、音高貼到音階。strength 小於 1 時保留一部分原本的時間感。"""
    if not raw:
        raise HumError("沒有音符")
    heads = split(raw)
    root, mode = key or guess_key(raw)
    tempo = bpm or guess_bpm(raw, heads)
    scale = {(ROOTS.index(root) + i) % 12 for i in SCALES[mode]}
    off, _ = drift(raw, scale)
    paces = _own_pace(raw, heads, 60.0 / tempo)
    uneven = len(set(paces)) > 1
    starts: list[float] = []
    exacts: list[float] = []
    pace = []
    for i, n in enumerate(raw):
        if i in heads:
            beat, zero, at = paces[heads.index(i)], n.start, 0.0
            if i:  # 快慢不同的時候，每一句都從新的小節開始；一樣的話照原本停的長度
                at = beats * max(math.ceil((starts[-1] + step) / beats - 1e-6), round((exacts[-1] + (n.start - raw[i - 1].start) / beat) / beats)) \
                    if uneven else (n.start - raw[0].start) / beat
        pace.append(beat)
        exact = at + (n.start - zero) / beat
        exacts.append(exact)
        s = round(exact / step) * step
        if starts and s <= starts[-1]:
            s = starts[-1] + step
        starts.append(s)
    notes = []
    for i, n in enumerate(raw):
        limit = starts[i + 1] if i + 1 < len(raw) else math.inf
        d = max(step, round((n.end - n.start) / pace[i] / step) * step)
        gap = limit - (starts[i] + d)
        if gap < 0 or 0 < gap <= step:  # 換氣的小空隙接起來
            d = limit - starts[i]
        s = starts[i] * strength + exacts[i] * (1 - strength)
        notes.append(Note(round(s, 4), round(d, 4), _snap(n.pitch - off[i], scale), 0))
    weight = [n.end - n.start for n in raw]
    return Melody(notes, round(tempo, 1), beats, root, mode, round(float(np.average(off, weights=weight)), 2), list(raw), step,
                  heads=heads, uneven=uneven)


def placed(items: list[tuple[int | None, float]], bpm: float, beats: int, key: tuple[str, str] | None = None) -> Melody:
    """一個一個放的音：（音高, 幾拍），音高是 None 就是休息。"""
    notes, raw, at = [], [], 0.0
    for pitch, length in items:
        if pitch is not None:
            notes.append(Note(round(at, 4), length, pitch, 0))
            raw.append(RawNote(at * 60 / bpm, (at + length) * 60 / bpm, float(pitch)))
        at += length
    if not notes:
        raise HumError("還沒有音")
    root, mode = key or guess_key(raw, 0.0)
    return Melody(notes, bpm, beats, root, mode, 0.0, raw, exact=True, heads=split(raw))


def _snap(p: float, scale: set[int]) -> int:
    """最近的音。離音階外的音很近、離音階內的音很遠時，當成哼的人故意唱的變化音。"""
    near = round(p)
    if near % 12 in scale:
        return near
    inside = min((q for q in range(near - 2, near + 3) if q % 12 in scale), key=lambda q: abs(q - p))
    return near if abs(near - p) < 0.2 and abs(inside - p) > 0.85 else inside
