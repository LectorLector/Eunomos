"""鋼琴獨奏：兩隻手一拍一拍寫，寫得出密的快速音群。

手法（hands.py）決定手在哪裡、多密，每個音都由音樂模型選。每寫完兩小節，程式量一次毛病；不合格就只重寫
那兩小節，留最好的一次。寫的時候右手是音色 0、左手是音色 1，交出去之前併回一架鋼琴。
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby
from typing import Any, Callable

from .amt import MusicModelError, Part, beat_units
from .compose import Composer, Take, _events, _parts, _shift
from .hands import HANDS, SPOTS, Hand
from .perform import Played
from .plan import Section, Song
from .recital import BLOCK, degrees
from .score import Note, examine, intervals, lead_line

R, L = 0, 1
UNIT = 8.0  # 一次寫兩小節
TRIES = 4  # 同樣兩小節最多寫幾次
FINE_ENOUGH = 1.0  # 扣分低於這個就不重寫
WEAK = 3.0  # 留下來的還扣這麼多，就建議使用者再寫一次
PICKS = 8  # 每一拍寫幾個版本來挑
DENSE = {1: 2, 2: 3, 3: 5, 4: 7, 5: 8}  # 段落強度 → 一秒至少幾個音
CLIMB = (0, 2, 3, 5, 6, 7)  # 推進的時候，主題的開頭每小節往上幾級
ENDINGS = ((0, 1.5, 2, 4), (0, 2, 3, 4), (0, 0.5, 2, 4), (0, 1, 2, 4), (0, 2, 2.5, 4))  # 最後幾下打在哪裡


def _tops(notes: list[Note], high: bool) -> list[tuple[float, int]]:
    """每個時間點最外面的那個音。"""
    pick = max if high else min
    return [(t, pick(n.pitch for n in g)) for t, g in groupby(sorted(notes), key=lambda n: n.start)]


def _turns(line: list[int]) -> list[int]:
    return [(b > a) - (b < a) for a, b in zip(line, line[1:])]


def alike(x: list[Note], y: list[Note], span: float) -> float:
    """兩小段是不是同一個想法：節奏和走向有多少一樣，不管高低。"""
    a, b = ({n.start: n.pitch for n in z if n.start < span} for z in (x, y))
    both = sorted(set(a) & set(b))
    turn = [(a[q] - a[p]) * (b[q] - b[p]) > 0 or a[q] - a[p] == b[q] - b[p] == 0 for p, q in zip(both, both[1:])]
    return len(both) / max(1, len(set(a) | set(b))) * (0.5 + 0.5 * (sum(turn) / len(turn) if turn else 0))


def split_hands(notes: list[Note]) -> dict[int, list[Note]]:
    """已經併成一架鋼琴的音，大概猜是哪隻手：每一刻從最寬的空隙分開。"""
    out: dict[int, list[Note]] = {R: [], L: []}
    for _, g in groupby(sorted(notes), key=lambda n: n.start):
        chord = sorted(g, key=lambda n: n.pitch)
        gaps = [(b.pitch - a.pitch, i) for i, (a, b) in enumerate(zip(chord, chord[1:]), 1)]
        wide, at = max(gaps, default=(0, 0))
        if wide < 8:
            at = 0 if chord[len(chord) // 2].pitch >= 60 else len(chord)
        out[L] += [replace(n, program=L) for n in chord[:at]]
        out[R] += [replace(n, program=R) for n in chord[at:]]
    return out


class Soloist:
    """tunes：{第幾段: 要唱的旋律}；chords：{第幾段: 每兩拍的根音離主音幾個半音}。都從段落開頭算。"""

    def __init__(
        self, composer: Composer, song: Song, says: Callable[[str], None] = lambda _t: None, check: Callable[[], None] = lambda: None
    ) -> None:
        self.c = Composer(composer.model, composer.slots)  # 一拍就寫八個版本，不用每個都報告
        self.song, self.says, self.check = song, says, check
        self.home, self.steps = degrees(song)
        self.tunes: dict[int, list[Note]] = {}
        self.chords: dict[int, list[int]] = {}
        self.theme: list[Note] = []
        self.given: set[int] = set()  # 哪幾段的旋律是使用者的，不能算它的毛病
        self.hands: dict[int, dict[int, list[Note]]] = {}
        self.out: dict[int, list[Note]] = {R: [], L: []}
        self.now: list[int] = []

    # ───────────── 和聲 ─────────────
    def _degree(self, pitch: int) -> int:
        return (pitch - self.home) % 12

    def _chord(self, h: int) -> set[int]:
        s = self.steps
        i = min(range(7), key=lambda q: abs(s[q] - h))
        three = [s[i], s[(i + 2) % 7], s[(i + 4) % 7]]
        if self.song.mode == "harmonic_minor" and h == 3:
            three = [3, 7, 10]
        return {(x + self.home) % 12 for x in three}

    def _scale(self, h: int) -> set[int]:
        soft = self.song.mode == "harmonic_minor" and h == 3  # 走到關係大調，導音要還原
        return {((10 if soft and x == 11 else x) + self.home) % 12 for x in self.steps}

    def _harmony(self, line: list[Note], seed: int, closed: bool, start: bool = False) -> list[int]:
        """四小節的和聲，每兩拍一個：請模型聽著旋律寫低音，挑和旋律最合的。"""
        end = BLOCK * 4.0
        unit = beat_units(self.song.bpm)
        base = Section("低音", BLOCK, 2, ["piano", "double_bass"], "piano", "theme")
        ok = {round(b * 2 * unit) for b in range(BLOCK * 2)}
        jobs = []
        for i in range(32):
            p = _parts(self.song, base, 0.0, seed + i, ["double_bass"], False, {})
            v = p.voices[32]
            p = replace(p, budget=0.0, push=1.0, voices={32: replace(v, pitches=tuple(x for x in range(33, 51) if x % 12 in self.song.scale()), colour=(), rests=())},
                        onsets={t: w for t, w in p.onsets.items() if t > p.end or any(abs(t - k) <= 1 for k in ok)})
            jobs.append((p, line))
        best, answer = -99.0, [0, 0, 0, 0, 0, 0, 0, 0]
        for t in self.c._run(self.song, base, jobs, []):
            low = sorted({n.start: n for n in t.notes if n.program == 32}.values())
            if len(low) < BLOCK * 0.75 or low[0].start > 0.01:
                continue
            at = [self._degree(next(n.pitch for n in reversed(low) if n.start <= b * 2 + 0.01)) for b in range(8)]
            h = [at[0], at[0], at[2], at[2], at[4], at[4], at[6], at[7]]  # 一小節一換，只有最後一小節可以動兩次
            fit = sum(n.dur * (n.pitch % 12 in self._chord(h[min(7, int(n.start // 2))])) for n in line) / max(1e-6, sum(n.dur for n in line)) if line else 0.0
            goal = (1.2 * (h[-1] == 0) + 0.4 * (h[-1] == 7) + 1.8 * (h[-1] == 0 and h[-2] in (7, 11))) if closed else 0.5 * (h[-1] == 7) - 0.5 * (h[-1] == 0)
            s = (3 * fit + 0.5 * goal + 0.5 * min(3, h.count(0)) + (start and h[0] == 0) - 0.8 * (11 in h) - 0.5 * max(0, 3 - len(set(h)))
                 + 0.2 * min(4, len(set(at))) - 0.03 * sum(abs(x) > 7 for x in intervals(low)))
            if s > best and all(n.start < end for n in low):
                best, answer = s, h
        return answer

    # ───────────── 旋律 ─────────────
    def _nice(self, line: list[Note], busy: bool) -> float:
        """兩小節的旋律好不好記、好不好唱。"""
        if len(line) < 4:
            return -9.0
        iv, durs = intervals(line), [n.dur for n in line]
        span = max(n.pitch for n in line) - min(n.pitch for n in line)
        steps = sum(0 < abs(x) <= 2 for x in iv) / len(iv)
        few, many = (6, 10) if busy else (4, 7)
        gap = max([line[0].start, *(b.start - a.end for a, b in zip(line, line[1:])), UNIT - line[-1].end])
        s = 1 - abs(steps - 0.6) / 0.6 + 0.5 * min(3, len(set(durs))) + 0.8 * (max(durs) >= 1.5) + 0.6 * (1 <= sum(3 <= abs(x) <= 9 for x in iv) <= 3)
        s += 0.6 * (line[0].start < 0.01) + 0.4 * (self._degree(line[0].pitch) in (0, 3, 4, 7))
        s -= 0.6 * max(0, 5 - len({n.pitch for n in line})) + 0.5 * sum(a.pitch == d.pitch for a, d in zip(line, line[2:]))
        s -= 0.35 * max(0, few - len(line)) + 0.35 * max(0, len(line) - many) + 0.4 * max(0, len(line) - 8)
        s -= 0.25 * max(0, 5 - span) + 0.2 * max(0, span - 14) + 0.7 * max(0, sum(abs(x) >= 5 for x in iv) - 1) + 1.5 * sum(abs(x) > 9 for x in iv)
        s -= 1.2 * max(0, sum(x == 0 for x in iv) / len(iv) - 0.25) + 1.2 * max(0, sum(n.start % 1 != 0 for n in line) / len(line) - 0.4)
        return s - 0.8 * max(0, gap - 1.5)

    def _phrases(self, t0: float, past: list[Note], count: int, seed: int, busy: bool) -> list[list[Note]]:
        sec = Section("旋律", 2, 3, ["piano"], "piano", "theme")
        unit = beat_units(self.song.bpm)
        jobs = []
        for i in range(count):
            p = _parts(self.song, sec, t0, seed + i, ["piano"], False, {})
            tall = tuple(x for x in range(60, 82) if x % 12 in self.song.scale())
            jobs.append((replace(p, budget=0.8 if busy else 0.45, push=0.3, onsets={t: w for t, w in p.onsets.items() if abs(t / unit * 2 - round(t / unit * 2)) < 0.06},
                                 voices={R: replace(p.voices[R], pitches=tall, poly=1, colour=(), rests=())}), []))
        out = []
        for t in self.c._run(self.song, sec, jobs, _events(past, self.song.bpm), t0):
            line = [replace(n, dur=min(n.dur, UNIT - n.start)) for n in lead_line(t.notes, R) if n.start < UNIT]
            if len(line) > 2:
                out.append(line)
        return out

    def melody(self, seed: int, busy: bool = True, unlike: list[Note] | None = None, given: list[Note] | None = None) -> list[Note]:
        """四小節：兩小節動機，再請模型接兩小節回答，節奏要像、句尾回家。given：動機是使用者的，一個音都不改。"""
        self.check()
        firsts = [given] if given else sorted(
            self._phrases(0.0, [], 48 if busy else 32, seed, busy),
            key=lambda x: (3 * alike(x, unlike, UNIT) if unlike else 0) - self._nice(x, busy))[: 3 if busy else 2]
        best, answer = -99.0, []
        for i, first in enumerate(firsts):
            for x in self._phrases(UNIT, first, 24 if busy else 16, seed + 100 * (i + 1), busy):
                whole, last, same = first + _shift(x, UNIT), self._degree(x[-1].pitch), alike(first, x, UNIT)
                s = (self._nice(first, busy) + 0.4 * self._nice(x, busy) + 2.5 * same - 1.5 * (same > 0.95) + 2.5 * (last == 0)
                     - 1.5 * (last not in (0, 3, 4, 7)) + 0.8 * (x[-1].dur >= 1.5) - 0.6 * sum(abs(v) > 9 for v in intervals(whole)))
                if s > best:
                    best, answer = s, whole
        if not answer:
            raise MusicModelError("這次想不出可以用的主題，再試一次")
        return [replace(n, program=R) for n in answer]

    def _lift(self, notes: list[Note], steps: int) -> list[Note]:
        """在音階裡往上移幾級，只搬動已經有的音。"""
        ladder = [p for p in range(24, 109) if p % 12 in self.song.scale()]
        near = lambda p: min(range(len(ladder)), key=lambda i: abs(ladder[i] - p))
        return [replace(n, pitch=ladder[min(len(ladder) - 1, near(n.pitch) + steps)]) for n in notes]

    def prepare(self, seed: int, head: list[Note], lines: dict[int, list[Note]]) -> None:
        """先定下整首的旋律與和聲，之後每一段才接得起來。head、lines 是使用者的旋律。"""
        self.says("正在找主題")
        end = max((n.end for n in head), default=0.0)
        self.theme = self.melody(seed) if not head else self.melody(seed, given=head) if end <= UNIT else list(head)
        self.given = set(lines) | ({i for i, s in enumerate(self.song.sections) if s.job in ("主題", "高潮", "換個唱法")} if head else set())
        opening = [replace(n, dur=min(n.dur, 4 - n.start)) for n in self.theme if n.start < 4]
        home = self._harmony(self.theme, seed + 1100, True, True)
        second: list[Note] = []
        climbs = 0
        for i, s in enumerate(self.song.sections):
            if not s.job:
                continue
            self.check()
            self.says(f"正在替「{s.name}」定和聲")
            times = -(-s.bars // BLOCK)
            if s.job in ("主題", "換個唱法", "慢下來唱", "高潮"):
                if i in lines:
                    tune, base = lines[i], None
                elif s.job == "慢下來唱":
                    second = second or self.melody(seed + 5000, False, [n for n in self.theme if n.start < UNIT])
                    tune, base = [n for k in range(times) for n in _shift([replace(n, pitch=n.pitch + 12 * (k % 2)) for n in second], 16.0 * k)], second
                else:
                    tune, base = [n for k in range(times) for n in _shift(self.theme, 16.0 * k)], self.theme
                if base is self.theme:
                    chords = home * times
                elif base:
                    chords = self._harmony(base, seed + 2200, True, True) * times
                else:
                    cut = [[replace(n, start=n.start - 16 * k) for n in tune if 16 * k <= n.start < 16 * k + 16] for k in range(times)]
                    chords = [h for k, c in enumerate(cut) for h in self._harmony(c, seed + 2300 + 40 * k + i, k == times - 1, k == 0)]
            elif s.job == "推進":
                tune = [n for m in range(s.bars) for n in _shift(self._lift(opening, CLIMB[m % len(CLIMB)] + 2 * climbs), 4.0 * m)]
                climbs += 1
                chords = [h for k in range(times) for h in self._harmony([replace(n, start=n.start - 16 * k) for n in tune if 16 * k <= n.start < 16 * k + 16], seed + 3300 + 40 * k + i, False)]
            elif s.job == "收尾":
                tune, chords = [], [0] * (s.bars * 2 - 4) + [0, 7, 0, 0]
            else:
                tune = []
                chords = [h for k in range(times) for h in self._harmony([], seed + 4400 + 40 * k + i, False)][-s.bars * 2:]
                chords = ([0] if s.job == "開場" else chords[:1]) + chords[1:-1] + [7]
            self.tunes[i], self.chords[i] = tune, chords[: s.bars * 2]

    # ───────────── 一拍 ─────────────
    def _beat(
        self, hand: int, t0: float, low: int, high: int, way: int, spots: tuple[float, ...], voices: int, seed: int,
        chromatic: bool = False, wide: bool = False, chord_only: bool = False,
    ) -> int:
        """一隻手寫一拍：請模型寫幾個版本，挑最順的。回傳少了幾個音。"""
        if not spots:
            return 0
        h = self.now[min(len(self.now) - 1, int(t0 // 2))]
        chord, scale, out, outer = self._chord(h), self._scale(h), self.out, max if hand == R else min
        every = sorted(out[R] + out[L])
        busy = {(n.start, n.pitch) for n in every}
        before = sorted(n for n in out[hand] if n.start < t0)
        seen = [p for _, p in _tops([n for n in before if n.start >= t0 - 24], hand == R)]
        last = seen[-1] if before and t0 - before[-1].start <= 0.5 else None
        peaks = [b for a, b, d in zip(seen, seen[1:], seen[2:]) if b > a and b > d][-4:]
        at = [round(t0 + s, 4) for s in spots]
        pitches = [p for p in range(max(21, low), min(108, high) + 1) if chromatic or p % 12 in scale]
        if hand == L:  # 左手低的地方只用和弦音，才不會糊
            pitches = [p for p in pitches if p % 12 in chord or p > 55 and voices == 1] or pitches
        elif len(spots) == 6 and not chromatic and self.left.sings:
            pitches = [p for p in pitches if p % 12 in chord] or pitches
        if chord_only:
            pitches = [p for p in pitches if p % 12 in chord] or pitches
        if not pitches:
            return len(at)
        unit = beat_units(self.song.bpm)
        end = round((t0 + 1) * unit) - 1
        near = lambda t: next((i for i, a in enumerate(at) if abs(t - round(a * unit)) <= 1), None)
        sec = Section("一拍", 2, 5, ["piano"], "piano", "theme")
        past = [n for n in every if t0 - 14 <= n.start < t0][-110:]
        given = [n for n in every if t0 <= n.start < t0 + 2]
        jobs: list[tuple[Part, list[Note]]] = []
        for i in range(PICKS):
            p = _parts(self.song, sec, t0, seed * 7919 + int(t0 * 4) * 40 + i + 20 * hand, ["piano"], False, {})
            onsets = {t: -3.5 * near(t) if near(t) is not None else -30.0 for t in p.onsets if near(t) is not None or t > end}
            for k, a in enumerate(at):
                if not any(abs(t - round(a * unit)) <= 1 for t in onsets):
                    onsets[round(a * unit)] = -3.5 * k
            voice = replace(p.voices[R], pitches=tuple(pitches), colour=(), poly=voices, rests=(), run=99.0, off=0.0)
            jobs.append((replace(p, end=end, onsets=onsets, budget=0.0, crowd=0.0 if voices > 1 else 2.0, temperature=1.0,
                                 max_notes=len(at) * voices + 6, voices={hand: voice}), given))
        found = []
        for t in self.c._run(self.song, sec, jobs, _events(past, self.song.bpm)):
            new = sorted(n for n in t.notes if n.program == hand and (n.start, n.pitch) not in busy and t0 - 0.05 <= n.start < t0 + 1)
            starts = sorted({n.start for n in new})
            home = dict(zip(starts, at)) if len(starts) == len(at) else {x: min(at, key=lambda a: abs(a - x)) for x in starts}
            heap: dict[float, set[int]] = defaultdict(set)
            for n in new:
                heap[home[n.start]].add(n.pitch)
            g = {k: sorted(v)[:voices] for k, v in heap.items()}
            if hand == L:
                if t0 % 2 == 0 and at[0] == t0 and t0 in g:  # 換和聲的那一下，低音要是根音
                    roots = [p for p in range(24, 56) if p % 12 == (h + self.home) % 12]
                    g[t0] = [min(roots, key=lambda p: abs(p - min(g[t0][0], 45)))] + [p for p in g[t0][1:] if p > 50]
                g = {k: [v[0]] + [p for p in v[1:] if p - v[0] >= (7 if v[0] < 48 else 3)] for k, v in g.items()}
            found.append(g)
        by_beat = [[p for _, p in _tops([n for n in before if t0 - b <= n.start < t0 - b + 1], hand == R)] for b in range(1, 9)]

        def figure(line: list[int]) -> float:
            """同一小節裡走法延續；不原地轉來轉去；不照抄前面。"""
            if len(line) < 3:
                return 0.0
            w, was = _turns(line), by_beat[0]
            s = 1.6 if len(was) == len(line) and _turns(was) == w and t0 % 4 else 0.0
            s -= (1.3 if hand == L else 0.8) * (0 if wide else sum(a != b for a, b in zip(w, w[1:])))
            return s - 2.5 * (line in by_beat[:2]) - 1.0 * (line in by_beat[2:])

        def rate(g: dict[float, list[int]]) -> float:
            line = [(k, outer(v)) for k, v in sorted(g.items())]
            tops = [p for _, p in line]
            ps = ([last] if last is not None else []) + tops
            iv, qs = [b - a for a, b in zip(ps, ps[1:])], seen[-2:] + tops
            s = 3 * len(g) / len(at) + 1.8 * sum(p % 12 in chord for k, p in line if k % 0.5 < 0.01)
            s += 0.5 * sum(p % 12 in chord for v in g.values() if len(v) > 1 for p in v)
            s -= 2.5 * sum(i == 0 for i in iv) + 1.5 * sum(abs(i) > 12 for i in iv) + 0.15 * sum(max(0, abs(i) - 7) for i in iv)
            s -= 2 * sum(p == q for p, q in zip(ps, ps[2:])) + 2 * sum(b in peaks for a, b, d in zip(qs, qs[1:], qs[2:]) if b > a and b > d)
            s -= 1.5 * sum(abs(p - n.pitch) in (1, 13) for k, v in g.items() for p in v for n in given if abs(n.start - k) < 0.02)
            if way:
                s += 0.9 * sum(1 if i * way > 0 else -1 for i in iv if i)
            if voices > 1:
                s += 0.8 * sum(map(len, g.values())) / max(1, len(g))
            return s + figure(tops)

        g = max(found, key=rate, default={})
        for k, v in g.items():
            stop = min([a for a in at if a > k] + [t0 + 1])
            out[hand] += [Note(k, round(stop - k, 4), p, hand) for p in v]
        return len(at) - len(g)

    # ───────────── 兩小節 ─────────────
    def _rhythm(self, hand: int, k: int) -> str:
        """兩隻手的節奏要合得起來：三對四聽起來會亂，兩手一起衝會糊。"""
        me, other = (self.right, self.left) if hand == R else (self.left, self.right)
        mine, theirs = me.rhythm[k % len(me.rhythm)], other.rhythm[k % len(other.rhythm)]
        if mine == "三" and (theirs not in ("三", "六") or other.sings or me.sings):
            return "四"
        return "二" if hand == L and theirs == "六" and mine == "四" else mine

    def _run_hand(self, hand: int, t0: float, attempt: int, seed: int, busy: list[float], line: list[Note]) -> int:
        """照手法走兩小節。重寫的時候手的位置移一點，才不會寫出一樣的。"""
        me = self.right if hand == R else self.left
        miss = 0
        if me.name == "低音加和弦":
            for k in range(8):
                miss += self._beat(L, t0 + k, 29, 43, 0, (0,), 1, seed)
                self.out[L] += [replace(n, pitch=n.pitch - 12) for n in self.out[L] if n.start == t0 + k and n.pitch >= 33]
                miss += self._beat(L, t0 + k, 50 + k % 2 * 3, 63 + k % 2 * 3, 0, (0.5,), 3, seed)
            return miss
        off = (0, 3, -3, 5)[attempt % 4]
        off = abs(off) if hand == L else off * (1 if int(t0) % 16 < 8 else -1)
        path, last = me.path, len(me.path) - 1

        def place(x: float) -> float:
            i = min(int(x), last)
            return path[i] + (path[min(i + 1, last)] - path[i]) * (x % 1) + off

        for k in range(8):
            a, b = place(k / 8 * last), place(max(0.0, (k + 1) / 8 * last - 1e-9))
            way = (b > a + 0.8) - (b < a - 0.8)
            spots = tuple(s for s in SPOTS[self._rhythm(hand, k)] if not any(abs(t0 + k + s - x) < 0.24 for x in busy))
            low, high = round(min(a, b) - me.span / 2), round(max(a, b) + me.span / 2)
            on = [n.pitch for n in line if n.start <= t0 + k + 0.01][-1:] or [n.pitch for n in line[:1]]
            if on and high > on[0] - 1:  # 旋律要在最上面
                low, high = min(low, on[0] - 13), on[0] - 1
            miss += self._beat(hand, t0 + k, low, high, 0 if me.span > 18 else way, spots, me.voices, seed, "半音" in me.name, me.span > 18)
        return miss

    def _sing(self, hand: int, how: str, line: list[Note]) -> None:
        for n in line:
            n = replace(n, program=hand)
            self.out[hand].append(n)
            if how == "octave":
                self.out[hand].append(replace(n, pitch=n.pitch - 12))
            elif how == "chord":
                chord = self._chord(self.now[min(len(self.now) - 1, int(n.start // 2))])
                inner = max(p for p in range(n.pitch - 12, n.pitch - 2) if p % 12 in chord)
                self.out[hand] += [replace(n, pitch=p) for p in dict.fromkeys((inner, n.pitch - 12))][: 2 if n.start % 1 == 0 else 1]

    def _ending(self, bars: int, seed: int) -> None:
        """最後幾下大和弦：節奏挑一種，和弦怎麼疊由模型選。"""
        hits = [*(4.0 * m for m in range(bars - 2)), *(4.0 * (bars - 2) + x for x in ENDINGS[seed % len(ENDINGS)])]
        for t, stop in zip(hits, [*hits[1:], bars * 4.0]):
            for hand, low, high, voices in ((R, 67, 90, 4), (L, 24, 43, 1)):
                self._beat(hand, float(int(t)), low, high, 0, (t % 1,), voices, seed, chord_only=True)
                if hand == L:
                    self.out[L] += [replace(n, pitch=n.pitch + 12) for n in self.out[L] if n.start == t]
                self.out[hand] = [replace(n, dur=stop - t) if n.start == t else n for n in self.out[hand]]
        t = hits[-1]  # 最後一定回到家
        low = min(range(24, 36), key=lambda p: (p - self.home) % 12)
        self.out[L] = [n for n in self.out[L] if n.start != t] + [Note(t, bars * 4.0 - t, p, L) for p in (low, low + 12)]

    def _write_unit(self, sec: Section, tune: list[Note], t0: float, attempt: int, seed: int) -> int:
        part = [n for n in tune if t0 <= n.start < t0 + UNIT]
        miss = 0
        if not part:
            for hand in (L, R):
                miss += self._run_hand(hand, t0, attempt, seed, [], [])
            return miss
        hand = L if self.left.sings else R
        first = [n for n in tune if n.start < 16] or tune
        middle = sorted(n.pitch for n in first)[len(first) // 2]
        goal = 57 if hand == L else {"慢下來唱": 76, "高潮": 90, "推進": 79}.get(sec.job, 82)
        line = [replace(n, pitch=n.pitch + 12 * round((goal - middle) / 12)) for n in part]
        self._sing(hand, (self.left if hand == L else self.right).sings or "octave", line)
        busy = [n.start for n in part] + [n.start + x / 4 for n in part for x in range(int(min(n.dur, 0.5) * 4))]
        miss += self._run_hand(hand, t0, attempt, seed, busy, line)
        return miss + self._run_hand(R if hand == L else L, t0, attempt, seed, [], [])

    def _faults(self, sec: Section, tune: list[Note], t0: float, miss: int, mine: bool) -> list[tuple[float, str]]:
        """這兩小節有什麼毛病：（扣幾分，毛病）。mine：旋律是使用者的，旋律本身不算。"""
        g = {h: [n for n in self.out[h] if t0 <= n.start < t0 + UNIT] for h in (R, L)}
        every, out = sorted(g[R] + g[L]), []
        starts = sorted({n.start for n in every})
        if miss > 2:
            out.append((miss * 0.5, f"漏了 {miss} 個音"))
        gap = max(b - a for a, b in zip([t0, *starts], [*starts, t0 + UNIT]))
        if gap > 1.01:
            out.append((gap, f"空了 {gap:.1f} 拍"))
        singer, sung = L if self.left.sings else R, {round(n.start, 3) for n in tune}
        for h, name, hand in ((R, "右手", self.right), (L, "左手", self.left)):
            line = _tops(g[h], h == R)
            a, b = ([(round(t - t0 - k, 2), p) for t, p in line if k <= t - t0 < k + 4] for k in (0, 4))
            if len(a) > 3 and a == b:
                out.append((3.0, f"{name}兩小節一樣"))
            flow = [(q - p) * (r - q) < 0 for (s, p), (_, q), (u, r) in zip(line, line[1:], line[2:]) if u - s <= 0.52]
            if len(flow) > 8 and sum(flow) / len(flow) > 0.45 and hand.name != "高低來回跳":
                out.append(((sum(flow) / len(flow) - 0.45) * 10 + 1, f"{name}一直轉彎，沒有方向"))
            if mine and h == singer:
                line = [x for x in line if round(x[0], 3) not in sung]
            tops = Counter(q for (_, p), (_, q), (_, r) in zip(line, line[1:], line[2:]) if q > p and q > r)
            if h == R and tops and max(tops.values()) > 2:
                out.append((max(tops.values()) - 1, "右手高點一直是同一個音"))
            same = sum(p == q for (_, p), (_, q) in zip(line, line[1:]))
            if same > 3:
                out.append((same * 0.4, f"{name}同音連打 {same} 次"))
            stride = h == L and hand.name == "低音加和弦"
            jumps = sum(abs(p - q) > (40 if stride else 16) for (s, p), (t, q) in zip(line, line[1:]) if t - s <= 0.26)
            if jumps > 2:
                out.append((jumps * 0.6, f"{name}快速大跳 {jumps} 次"))
            if len(line) > 8 and not stride and max(Counter(p for _, p in line).values()) / len(line) > 0.3:
                out.append((2.0, f"{name}老是同一個音"))
        at = {h: defaultdict(list) for h in (R, L)}
        for h in (R, L):
            for n in g[h]:
                at[h][n.start].append(n.pitch)
        both = set(at[R]) & set(at[L])
        rub = sum(abs(p - q) in (1, 13) for t in both for p in at[R][t] for q in at[L][t]) / max(1, len(both))
        if rub > 0.1:
            out.append((rub * 15, "兩手撞音"))
        cross = sum(min(at[R][t]) <= max(at[L][t]) for t in both)
        if cross > 2:
            out.append((cross * 0.5, f"兩手打架 {cross} 次"))
        strong = [n for n in every if n.start % 1 == 0 and not (n.program == singer and round(n.start, 3) in sung)]
        fit = sum(n.pitch % 12 in self._chord(self.now[min(len(self.now) - 1, int(n.start // 2))]) for n in strong) / max(1, len(strong))
        if fit < 0.6:
            out.append(((0.6 - fit) * 12, "重拍合不上和聲"))
        dense = len(every) / (UNIT * 60 / self.song.bpm)
        if dense < DENSE[sec.energy]:
            out.append((DENSE[sec.energy] - dense, "太空"))
        return out

    # ───────────── 一段 ─────────────
    def patch(self, i: int, now: list[Note], span: tuple[float, float], seed: int) -> Take:
        """只重寫這一段裡的幾小節。now：這一段現在的鋼琴，span：要換掉哪裡，都從段落開頭算。旋律與和聲的安排不變。"""
        song, sec = self.song, self.song.sections[i]
        a, b = span
        self.hands.pop(i, None)
        self.now, tune = self.chords[i], self.tunes[i]
        self.right, self.left = (HANDS.get(x, Hand("", h, "", ("空",), (60,), 12, 1, "", ())) for x, h in ((sec.right, True), (sec.left, False)))
        was = [replace(n, pitch=n.pitch - sec.move) for n in now]
        self.out = split_hands([n for n in was if n.start < a])
        rnd, faults, worst = random.Random(seed), [], 0.0
        for t0 in (float(UNIT * k) for k in range(int(a // UNIT), math.ceil(b / UNIT))):
            self.check()
            keep = {h: [n for n in self.out[h] if n.start < t0] for h in (R, L)}
            tries = []
            for attempt in range(TRIES):
                self.out = {h: list(keep[h]) for h in (R, L)}
                bad = self._faults(sec, tune, t0, self._write_unit(sec, tune, t0, attempt, rnd.randrange(1, 9999)), i in self.given)
                tries.append((sum(x for x, _ in bad), self.out, [m for _, m in bad]))
                if tries[-1][0] < FINE_ENOUGH:
                    break
            total, self.out, why = min(tries, key=lambda x: x[0])
            if total >= WEAK:
                worst, faults = worst + total, faults + why
        fresh = {replace(n, pitch=n.pitch + sec.move, program=R, dur=round(min(n.dur, b - n.start), 4)) for h in (R, L) for n in self.out[h] if a <= n.start < b}
        one: dict[tuple[float, int], Note] = {}
        for n in sorted(fresh):  # 兩手彈到同一個鍵，只留長的
            if (n.start, n.pitch) not in one or one[n.start, n.pitch].dur < n.dur:
                one[n.start, n.pitch] = n
        take = Take(sorted(one.values()), R, seed, bars=sec.bars)
        take.report.faults, take.rank = list(dict.fromkeys(faults)), -worst
        return take

    def write(self, i: int, before: list[Note], seed: int) -> Take:
        """寫一段。before：前面已經定下來的全曲音符（起點從曲首算）。"""
        song, sec = self.song, self.song.sections[i]
        at = song.start_bar(i) * 4
        known = self.hands.get(i - 1)
        if known:
            back = song.start_bar(i - 1) * 4 - at
            self.out = {h: [replace(n, start=n.start + back) for n in known[h]] for h in (R, L)}
        else:
            self.out = split_hands([replace(n, start=n.start - at, pitch=n.pitch - sec.move) for n in before if n.program == R and n.start >= at - 32])
        self.now, tune = self.chords[i], self.tunes[i]
        self.right, self.left = (HANDS.get(x, Hand("", h, "", ("空",), (60,), 12, 1, "", ())) for x, h in ((sec.right, True), (sec.left, False)))
        end, worst, faults, rnd = sec.bars * 4.0, 0.0, [], random.Random(seed)
        if sec.job == "收尾":
            self.says(f"正在寫第 {at // 4 + 1} 小節，共 {song.bars} 小節")
            self._ending(sec.bars, rnd.randrange(1, 9999))
        for t0 in (float(8 * k) for k in range(-(-sec.bars // 2)) if sec.job != "收尾"):
            self.check()
            self.says(f"正在寫第 {at // 4 + int(t0 // 4) + 1} 小節，共 {song.bars} 小節")
            keep = {h: [n for n in self.out[h] if n.start < t0] for h in (R, L)}
            best: tuple[float, dict[int, list[Note]], list[str]] | None = None
            for attempt in range(TRIES):
                self.out = {h: list(keep[h]) for h in (R, L)}
                miss = self._write_unit(sec, tune, t0, attempt, rnd.randrange(1, 9999))
                bad = self._faults(sec, tune, t0, miss, i in self.given)
                total = sum(x for x, _ in bad)
                if best is None or total < best[0]:
                    best = (total, self.out, [m for _, m in bad])
                if total < FINE_ENOUGH:
                    break
                self.check()
            assert best is not None
            self.out = best[1]
            if best[0] >= WEAK:
                worst, faults = worst + best[0], faults + best[2]
        mine = {h: [replace(n, dur=round(min(n.dur, end - n.start), 4)) for n in self.out[h] if 0 <= n.start < end] for h in (R, L)}
        self.hands[i] = mine
        one: dict[tuple[float, int], Note] = {}  # 兩手彈到同一個鍵，只留長的
        for n in mine[R] + mine[L]:
            n = replace(n, pitch=n.pitch + sec.move, program=R)
            if (n.start, n.pitch) not in one or one[n.start, n.pitch].dur < n.dur:
                one[n.start, n.pitch] = n
        take = Take(sorted(one.values()), R, seed, bars=sec.bars)
        take.report = examine(take.notes, R, 4, 0.0, sec.bars)
        take.report.faults = list(dict.fromkeys(faults))
        take.rank = -worst
        return take


# ───────────── 彈 ─────────────
LOUD = {1: 46, 2: 54, 3: 64, 4: 70, 5: 82}


def touch(song: Song, played: list[Played], tunes: dict[int, list[Note]]) -> list[Played]:
    """獨奏的力度：旋律站出來，快速音群輕，往上跑變強、往下跑變弱。"""
    sung = {(round(song.start_bar(i) * 4 + n.start, 3), (n.pitch + song.sections[i].move) % 12) for i, t in tunes.items() for n in t}
    spans = [(song.start_bar(i) * 4, (song.start_bar(i) + s.bars) * 4, s) for i, s in enumerate(song.sections) if s.solo]
    out = []
    for n in played:
        s = next((s for a, b, s in spans if a <= n.start < b), None)
        if n.program != R or s is None:
            out.append(n)
            continue
        v = LOUD[s.energy]
        if (round(n.start, 3), n.pitch % 12) in sung:
            v += 28 if s.energy > 2 else 20
        else:
            v += (8 if s.job in ("開場", "衝到頂", "灑下來") else 0) + 5 * (n.start % 1 < 0.01) + 5 * (n.start % 4 < 0.01) + (n.pitch - 64) * 0.16
            v += 12 if s.job == "收尾" else 0
        out.append(replace(n, vel=int(max(30, min(122, v)))))
    return out


def pace(song: Song, curve: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """段落之間的快慢：獨奏的段落照自己的速度，交界慢慢換，不突然跳。其他段落照原本的起伏。"""
    total = max(song.start_bar(i) + s.bars for i, s in enumerate(song.sections)) * 4
    speed: list[float | None] = [None] * total
    for i, s in enumerate(song.sections):
        for b in range(song.start_bar(i) * 4, (song.start_bar(i) + s.bars) * 4):
            speed[b] = s.speed if s.solo else None
    usual, out = dict(curve), []
    bpm = curve[0][1]
    for b in range(total):
        bpm = usual.get(float(b), bpm)
        x, y = speed[b], speed[b + 1] if b + 1 < total else speed[b]
        now = bpm if x is None else round(song.bpm * (x if y is None else (x + y) / 2), 1)
        if not out or out[-1][1] != now:
            out.append((float(b), now))
    return out


def pack_plan(s: Soloist, pack: Callable[[list[Note]], Any], moved: int) -> dict[str, Any]:
    """存進專案的部分，之後重寫任何一段都接得回來。"""
    return {"tunes": {str(i): pack(t) for i, t in s.tunes.items()}, "chords": {str(i): c for i, c in s.chords.items()},
            "given": sorted(s.given), "moved": moved}
