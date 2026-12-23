"""對一批音符做的整理：連奏、搖擺、漸強、琶音、刷弦、反轉、伸縮、對音階、擬人。

全部直接改 EditModel，時間單位是 tick。只有「擬人」會用到亂數，而且種子固定，同一個指令每次結果都一樣。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace
from typing import Callable, Iterable

from .midi_edit import EditError, EditModel, EditNote


def change(m: EditModel, key: str, ids: Iterable[int], fn: Callable[[EditNote], EditNote]) -> int:
    """逐個換掉音符；超出範圍時整批不動。"""
    picked = m._pick(key, ids)
    fresh = [fn(n) for n in picked]
    for n in fresh:
        m._check_note(n.start, n.dur, n.pitch, n.vel)
    for old, new in zip(picked, fresh):
        m._swap_note(old, new)
    return len(picked)


def _chords(notes: list[EditNote], near: int) -> list[list[EditNote]]:
    """幾乎同時開始的音算一組。"""
    groups: list[list[EditNote]] = []
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        if groups and n.start - groups[-1][0].start <= near:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def legato(m: EditModel, key: str, ids: list[int], overlap: int = 0) -> int:
    """每個音拉長到下一個音開始。最後一組不動。"""
    groups = _chords(m._pick(key, ids), m.tpb // 32)
    until = {n.id: b[0].start for a, b in zip(groups, groups[1:]) for n in a}
    return change(m, key, ids, lambda n: replace(n, dur=max(1, until[n.id] - n.start + overlap)) if n.id in until else n)


def swing(m: EditModel, key: str, ids: list[int], step: int, percent: float) -> int:
    """每兩格裡的第二格往後推。50 是平均，66.7 是三連音的搖擺。"""
    if not 50 <= percent <= 80:
        raise EditError("搖擺要在 50～80 之間（50 是平均）")
    shift = round(2 * step * percent / 100) - step

    def move(n: EditNote) -> EditNote:
        off = abs(n.start % (2 * step) - step) <= step // 4
        return replace(n, start=n.start + shift, dur=max(1, n.dur - shift)) if off else n

    return change(m, key, ids, move)


def ramp(m: EditModel, key: str, ids: list[int], first: int, last: int) -> int:
    """力度從 first 走到 last。"""
    notes = m._pick(key, ids)
    a, b = min(n.start for n in notes), max(n.start for n in notes)
    return change(m, key, ids, lambda n: replace(n, vel=max(1, min(127, round(first + (last - first) * (n.start - a) / max(1, b - a))))))


def push(m: EditModel, key: str, ids: list[int], by: int) -> int:
    """每個音都用力（正）或放輕（負）一點，彼此的輕重不變。"""
    return change(m, key, ids, lambda n: replace(n, vel=max(1, min(127, n.vel + by))))


def humanize(m: EditModel, key: str, ids: list[int], ticks: int, velocity: int, seed: int = 1) -> int:
    rng = random.Random(seed)

    def nudge(n: EditNote) -> EditNote:
        start = max(0, n.start + round(rng.gauss(0, ticks / 2))) if ticks else n.start
        vel = max(1, min(127, n.vel + round(rng.gauss(0, velocity / 2)))) if velocity else n.vel
        return replace(n, start=start, vel=vel)

    return change(m, key, ids, nudge)


def strum(m: EditModel, key: str, ids: list[int], ticks: int) -> int:
    """和弦從低到高依序彈下去；ticks 是負的就從高到低。"""
    late = {}
    for g in _chords(m._pick(key, ids), m.tpb // 32):
        for i, n in enumerate(sorted(g, key=lambda x: x.pitch, reverse=ticks < 0)):
            late[n.id] = i * abs(ticks)
    return change(m, key, ids, lambda n: replace(n, start=n.start + late[n.id], dur=max(1, n.dur - late[n.id])))


ARPS = ("up", "down", "updown", "played")


def arpeggiate(m: EditModel, key: str, ids: list[int], step: int, shape: str) -> list[int]:
    """把和弦拆成一個一個的音，走完整個和弦的長度。"""
    if shape not in ARPS:
        raise EditError(f"琶音的走法有：{'、'.join(ARPS)}")
    groups = _chords(m._pick(key, ids), m.tpb // 32)
    out: list[int] = []
    m.delete_notes(key, ids)
    for g in groups:
        order = sorted(g, key=lambda x: x.id if shape == "played" else x.pitch, reverse=shape == "down")
        if shape == "updown" and len(order) > 2:
            order += order[-2:0:-1]
        start, end = g[0].start, max(n.end for n in g)
        for i in range(max(1, (end - start) // step)):
            n = order[i % len(order)]
            out.append(m.add_note(key, start + i * step, n.pitch, min(step, end - start), n.vel, n.ch))
    return out


def reverse(m: EditModel, key: str, ids: list[int]) -> int:
    """時間倒過來。"""
    notes = m._pick(key, ids)
    a, b = min(n.start for n in notes), max(n.end for n in notes)
    return change(m, key, ids, lambda n: replace(n, start=a + b - n.end))


def invert(m: EditModel, key: str, ids: list[int]) -> int:
    """高低倒過來，以最高和最低的中間為軸。"""
    notes = m._pick(key, ids)
    axis = min(n.pitch for n in notes) + max(n.pitch for n in notes)
    return change(m, key, ids, lambda n: replace(n, pitch=axis - n.pitch))


def stretch(m: EditModel, key: str, ids: list[int], ratio: float) -> int:
    """整段拉長或縮短，從第一個音開始算。"""
    if not 0.1 <= ratio <= 10:
        raise EditError("倍率要在 0.1～10 之間")
    a = min(n.start for n in m._pick(key, ids))
    return change(m, key, ids, lambda n: replace(n, start=a + round((n.start - a) * ratio), dur=max(1, round(n.dur * ratio))))


def to_scale(m: EditModel, key: str, ids: list[int], pcs: frozenset[int]) -> int:
    """音階外的音移到最近的音階音；一樣近就往下。"""
    def near(p: int) -> int:
        return next(p + d for d in (0, -1, 1, -2, 2, -3, 3) if (p + d) % 12 in pcs)

    moved = sum(n.pitch % 12 not in pcs for n in m._pick(key, ids))
    change(m, key, ids, lambda n: replace(n, pitch=near(n.pitch)))
    return moved


def split(m: EditModel, key: str, ids: list[int], tick: int) -> list[int]:
    """在 tick 把橫跨的音切成兩個。"""
    out = []
    for n in m._pick(key, ids):
        if n.start < tick < n.end:
            m._swap_note(n, replace(n, dur=tick - n.start))
            out += [n.id, m.add_note(key, tick, n.pitch, n.end - tick, n.vel, n.ch)]
    if not out:
        raise EditError("這個位置沒有正在響的音可以切")
    return out


def join(m: EditModel, key: str, ids: list[int]) -> int:
    """同一個音高前後相連的音接成一個。"""
    by_pitch: dict[int, list[EditNote]] = defaultdict(list)
    for n in m._pick(key, ids):
        by_pitch[n.pitch].append(n)
    done = 0
    for notes in by_pitch.values():
        if len(notes) > 1:
            notes.sort(key=lambda n: n.start)
            m.delete_notes(key, [n.id for n in notes[1:]])
            m.set_length(key, [notes[0].id], max(n.end for n in notes) - notes[0].start)
            done += len(notes)
    if not done:
        raise EditError("要選同一個音高的兩個以上的音才能接起來")
    return done


def accent(m: EditModel, key: str, ids: list[int], amount: float) -> int:
    """輕重更分明（正）或更平均（負），-5～5。原本就比較重的更重，小節的第一拍也多一點。"""
    if not -5 <= amount <= 5 or not amount:
        raise EditError("輕重要在 -5～5 之間，不能是 0")
    notes = m._pick(key, ids)
    mean = sum(n.vel for n in notes) / len(notes)
    k = 1 + 0.2 * amount if amount > 0 else 1 + 0.16 * amount

    def shape(n: EditNote) -> EditNote:
        v = mean + (n.vel - mean) * k
        if amount > 0:
            _, beat, sub = m.locate(n.start)
            v += amount * (-1.0 if sub else 1.6 if beat == 1 else 0.0)
        return replace(n, vel=max(12, min(124, round(v))))

    return change(m, key, ids, shape)


def breathe(m: EditModel, key: str, ids: list[int], gap: int) -> int:
    """在樂句中間換氣：一口氣唱太久的地方，把句尾的音收短一點、收輕一點。回傳加了幾個換氣。"""
    groups = _chords(m._pick(key, ids), m.tpb // 32)
    bars = [m.locate(g[0].start)[0] for g in groups]
    fresh: dict[int, EditNote] = {}
    since, count = 0, 0
    for i in range(1, len(groups)):
        a, b = groups[i - 1], groups[i]
        end = max(n.start + n.dur for n in a)
        if b[0].start - end >= gap:
            since = i  # 本來就有休息
            continue
        long = bars[i] - bars[since]
        fits = min(n.dur for n in a) >= 1.5 * gap
        if bars[i] != bars[i - 1] and long >= 2 and fits and (long >= 4 or max(n.dur for n in a) >= m.tpb):
            for n in a:
                fresh[n.id] = replace(n, dur=max(1, b[0].start - gap - n.start), vel=max(1, n.vel - 10))
            for j, soft in ((i - 2, 6), (i - 3, 3)):
                for n in groups[j] if j > since else ():
                    fresh.setdefault(n.id, replace(n, vel=max(1, n.vel - soft)))
            since, count = i, count + 1
    change(m, key, list(fresh), lambda n: fresh[n.id]) if fresh else None
    return count


def gate(m: EditModel, key: str, ids: list[int], percent: float) -> int:
    """每個音只彈原本長度的百分之幾。"""
    if not 5 <= percent <= 200:
        raise EditError("長度要在 5～200 之間")
    return change(m, key, ids, lambda n: replace(n, dur=max(1, round(n.dur * percent / 100))))
