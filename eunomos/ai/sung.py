"""使用者給的旋律怎麼用在整首歌裡。

短的當動機：主題從它長出來，後面的段落拿它變化。長的整段用上：前幾句是主題，後面的句子照順序分給
後面的段落。這裡只搬使用者自己的音，不加別的旋律。
"""

from __future__ import annotations

import random
from dataclasses import replace

from .guide import grow
from .hum import Melody
from .plan import ROOTS, Section, Song
from .score import Note

THEME = 8  # 主題最多放幾小節
MOST = 24  # 一段最多幾小節

EVERY = 4  # 發展的段落裡，每幾小節動機就換個樣子回來一次；中間由模型接著唱

# 段落和主題的關係 → 動機可以怎麼變。同一段裡輪流用，幾個版本從不同的地方開始，再挑好的
WAYS = {
    "theme": ("higher", "lower", "back"), "return": ("higher", "climb", "back"),
    "develop": ("higher", "climb", "lower", "back"), "fragment": ("climb", "half", "higher"), "contrast": ("mirror", ""),
}
CALM = {**WAYS, "return": ("lower", "slow"), "develop": ("slow", "lower", "higher"), "fragment": ("half", "slow")}


def _pieces(melody: Melody, most: int = THEME) -> list[tuple[list[Note], int]]:
    """一句一塊，起點改成從這一塊的小節開頭算，附上幾小節。一口氣唱很長的，在小節線切開。"""
    bar, out = melody.beats, []
    for p in melody.phrases:
        if not p:
            continue
        first = int(p[0].start // bar)
        last = max(first + 1, -(-round(max(n.end for n in p) * 1000) // (bar * 1000)))
        for a in range(first, last, most):
            b = min(last, a + most)
            here = [replace(n, start=round(n.start - a * bar, 4)) for n in p if a * bar <= n.start < b * bar]
            if here:
                out.append((here, b - a))
    return out


def _join(pieces: list[tuple[list[Note], int]], beats: int) -> tuple[list[Note], int]:
    notes, at = [], 0
    for p, bars in pieces:
        notes += [replace(n, start=round(n.start + at * beats, 4)) for n in p]
        at += bars
    return notes, at


def share(song: Song, melody: Melody) -> tuple[list[Note], dict[int, list[Note]]]:
    """把旋律分給各段，同時把段落調到放得下。回傳（主題的旋律，{第幾段（0 起算）: 要唱的旋律}）。"""
    k = next(i for i, s in enumerate(song.sections) if s.relation == "theme")
    theme = song.sections[k]
    theme.move, theme.mode = 0, ""
    if melody.bars <= THEME:
        theme.bars = max(theme.bars, melody.bars)
        return list(melody.notes), {}
    pieces = _pieces(melody)
    n = 1
    while n < len(pieces) and sum(b for _, b in pieces[: n + 1]) <= THEME:
        n += 1
    head, bars = _join(pieces[:n], melody.beats)
    theme.bars = max(theme.bars, bars)
    rest = pieces[n:]
    if not rest:
        return head, {}
    after = list(range(k + 1, len(song.sections)))
    homes = after[:-1] if len(after) > 1 and song.sections[after[-1]].relation == "return" else after  # 最後留給主題回來
    if not homes:
        song.sections.insert(k + 1, replace(theme, name="接著唱", relation="develop", players=list(theme.players), bars=2))
        homes = [k + 1]
    whole, done = sum(b for _, b in rest), 0
    groups: dict[int, list[tuple[list[Note], int]]] = {}
    for p, b in rest:
        groups.setdefault(homes[min(len(homes) - 1, int(done / whole * len(homes)))], []).append((p, b))
        done += b
    sections: list[Section] = []
    lines: dict[int, list[Note]] = {}
    for i, s in enumerate(song.sections):
        batch: list[tuple[list[Note], int]] = []
        batches = [batch]
        for p, b in groups.get(i, []):
            if batch and sum(x for _, x in batch) + b > MOST:
                batches.append(batch := [])
            batch.append((p, b))
        for j, batch in enumerate(batches):
            if batch:
                line, bars = _join(batch, melody.beats)
                lines[len(sections)] = line
                s = replace(s, name=s.name if not j else f"{song.sections[i].name}，接著", players=list(s.players), move=0, mode="",
                            bars=bars if j else max(s.bars, bars), relation="develop" if s.relation == "return" else s.relation)
            sections.append(s)
    song.sections = sections
    song.check()
    return head, lines


def motive(notes: list[Note], beats: int, bars: int) -> list[Note]:
    """旋律開頭最好認的一小段：最多兩小節，不超過這一段的一半；停下來換氣就算說完。"""
    limit, out = min(2.0, bars / 2) * beats, []
    for n in notes:
        if n.start >= limit or (len(out) >= 3 and n.start - out[-1].end >= 1.0):
            break
        out.append(n)
    return out


def statements(notes: list[Note], song: Song, sec: Section, seed: int, start: int = 0) -> list[Note]:
    """動機在這一段的哪裡、用什麼樣子出現：從第 start 小節（0 起算）起，每四小節一次，每次換一種變化。

    對比的段落只在開頭放倒影，一半的版本連倒影都沒有，整段由模型想。最後一次出現後面至少留兩小節收尾。"""
    bar = song.beats
    seedling = motive(notes, bar, sec.bars)
    ways = (CALM if sec.energy <= 2 else WAYS).get(sec.relation, ())
    if len(seedling) < 2 or not ways:
        return []
    rng = random.Random(seed)
    root, mode = ROOTS[(ROOTS.index(song.root) + sec.move) % 12], sec.mode or song.mode
    seedling = [replace(n, pitch=n.pitch + sec.move) for n in seedling]

    def way(how: str) -> list[Note]:
        if how != "climb":
            return grow(seedling, how, root, mode, bar, rng) if how else []
        short = [n for n in seedling if n.start < bar]  # 開頭一次比一次高
        short = [replace(n, dur=min(n.dur, bar - n.start)) for n in short]
        return short + [replace(n, start=n.start + bar) for n in grow(short, "higher", root, mode, bar, rng)]

    out: list[Note] = []
    places = range(start, max(start + 1, sec.bars - 2), EVERY) if sec.relation != "contrast" else range(start, start + 1)
    for k, at in enumerate(places):
        room = min(EVERY, sec.bars - at) * bar
        out += [replace(n, start=round(n.start + at * bar, 4), dur=min(n.dur, room - n.start)) for n in way(ways[(seed + k) % len(ways)]) if n.start < room]
    return out


def spans(notes: list[Note]) -> list[tuple[float, float]]:
    """這些音占住的時間，隔不到一拍的算同一塊。"""
    out: list[tuple[float, float]] = []
    for n in sorted(notes):
        if out and n.start - out[-1][1] < 1.0:
            out[-1] = (out[-1][0], max(out[-1][1], n.end))
        else:
            out.append((n.start, n.end))
    return out
