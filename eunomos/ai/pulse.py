"""拍子、節奏和換氣。

這裡沒有現成的節奏型。節奏是音樂模型自己起頭的：它在前幾小節放音的位置，會被每件樂器記住，後面越來越想再放在
同樣的地方，所以每首歌長出來的節奏都不一樣，但是聽得出來是同一個。這裡只固定三件所有音樂都有的事：
第一拍比較重、吹奏和歌唱的人要換氣、不是每個人都一直動。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field, replace

from .instruments import DRUMS, INSTRUMENTS

FINE = 12  # 一拍切成十二格，同時容得下十六分音符和三連音
STRONG = {3: {0: 1.0}, 4: {0: 1.0, 2: 0.4}, 5: {0: 1.0, 3: 0.4}, 6: {0: 1.0, 3: 0.5}, 7: {0: 1.0, 4: 0.4}}  # 拍號 → 重的拍
HELD = ("strings", "choir", "warm_pad", "organ", "accordion")  # 適合拉長音的
FREE_BARS = 4  # 每隔幾小節，節奏可以鬆開一次，才有過門和樂句的結尾


def weight(beats: int, k: int) -> float:
    """小節裡第 k 格的輕重（0～1），k 從小節開頭算。"""
    beat, rest = divmod(k % (beats * FINE), FINE)
    return 0.0 if rest else STRONG[beats].get(beat, 0.0)


# ───────────── 換氣 ─────────────
def breaths(bars: int, beats: int, bpm: float, energy: int, seed: int) -> list[tuple[float, float]]:
    """這一段裡不唱新音的時間（拍，從段落開頭算）。一口氣三到八秒；每一段的長短不一樣，最後一定收在換氣。"""
    rng = random.Random(seed * 7919 + bars)
    bar = beats * 60 / bpm  # 一小節幾秒
    sizes = [n for n in (1, 2, 3, 4) if 3.0 <= n * bar <= 9.0] or [1 if bar > 9 else 4]
    gap = {1: 2.0, 2: 1.5, 3: 1.5, 4: 1.0, 5: 1.0}[energy]
    out, at = [], 0
    while at < bars:
        size = min(rng.choice(sizes), bars - at)
        if bars - at - size == 1 and size < 4:
            size += 1
        at += size
        end = at * beats - rng.choice((0.0, 0.0, 0.5, 1.0))  # 有時提早換氣，下一句就從弱起拍進來
        out.append((end - min(gap, beats / 2), end))
    return out


# ───────────── 分工 ─────────────
@dataclass(frozen=True)
class Role:
    kind: str  # lead 唱旋律、floor 低音、held 長音、mover 一直動的、other
    off: float = 0.0  # 不在拍子上的偏好
    weak: float = 0.0  # 在拍子上、但不是重拍的偏好
    run: float = 99.0  # 連續動幾拍之後要停一下


def roles(players: list[str], lead: str, energy: int, seed: int) -> dict[str, Role]:
    """誰唱、誰撐低音、誰拉長音、誰動。每一段都只有一個人可以從頭動到尾，不然會糊成一片。"""
    rest = [k for k in players if k not in (lead, "drums")]
    floor = min(rest, key=lambda k: INSTRUMENTS[k].low, default=None)
    if floor and INSTRUMENTS[floor].low > 48:
        floor = None
    free = [k for k in rest if k != floor and k not in HELD]
    mover = random.Random(seed).choice(sorted(free, key=lambda k: -INSTRUMENTS[k].poly)[:2]) if free else None
    calm = 1.35 - 0.17 * energy  # 越強的段落越放得開
    out = {}
    for k in players:
        if k == lead:
            out[k] = Role("lead", 1.2 - 0.12 * energy)  # 拍子由低音和鼓撐著，旋律才能自由地搶拍、拖拍
        elif k == "drums":
            out[k] = Role("drums")
        elif k == floor:
            out[k] = Role("floor", -1.8 * calm if mover else -0.6 * calm, -0.8 * calm if mover else 0.0, 6.0)
        elif k in HELD:
            out[k] = Role("held", -5.0 * calm, -2.8 * calm, 3.0)
        elif k == mover:
            out[k] = Role("mover")
        else:
            out[k] = Role("other", -1.4 * calm, -0.4 * calm, 3.0)
    return out


def length_bias(kind: str, beats: float) -> float:
    """這個長度適不適合這個角色。"""
    if kind == "held":
        return -4.0 if beats < 1 else 2.0 if beats >= 2 else 0.0
    if kind == "floor":
        return -0.8 if beats < 0.5 else 1.0 if beats >= 1.5 else 0.3 if beats >= 1 else 0.0
    if kind == "lead":  # 旋律要有長有短
        return -0.8 if beats < 0.5 else 1.0 if beats >= 1.5 else 0.0
    return -0.8 if kind == "mover" and beats > 2 else 0.0


REACH = {"lead": 1.0, "held": 1.5, "floor": 1.0, "other": 0.5}  # 差多少拍以內，就把音拉長接到下一個音


def connect(notes: list, kinds: dict[int, str], mono: set[int]) -> list:
    """唱歌、拉長音和撐低音的人，會把一個音連到下一個音，換氣的時候才放開。單音樂器的音不會疊在一起。"""
    by: dict[int, list] = defaultdict(list)
    for n in notes:
        by[n.program].append(n)
    out = []
    for program, mine in by.items():
        starts = sorted({n.start for n in mine})
        after = dict(zip(starts, starts[1:]))
        reach = REACH.get(kinds.get(program, ""), 0.0)
        for n in mine:
            following = after.get(n.start)
            if following is not None:
                gap = following - n.end
                if 0 < gap <= reach or (gap < 0 and program in mono):
                    n = replace(n, dur=round(following - n.start, 4))
            out.append(n)
    return sorted(out)


# ───────────── 節奏的記憶 ─────────────
@dataclass
class Habit:
    """每件樂器記得自己前幾小節在哪些位置放過音。"""

    bar: int  # 一小節幾格
    strength: float
    kinds: dict[int, str] = field(default_factory=dict)  # 音色編號 → 角色
    groove: dict[int, dict[int, float]] = field(default_factory=dict)  # 主題段的節奏：音色編號 → 位置 → 出現的比例
    _bars: dict[int, dict[int, set[int]]] = field(default_factory=lambda: defaultdict(dict))

    def add(self, program: int, k: int) -> None:
        b, s = divmod(k, self.bar)
        self._bars[program].setdefault(b, set()).add(s)

    def lean(self, program: int, k: int) -> float:
        """這件樂器有多想在第 k 格（從段落開頭算）放音。"""
        b, s = divmod(k, self.bar)
        step = 2 if self.kinds.get(program) == "lead" else 1  # 旋律兩小節一個單位
        seen = [x for x in (self._bars[program].get(b - i * step) for i in (1, 2, 3)) if x]
        if seen:
            rate = sum(s in x for x in seen) / len(seen)
        elif program in self.groove:
            rate = self.groove[program].get(s, 0.0)
        else:
            return 0.0
        loose = 0.35 if b % FREE_BARS == FREE_BARS - 1 else 1.0
        lead = 0.4 if step == 2 else 1.0
        return self.strength * loose * lead * (2.4 * rate - 1.2)


def groove_of(notes: list, beats: int) -> dict[int, dict[int, float]]:
    """一段音樂裡每件樂器的節奏：小節裡每個位置有多少小節會響。"""
    bars: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for n in notes:
        b, s = divmod(round(n.start * FINE), beats * FINE)
        bars[n.program][s].add(b)
    out = {}
    for program, places in bars.items():
        total = len({b for x in places.values() for b in x})
        out[program] = {s: len(x) / total for s, x in places.items()}
    return out


def triplets(notes: list) -> bool:
    """這段音樂是三連音的感覺，還是十六分音符的感覺。"""
    places = [round(n.start * FINE) % FINE for n in notes]
    return sum(p in (4, 8) for p in places) > sum(p in (3, 9) for p in places)


# ───────────── 量拍子 ─────────────
def measure(notes: list, line: list, beats: int, bars: int) -> dict[str, float]:
    """downbeat：多少小節的第一拍有人；accent：重拍比弱位置重多少；groove：相鄰小節的節奏多像；air：旋律真正停下來的比例；
    square：旋律有多少音剛好踩在拍子上；stuck：旋律的節奏最多連續幾小節一模一樣。"""
    sung = {(n.start, n.program) for n in line}
    band = [n for n in notes if (n.start, n.program) not in sung] or notes  # 拍子由伴奏撐著，旋律不必踩在拍子上
    load: dict[int, float] = defaultdict(float)
    grids: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    keep = set(band)
    for n in notes:
        k = round(n.start * FINE)
        load[k] += 0.0 if n not in keep else (1.0 + 0.5 * min(n.dur, 2.0)) * (1.5 if n.pitch < 52 and n.program != DRUMS else 1.0)
        grids[n.program][k // (beats * FINE)].add(k % (beats * FINE))
    bar = beats * FINE
    down = [load.get(b * bar, 0.0) for b in range(bars)]
    weak = [v for k, v in load.items() if v and not weight(beats, k)]
    here = sum(down) / max(1, bars)
    there = sum(weak) / len(weak) if weak else 0.0
    alike = []
    for places in grids.values():
        for b, x in places.items():
            for y in (places.get(b + 1), places.get(b + 2)):
                if y:
                    alike.append(len(x & y) / len(x | y))
    still = sum(max(0.0, b.start - a.end) for a, b in zip(line, line[1:]) if b.start - a.end >= 0.4)
    still += max(0.0, bars * beats - line[-1].end) if line else 0.0
    rows: dict[int, set[int]] = defaultdict(set)
    for n in line:
        k = round(n.start * FINE)
        rows[k // bar].add(k % bar)
    run = longest = 1
    for b in range(1, bars):
        run = run + 1 if rows.get(b) and rows.get(b) == rows.get(b - 1) else 1
        longest = max(longest, run)
    return {
        "square": round(sum(round(n.start * FINE) % FINE == 0 for n in line) / len(line), 3) if line else 0.0,
        "stuck": float(longest),
        "downbeat": round(sum(v > 0 for v in down) / max(1, bars), 3),
        "accent": round(min(4.0, here / there) if there else 4.0, 3),
        "groove": round(sum(alike) / len(alike), 3) if alike else 0.0,
        "air": round(min(1.0, still / (bars * beats)), 3),
    }
