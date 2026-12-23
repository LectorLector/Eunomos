"""寫好的音符夠不夠好：先擋掉錯的，再排出值得聽的。這裡只讀音符，不改音符。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from .instruments import DRUMS
from .pulse import measure


@dataclass(frozen=True, order=True)
class Note:
    """時間與長度的單位是拍（四分音符）。"""

    start: float
    dur: float
    pitch: int
    program: int

    @property
    def end(self) -> float:
        return self.start + self.dur


@dataclass
class Report:
    faults: list[str] = field(default_factory=list)  # 有任何一項就不採用
    numbers: dict[str, float] = field(default_factory=dict)


def bar_shapes(notes: list[Note], bar: float, start: float, bars: int) -> list[frozenset]:
    """每小節的內容，移到小節開頭來比較，用來數有幾種不同的小節。"""
    out: list[set] = [set() for _ in range(bars)]
    for n in notes:
        i = int((n.start - start) // bar)
        if 0 <= i < bars:
            out[i].add((round(n.start - start - i * bar, 2), n.pitch, n.program))
    return [frozenset(s) for s in out]


def clashes(notes: list[Note]) -> float:
    """同時響著、相差一個半音（含大七度、小九度）的時間，占全部發聲時間的比例。"""
    tonal = sorted(n for n in notes if n.program != DRUMS)
    total = sum(n.dur for n in tonal)
    bad = 0.0
    for i, a in enumerate(tonal):
        for b in tonal[i + 1:]:
            if b.start >= a.end:
                break
            if abs(a.pitch - b.pitch) in (1, 13):
                bad += min(a.end, b.end) - b.start
    return bad / total if total else 0.0


def lead_line(notes: list[Note], program: int) -> list[Note]:
    """某件樂器每個時間點最高的音。"""
    top: dict[float, Note] = {}
    for n in notes:
        if n.program == program and (n.start not in top or n.pitch > top[n.start].pitch):
            top[n.start] = n
    return [top[k] for k in sorted(top)]


def clear(notes: list[Note], line: list[Note]) -> float:
    """旋律起音的時候，有多少次是最高的聲音。被伴奏蓋住就聽不出誰在唱。"""
    others = sorted(n for n in notes if n.program not in (DRUMS, line[0].program if line else -1))
    if not line or not others:
        return 1.0
    return sum(all(o.pitch < n.pitch for o in others if o.start <= n.start < o.end) for n in line) / len(line)


def line_faults(line: list[Note], beats: float, start: float = 0.0, bar: float = 0.0) -> list[str]:
    """主旋律不能用的理由。"""
    if len(line) < max(3, beats / 4):
        return ["旋律太稀"]
    out = []
    steps = [b.pitch - a.pitch for a, b in zip(line, line[1:])]
    run = longest = 1
    for s in steps:
        run = run + 1 if s == 0 else 1
        longest = max(longest, run)
    if longest > 5:
        out.append("旋律卡在同一個音")
    silent = max([line[0].start - start, start + beats - line[-1].end, *(b.start - a.end for a, b in zip(line, line[1:]))])
    if bar and silent > max(2 * bar, 8.0):
        out.append("旋律中間不見了")
    if len({n.pitch for n in line}) < 4 and len(line) > 8:
        out.append("旋律只有兩三個音")
    if sum(abs(s) > 12 for s in steps) > len(steps) * 0.05:
        out.append("旋律跳得太遠")
    # 三個音以內的小圈圈一直轉，例如 E G E G E G
    grams = Counter(tuple(n.pitch for n in line[i:i + 4]) for i in range(len(line) - 3))
    if len(line) > 12 and grams and grams.most_common(1)[0][1] / (len(line) - 3) > 0.3:
        out.append("旋律在原地打轉")
    return out


def examine(notes: list[Note], lead: int, bar: float, start: float, bars: int) -> Report:
    r = Report()
    if not notes:
        r.faults.append("沒有音符")
        return r
    beats = bar * bars
    line = lead_line(notes, lead)
    r.faults += line_faults(line, beats, start, bar)
    shapes = bar_shapes(notes, bar, start, bars)
    empty = sum(not s for s in shapes)
    if empty > max(1, bars // 4):
        r.faults.append("空白小節太多")
    if len(set(shapes)) < max(2, bars * 0.3):
        r.faults.append("小節重複太多")
    clash = clashes(notes)
    if clash > 0.06:
        r.faults.append("半音碰撞太多")
    onsets: dict[float, int] = defaultdict(int)
    for n in notes:
        onsets[n.start] += 1
    # 旋律的呼吸：旋律沒有新音的拍數比例
    sung = {int(n.start - start) for n in line}
    r.numbers = {
        "clash": round(clash, 4), "variety": round(len(set(shapes)) / bars, 3), "notes_per_beat": round(len(notes) / beats, 3),
        "breath": round(1 - len(sung) / beats, 3), "rhythm_kinds": float(len({n.dur for n in line})),
        "thickest": float(max(onsets.values())), **richness(notes, beats),
        **measure([replace(n, start=n.start - start) for n in notes], [replace(n, start=n.start - start) for n in line], round(bar), bars),
    }
    if bars >= 4 and (r.numbers["downbeat"] < 0.5 or r.numbers["accent"] < 0.6):
        r.faults.append("聽不出拍子")
    if bars >= 4 and len(line) >= 8 and r.numbers["square"] > 0.9:
        r.faults.append("旋律每個音都踩在拍子上")
    if r.numbers["stuck"] > 4:
        r.faults.append("旋律的節奏一直一樣")
    drums = [frozenset(x for x in s if x[2] == DRUMS) for s in shapes]
    run = longest = 1
    for a, b in zip(drums, drums[1:]):
        run = run + 1 if a and a == b else 1
        longest = max(longest, run)
    if longest > 3:
        r.faults.append("鼓一直重複同一小節")
    r.numbers["fill"] = float(len(drums) < 2 or not drums[-1] or drums[-1] != drums[-2])  # 最後一小節有沒有變化，帶進下一段
    r.numbers["clear"] = round(clear(notes, line), 3)
    return r


def intervals(line: list[Note]) -> list[int]:
    return [b.pitch - a.pitch for a, b in zip(line, line[1:])]


def kinship(line: list[Note], theme: list[Note], size: int = 3) -> float:
    """和主題的親近程度：這條旋律的音程小片段，有多少比例出現在主題或主題的倒影裡（0～1）。"""
    a, t = intervals(line), intervals(theme)
    if len(a) < size or len(t) < size:
        return 0.0
    seen = {tuple(t[i:i + size]) for i in range(len(t) - size + 1)}
    seen |= {tuple(-x for x in g) for g in seen}
    grams = [tuple(a[i:i + size]) for i in range(len(a) - size + 1)]
    return sum(g in seen for g in grams) / len(grams)


def richness(notes: list[Note], beats: float) -> dict[str, float]:
    """音樂有多豐富，每項 0～1：和聲（變化、和弦厚度、低音走向）、節奏（位置種類、切分）、聲部獨立。"""
    tonal = [n for n in notes if n.program != DRUMS]
    if not tonal:
        return {"harmony": 0.0, "rhythm": 0.0, "voices": 0.0}
    slots = max(1, int(beats // 2))
    sets, basses, sizes = [], [], []
    for i in range(slots):  # 每兩拍看一次實際響著的音級
        a, b = i * 2.0, i * 2.0 + 2.0
        weight: dict[int, float] = defaultdict(float)
        here = [n for n in tonal if n.start < b and n.end > a]
        for n in here:
            weight[n.pitch % 12] += min(n.end, b) - max(n.start, a)
        main = frozenset(pc for pc, w in weight.items() if w >= 0.5)
        if main:
            sets.append(main)
            sizes.append(len(main))
            basses.append(min(here, key=lambda n: n.pitch).pitch % 12)
    all_pcs = {pc for s in sets for pc in s}
    harmony = 0.0
    if sets:
        harmony = (
            0.35 * len(set(sets)) / len(sets)
            + 0.25 * min(1.0, max(0.0, (sum(sizes) / len(sizes) - 2.0) / 2.5))
            + 0.2 * min(1.0, (len(set(basses)) - 1) / 6)
            + 0.2 * min(1.0, max(0, len(all_pcs) - 6) / 5)
        )
    starts = sorted({n.start for n in tonal})
    places = {round(x % 1, 2) for x in starts}
    gaps = Counter(round(b - a, 2) for a, b in zip(starts, starts[1:]))
    off = [n for n in tonal if n.start % 1 and n.dur >= 0.75]  # 弱位置起音並延續過下一拍
    rhythm = 0.35 * min(1.0, (len(places) - 1) / 3) + 0.35 * min(1.0, (len(gaps) - 1) / 4) + 0.3 * min(1.0, 5 * len(off) / len(tonal))
    # 聲部獨立：用音高粗分成高、中、低三層，看它們是不是各動各的
    layers = [{n.start for n in tonal if lo <= n.pitch < hi} for lo, hi in ((0, 52), (52, 67), (67, 128))]
    layers = [x for x in layers if len(x) >= beats / 8]
    voices = 0.0
    if len(layers) > 1:
        pairs = [(a, b) for i, a in enumerate(layers) for b in layers[i + 1:]]
        voices = sum(1 - len(a & b) / min(len(a), len(b)) for a, b in pairs) / len(pairs) * (0.7 if len(layers) == 2 else 1.0)
    return {"harmony": round(harmony, 3), "rhythm": round(rhythm, 3), "voices": round(voices, 3)}


def liking(r: Report, surprise: float, pool_surprise: list[float], kin: float | None, kin_goal: float, complexity: float) -> float:
    """排序用的分數，只在沒有錯的候選之間比較。

    意外程度取候選的中段；旋律要有呼吸、節奏要有變化；和主題的關係接近這一段想要的程度。
    這個分數只決定哪幾個值得送去「聽」，不代表好不好聽。
    """
    ranked = sorted(pool_surprise)
    place = ranked.index(surprise) / max(1, len(ranked) - 1) if surprise in ranked else 0.5
    n = r.numbers
    score = 1.0 - abs(place - 0.55) / 0.55
    score += 0.8 * (1.0 - min(1.0, abs(n["breath"] - 0.3) / 0.3))
    score += 0.2 * min(4.0, n["rhythm_kinds"])
    score += 0.8 * min(1.0, n["variety"]) - 6.0 * n["clash"]
    rich = (n["harmony"] + n["rhythm"] + n["voices"]) / 3
    # 太簡單比太複雜扣得多：不足目標扣兩倍
    goal = 0.2 + 0.5 * complexity
    score -= (5.0 if rich < goal else 2.5) * abs(rich - goal)
    # 拍子要清楚、節奏要認得出來但不能每小節都一樣、旋律要真的停下來換氣
    score += 1.2 * n["downbeat"] + 1.0 * min(1.0, max(0.0, n["accent"] - 0.7) / 0.8)
    score += 1.0 * (1.0 - min(1.0, abs(n["groove"] - 0.6) / 0.4)) + 0.8 * min(1.0, n["air"] / 0.15)
    score += 0.8 * n.get("clear", 1.0) + 0.6 * n.get("fill", 1.0) - 3.0 * max(0.0, n.get("square", 0.0) - 0.7)
    if kin is not None:
        score += 1.2 * (1.0 - min(1.0, abs(kin - kin_goal) / 0.4))
    return score
