"""「帶我做」背後的音樂部分：把使用者的動作變成音符和計畫。

這裡沒有現成的旋律、和弦或曲式。每個函式都只把使用者自己彈的、畫的、點的東西換一種樣子，要用哪一種由使用者選。
"""

from __future__ import annotations

import random
from bisect import bisect_left
from statistics import median

from .hum import Melody, RawNote, tidy
from .plan import ROOTS, SCALES
from .score import Note

# 想不到要寫哪裡的時候問的問題。只問，不給答案。
DOORS = (
    "最近一次捨不得離開的地方是哪裡？", "小時候想躲起來的時候，你會去哪裡？", "有沒有一條路，你閉著眼睛也走得回去？",
    "凌晨四點還亮著燈的地方，裡面有誰？", "有一扇你一直想打開的門，門後面是什麼？", "你夢過最奇怪的地方長什麼樣子？",
    "下雨的時候，你最想待在哪裡？", "如果可以再見一個人一次，你們會約在哪裡？", "你沒去過，但是很想念的地方是哪裡？",
    "你家裡最安靜的角落，現在有什麼在動？", "搭過最長的一段車，窗外是什麼？", "有什麼東西正在慢慢消失，你想把它留下來？",
)
# 語言模型還沒準備好時的追問
WONDERS = (
    "那裡最小的聲音是什麼？", "那裡最近的光從哪裡來？", "剛剛是誰離開了那裡？", "再往前走十步，你會看到什麼？",
    "有什麼東西你看得到，卻碰不到？", "如果現在回頭，後面有什麼？",
)
# 調式給人的感覺。先聽、先選，選了才告訴他名字。
COLOURS = (
    ("亮的", "major"), ("飄在空中", "lydian"), ("舊舊的、暖的", "mixolydian"), ("很開闊", "pentatonic"), ("暗裡有光", "dorian"),
    ("在想念誰", "minor"), ("很遠、很空", "minor_pentatonic"), ("有祕密", "harmonic_minor"), ("有東西靠近", "phrygian"),
)
GROWTHS = (
    ("again", "再說一次"), ("higher", "往上走"), ("lower", "往下走"), ("mirror", "照鏡子"), ("back", "倒著說"),
    ("slow", "慢慢說"), ("half", "說到一半停住"), ("home", "回家"),
)
PADS = 10


def tempo(taps: list[float]) -> float | None:
    """敲的時間（秒）→ 每分鐘幾拍。取中位數，漏一下或快一下不會影響。"""
    gaps = [b - a for a, b in zip(taps, taps[1:]) if 0.15 < b - a < 3.0][-12:]
    if len(gaps) < 3:
        return None
    bpm = 60 / median(gaps)
    while bpm > 176:
        bpm /= 2
    while bpm < 44:
        bpm *= 2
    return round(bpm)


def ladder(root: str, mode: str, low: int = 57, count: int = PADS) -> list[int]:
    """這個調裡從 low 附近的主音開始，往上數幾個音。"""
    r = ROOTS.index(root)
    first = min((p for p in range(low - 6, low + 6) if p % 12 == r), key=lambda p: abs(p - low))
    inside = {(r + i) % 12 for i in SCALES[mode]}
    return [p for p in range(first, first + 36) if p % 12 in inside][:count]


def taste_of(root: str, mode: str, rng: random.Random) -> list[Note]:
    """聽聽看這個調：低音撐著，上面隨意走幾步。每次按都不一樣。"""
    steps = ladder(root, mode)
    at = rng.randrange(3, 6)
    out, t = [Note(0, 8, steps[0] - 12, 0), Note(0, 8, steps[0] - 5 if steps[0] + 7 in steps else steps[0], 0)], 0.5
    colour = [i for i, p in enumerate(steps) if (p - steps[0]) % 12 in _own_colour(mode)]
    if colour:
        at = rng.choice(colour)  # 從這個調最特別的音開始，才聽得出差別
    while t < 6.5:
        d = rng.choice((0.5, 0.5, 1.0, 1.5))
        out.append(Note(t, d, steps[at], 0))
        t += d
        at = max(0, min(len(steps) - 1, at + rng.choice((-2, -1, -1, 1, 1, 2, 3))))
    return [*out, Note(t, 8 - t, steps[0], 0)]


def _own_colour(mode: str) -> set[int]:
    """和一般大小調不同的音。"""
    base = "major" if 4 in SCALES[mode] else "minor"
    return set(SCALES[mode]) - set(SCALES[base]) or {4 if base == "major" else 3}


def from_keys(played: list[tuple[int, float, float]], bpm: float, beats: int, key: tuple[str, str]) -> Melody:
    """（音高, 按下, 放開）→ 對齊到半拍的動機。"""
    rows = sorted(played, key=lambda n: n[1])
    raw = [RawNote(a, max(a + 0.05, min(b, rows[i + 1][1]) if i + 1 < len(rows) else b), float(p)) for i, (p, a, b) in enumerate(rows)]
    return tidy([n for n in raw if n.end - n.start >= 0.03], bpm, beats, key)


def from_line(points: list[tuple[float, float]], bpm: float, beats: int, key: tuple[str, str], bars: int = 1) -> Melody | None:
    """畫的線（x、y 都是 0～1，y 越大越高）→ 動機。筆沒有經過的地方是休息。"""
    pts = sorted(points)
    steps, slots = ladder(*key), bars * beats * 2
    notes: list[Note] = []
    for i in range(slots):
        ys = [y for x, y in pts if i / slots <= x < (i + 1) / slots]
        if not ys:
            continue
        p = steps[max(0, min(len(steps) - 1, round(sum(ys) / len(ys) * (len(steps) - 1))))]
        if notes and notes[-1].pitch == p and abs(notes[-1].end - i / 2) < 1e-6 and notes[-1].dur < 2:
            notes[-1] = Note(notes[-1].start, notes[-1].dur + 0.5, p, 0)
        else:
            notes.append(Note(i / 2, 0.5, p, 0))
    if not notes:
        return None
    first = notes[0].start
    return Melody([Note(n.start - first, n.dur, n.pitch, 0) for n in notes], bpm, beats, *key, 0.0, exact=True)


def span(notes: list[Note], beats: int) -> int:
    """占幾小節。"""
    return max(1, -(-round(max(n.end for n in notes) * 1000) // (beats * 1000)))


def grow(seed: list[Note], how: str, root: str, mode: str, beats: int, rng: random.Random) -> list[Note]:
    """動機的下一句。幾度、停在哪裡每次不同，同一張卡可以多按幾次。"""
    r = ROOTS.index(root)
    scale = [p for p in range(21, 109) if p % 12 in {(r + i) % 12 for i in SCALES[mode]}]

    def at(p: int) -> int:
        i = bisect_left(scale, p)
        return min((k for k in (i - 1, i) if 0 <= k < len(scale)), key=lambda k: abs(scale[k] - p))

    def step(p: int, by: int) -> int:
        return scale[max(0, min(len(scale) - 1, at(p) + by))]

    if how == "higher":
        by = rng.choice((1, 2, 3, 4))
        return [Note(n.start, n.dur, step(n.pitch, by), 0) for n in seed]
    if how == "lower":
        by = rng.choice((1, 2, 3))
        return [Note(n.start, n.dur, step(n.pitch, -by), 0) for n in seed]
    if how == "mirror":
        axis = at(rng.choice([seed[0].pitch, seed[-1].pitch]))
        return [Note(n.start, n.dur, scale[max(0, min(len(scale) - 1, 2 * axis - at(n.pitch)))], 0) for n in seed]
    if how == "back":  # 節奏留著，音倒過來
        return [Note(n.start, n.dur, m.pitch, 0) for n, m in zip(seed, reversed(seed))]
    if how == "slow":
        return [Note(2 * n.start, 2 * n.dur, n.pitch, 0) for n in seed]
    if how == "half":
        return seed[: max(1, len(seed) // 2 + rng.choice((0, 1)))] if len(seed) > 1 else list(seed)
    if how == "home":
        last = seed[-1]
        tonic = min((p for p in scale if p % 12 == r), key=lambda p: abs(p - last.pitch))
        end = span(seed, beats) * beats
        return [*seed[:-1], Note(last.start, max(last.dur, end - last.start), tonic, 0)]
    return list(seed)


def join(parts: list[list[Note]], beats: int) -> list[Note]:
    """一句接一句，每一句都從新的小節開始。"""
    out, at = [], 0
    for p in parts:
        out += [Note(at + n.start, n.dur, n.pitch, 0) for n in p]
        at += span(p, beats) * beats
    return out


def scenes(line: list[float]) -> list[tuple[int, float]]:
    """畫的起伏（等距的高度，0～1）→ 每一段的（強度, 長短的比重）。段落在線真的有變化的地方分開。"""
    levels = [1 + min(4, int(y * 5)) for y in line]
    runs: list[list[int]] = []
    for e in levels:
        if runs and runs[-1][0] == e:
            runs[-1][1] += 1
        else:
            runs.append([e, 1])
    short = max(1, len(levels) // 12)
    while len(runs) > 1 and (len(runs) > 7 or min(n for _, n in runs) < short):
        i = min(range(len(runs)), key=lambda k: runs[k][1])
        near = [k for k in (i - 1, i + 1) if 0 <= k < len(runs)]
        k = min(near, key=lambda k: (abs(runs[k][0] - runs[i][0]), runs[k][1]))
        runs[k][1] += runs[i][1]
        del runs[i]
        i = 1
        while i < len(runs):  # 兩邊變成一樣高就接起來
            if runs[i][0] == runs[i - 1][0]:
                runs[i - 1][1] += runs[i][1]
                del runs[i]
            else:
                i += 1
    while len(runs) < 4:  # 很平的線也要有段落，才有故事可以說
        i = max(range(len(runs)), key=lambda k: runs[k][1])
        e, n = runs[i]
        runs[i: i + 1] = [[e, n - n // 2], [e, n // 2]]
    return [(e, float(n)) for e, n in runs]


def scene_at(parts: list[tuple[int, float]], x: float) -> int:
    """x（0～1）落在第幾段，從 1 算。"""
    whole, seen = sum(n for _, n in parts), 0.0
    for i, (_, n) in enumerate(parts, 1):
        seen += n
        if x * whole < seen:
            return i
    return len(parts)
