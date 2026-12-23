"""力度、樂句的呼吸、速度的起伏、踏板和人彈的時間感。

全部從寫好的音符算出來：力度來自位置和角色，時間差和鼓手的手勁是每個人自己慢慢飄。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, replace

from .instruments import BY_PROGRAM, DRUMS
from .plan import Song
from .pulse import FINE, HELD, weight
from .score import Note, lead_line

BASE = {1: 62, 2: 68, 3: 75, 4: 84, 5: 94}  # 段落強度 → 基準力度
LETTING_GO = 1.8  # 一句的最後一個音，最多拉長到幾秒
PHRASE_GAP = 1.0  # 旋律停這麼多拍，就當作換了一句


@dataclass(frozen=True, order=True)
class Played:
    start: float  # 拍，從曲首算
    dur: float
    pitch: int
    program: int
    vel: int


def perform(song: Song, sections: list[list[Note]]) -> list[Played]:
    """sections：每一段的音符（起點從段落開頭算）。回傳全曲、帶力度的音符。"""
    out: list[Played] = []
    for i, (sec, notes) in enumerate(zip(song.sections, sections)):
        at = song.start_bar(i) * song.beats
        lead = next(p for p, inst in BY_PROGRAM.items() if inst.key == sec.lead)
        here = BASE[sec.energy]
        before = BASE[song.sections[i - 1].energy] if i else here
        after = BASE[song.sections[i + 1].energy] if i + 1 < len(song.sections) else here - 8
        length = sec.bars * song.beats
        ramp = min(2 * song.beats, length / 2)
        line = {id(n) for n in lead_line(notes, lead)}
        shape = _phrases([n for n in notes if id(n) in line])
        alone = len({n.program for n in notes}) == 1
        if BY_PROGRAM[lead].key in SWELL:
            notes = _let_go(notes, line, length, song.bpm)
            line = {id(n) for n in lead_line(notes, lead)}
        together: dict[tuple[float, int], list[int]] = defaultdict(list)
        for n in notes:
            together[n.start, n.program].append(n.pitch)
        singers = {s.lead for s in song.sections}
        rng, hand, arm = random.Random(f"{song.title}/{i}/手勁"), [0.0], {}
        for n in sorted(notes):
            v = float(here)
            if n.start < ramp and before < here:  # 變大聲時慢慢長上來；變小聲時直接變
                v = here + (before - here) * 0.6 * (1 - n.start / ramp)
            if n.start > length - ramp and after > here:
                v += (after - here) * 0.35 * (n.start - (length - ramp)) / ramp
            v += BY_PROGRAM[n.program].level
            k = round(n.start * FINE)
            blown = BY_PROGRAM[n.program].key in SWELL  # 吹的和拉的，輕重靠一口氣慢慢變，不是一個音一個音敲
            beat = -6 if k % FINE else 9 * weight(song.beats, k) - 1  # 拍子的輕重要聽得出來
            v += beat / 3 if blown else beat
            if id(n) in line:
                v += (4 if alone else 9) + (0.6 if blown else 1.0) * shape[n.start]  # 只剩自己的時候不用蓋過別人
            elif n.program != DRUMS:
                chord = together[n.start, n.program]
                v -= 14 if blown and BY_PROGRAM[n.program].key in singers else 0  # 別段唱旋律的人在這裡幫忙伴奏，要退到後面
                v += -9 if len(chord) > 2 and min(chord) < n.pitch < max(chord) else 2 if n.pitch == min(chord) else -4
            if n.program == DRUMS:  # 鼓手的手勁也會慢慢飄
                if n.start not in arm:
                    hand[0] = 0.7 * hand[0] + rng.gauss(0, 2.2)
                    arm[n.start] = max(-7.0, min(7.0, hand[0]))
                v += arm[n.start]
            out.append(Played(round(at + n.start, 4), n.dur, n.pitch, n.program, int(max(18, min(120, round(v))))))
    at = max((song.start_bar(i) + s.bars) * song.beats for i, s in enumerate(song.sections))
    return _apart(_ring(sorted(out), at))


def _let_go(notes: list[Note], line: set[int], length: float, bpm: float) -> list[Note]:
    """吹的和拉的樂器，一句的最後一個音會慢慢放掉，不會短短一聲就斷。只看音的起點算，重算幾次都一樣。"""
    starts = sorted({n.start for n in notes if id(n) in line})
    after = dict(zip(starts, [*starts[1:], length]))
    most = LETTING_GO * bpm / 60
    return [replace(n, dur=round(max(n.dur, min(most, 0.6 * (after[n.start] - n.start))), 4))
            if id(n) in line and after[n.start] - n.end >= 1 else n for n in notes]


# 每個人平常比拍子晚多少毫秒：弦樂和鋪底起音慢所以先出來，唱旋律的人最放鬆。鼓是大家的拍子，不動。
LATE = {"held": 1.0, "lead": 11.0, "other": 7.0}
LATEST = 25.0
ROLLED = ("piano", "electric_piano", "harp", "nylon_guitar", "steel_guitar", "clean_guitar", "dulcimer", "koto", "vibraphone")


def loosen(song: Song, played: list[Played]) -> list[Played]:
    """人不會每個音都剛好踩在格子上。

    每件樂器有自己的習慣，加上慢慢飄的誤差（這一個音晚了，下一個音多半也晚一點），不是每個音各自亂數。
    最多晚二十五毫秒，只會晚不會早，所以不會跑到前一段；和弦由低到高稍微散開。同一段每次算都一樣。
    """
    ms = song.bpm / 60000  # 一毫秒幾拍
    ends = [(song.start_bar(i) + s.bars) * song.beats for i, s in enumerate(song.sections)]
    drift: dict[tuple[int, int], tuple[random.Random, list[float]]] = {}
    chords: dict[tuple[float, int], list[int]] = defaultdict(list)
    for n in played:
        chords[n.start, n.program].append(n.pitch)
    moved: dict[tuple[float, int], float] = {}
    out = []
    for n in played:
        if n.program == DRUMS:
            out.append(n)
            continue
        inst = BY_PROGRAM[n.program]
        here = (n.start, n.program)
        if here not in moved:
            i = next((k for k, end in enumerate(ends) if n.start < end), len(ends) - 1)
            rng, last = drift.setdefault((i, n.program), (random.Random(f"{song.title}/{i}/{inst.key}"), [0.0]))
            role = "lead" if inst.key == song.sections[i].lead else "held" if inst.key in HELD else "other"
            last[0] = 0.75 * last[0] + rng.gauss(0, 3.5)
            moved[here] = max(0.0, min(18.0, LATE[role] + last[0]))
        late = moved[here]
        chord = sorted(chords[here])
        if inst.key in ROLLED and len(chord) > 2:
            late += min(7.0, 2.5 * chord.index(n.pitch))
        by = late * ms
        out.append(replace(n, start=round(n.start + by, 4), dur=round(max(n.dur * 0.6, n.dur - by), 4)))
    return _apart(sorted(out))


def on_grid(start: float, bpm: float) -> float:
    """`loosen` 的反向：找回這個音原本在哪一格。"""
    home = int(start * FINE + 1e-6) / FINE
    return home if (start - home) * 60000 / bpm <= LATEST + 1 else start


# ───────────── 速度、漸強漸弱、踏板 ─────────────
def tempo_curve(song: Song, sections: list[list[Note]]) -> list[tuple[float, float]]:
    """整首歌的速度會呼吸：激動的段落快一點點，樂句收尾慢一點點，一段結束前放慢，最後慢慢停下來。

    回傳（第幾拍，速度）。有鼓的時候大家跟著鼓，起伏就小很多。"""
    speed: list[float] = []
    for i, (sec, notes) in enumerate(zip(song.sections, sections)):
        while len(speed) < song.start_bar(i) * song.beats:  # 使用者插進來的空小節
            speed.append(1.0)
        loose = 0.35 if any(n.program == DRUMS for n in notes) else 1.0
        length = sec.bars * song.beats
        here = [1.0 + 0.010 * (sec.energy - 3) * (0.5 + 0.5 * loose)] * length
        line = lead_line(notes, next(p for p, inst in BY_PROGRAM.items() if inst.key == sec.lead))
        for a, b in zip(line, line[1:]):
            if b.start - a.end >= PHRASE_GAP and a.end - 1e-6 < length:
                here[min(length - 1, int(a.end - 1e-6))] -= 0.025 * loose
        if i + 1 == len(song.sections):
            tail = min(2 * song.beats, length)
            for k in range(tail):
                here[length - tail + k] *= 1 - 0.2 * (0.6 + 0.4 * loose) * ((k + 1) / tail) ** 1.6
        elif song.sections[i + 1].energy <= sec.energy:
            for k in range(min(3, length)):
                here[length - 1 - k] -= (0.06, 0.035, 0.015)[k] * loose
        speed += here
    out: list[tuple[float, float]] = []
    for k, x in enumerate(speed):
        bpm = round(max(10.0, min(400.0, song.bpm * x)), 1)
        if not out or out[-1][1] != bpm:
            out.append((float(k), bpm))
    return out or [(0.0, song.bpm)]


SWELL = (*HELD, "violin", "viola", "cello", "fiddle", "trumpet", "horn", "trombone", "tuba", "soprano_sax", "bassoon", "oboe",
         "clarinet", "flute", "pan_flute", "shakuhachi", "harmonica")  # 音還在響的時候，力氣可以改變的樂器
PEDALED = ("piano", "electric_piano", "vibraphone")
REST = 104  # 表情控制器平常停在哪裡，往上往下都還有空間


def swells(played: list[Played], bpm: float = 120.0) -> dict[int, list[tuple[float, int]]]:
    """拉弓和吹氣的長音不會一樣大聲：先長出來，再慢慢放掉。長短用秒算，慢歌的一拍也是長音。回傳 音色編號 →（拍，表情）。"""
    by: dict[int, dict[float, float]] = defaultdict(dict)
    for n in played:
        if n.program != DRUMS and BY_PROGRAM[n.program].key in SWELL:
            by[n.program][n.start] = max(n.dur, by[n.program].get(n.start, 0.0))
    out = {}
    for program, notes in by.items():
        starts, pts = sorted(notes), []
        for i, a in enumerate(starts):
            end = min(a + notes[a], starts[i + 1] if i + 1 < len(starts) else a + notes[a])
            sec = (end - a) * 60 / bpm
            new = not i or a - (starts[i - 1] + notes[starts[i - 1]]) > 0.25  # 換過氣，重新起音
            soft = REST - (26 if new else 6)
            if sec < 0.45:
                pts.append((a, REST - 10 if new else REST))
                continue
            pts.append((a, soft))
            size = sec * 2
            top, last = min(122, REST + 4 + 3 * round(size)), max(62, REST - 14 - 4 * round(size))
            steps = max(4, int(sec * 12))
            for k in range(1, steps):
                x = k / steps
                v = soft + (top - soft) * (x / 0.45) ** 0.7 if x < 0.45 else top + (last - top) * ((x - 0.45) / 0.55) ** 1.5
                pts.append((round(a + (end - a) * x, 4), round(v)))
        out[program] = [p for i, p in enumerate(pts) if not i or p[1] != pts[i - 1][1]]
    return out


def pedals(played: list[Played], bar: int) -> dict[int, list[tuple[float, int]]]:
    """鋼琴的踏板：換和聲就換踏板，新的音和踩著的音黏在一起會糊掉時也換。回傳 音色編號 →（拍，踏板）。"""
    by: dict[int, dict[float, list[Played]]] = defaultdict(lambda: defaultdict(list))
    for n in played:
        if n.program != DRUMS and BY_PROGRAM[n.program].key in PEDALED:
            by[n.program][int(n.start * FINE + 1e-6) / FINE].append(n)  # 稍微散開的和弦算同一下
    out = {}
    for program, at in by.items():
        pts: list[tuple[float, int]] = []
        held: set[int] = set()
        since = sounding = 0.0
        for home in sorted(at):
            notes = at[home]
            t = min(n.start for n in notes)
            new = {n.pitch for n in notes}
            if held and t - sounding > 2:  # 停下來了，腳就放開
                pts.append((round(sounding + 0.5, 4), 0))
                held = set()
            low = min(new)
            muddy = any(0 < abs(p - q) <= 2 for p in new for q in held)
            moved = held and low < 55 and low % 12 != min(held) % 12
            if held and (muddy or moved or t - since >= bar):
                pts.append((round(t, 4), 0))
                held = set()
            if not held:
                pts.append((round(max(n.start for n in notes) + 0.12, 4), 127))
                since = t
            held |= new
            sounding = max(sounding if held != new else 0.0, *(n.start + n.dur for n in notes))
        pts.append((round(sounding + 0.5, 4), 0))
        out[program] = sorted(dict(pts).items())
    return out


def _phrases(line: list[Note]) -> dict[float, float]:
    """每一句從輕開始，往最高的音推，過了以後慢慢收，句尾最輕。"""
    groups: list[list[Note]] = []
    for n in line:
        if groups and n.start - groups[-1][-1].end < PHRASE_GAP and len(groups[-1]) < 24:
            groups[-1].append(n)
        else:
            groups.append([n])
    out: dict[float, float] = {}
    for g in groups:
        top = max(range(len(g)), key=lambda i: g[i].pitch)
        for i, n in enumerate(g):
            if i <= top:
                out[n.start] = 6.0 - 9.0 * (top - i) / max(1, top)
            else:
                out[n.start] = 6.0 - 15.0 * (i - top) / (len(g) - 1 - top)
    return out


def _ring(notes: list[Played], end: float) -> list[Played]:
    """全曲最後響著的音留長一點，不要突然切斷。"""
    if not notes:
        return notes
    last = max(n.start for n in notes if n.program != DRUMS) if any(n.program != DRUMS for n in notes) else end
    return [
        Played(n.start, max(n.dur, 4.0), n.pitch, n.program, n.vel) if n.start >= last - 0.5 and n.program != DRUMS else n
        for n in notes
    ]


def _apart(notes: list[Played]) -> list[Played]:
    """同一件樂器再彈同一個音時，前一個先放掉。"""
    out: list[Played] = []
    after: dict[tuple[int, int], float] = {}
    for n in reversed(notes):
        key = (n.program, n.pitch)
        room = after.get(key, float("inf")) - n.start
        if room > 0:
            out.append(replace(n, dur=min(n.dur, room)))
            after[key] = n.start
    return out[::-1]
