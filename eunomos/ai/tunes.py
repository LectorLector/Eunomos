"""主旋律：從使用者的那一頁原話，寫三條不同的旋律，連樂器一起。

語言模型一次決定一件小事：挑哪一句話來寫、聽起來明亮還是難過、快慢、安靜或熱鬧、誰唱、誰伴奏。音樂模型寫音。
程式鎖住使用者說過的（樂器、拍子、調、不要什麼），讓三條彼此不同，再從很多版本裡留下毛病最少、最好認的。
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .compose import Composer
from .idea import LanguageModel, _obj
from .instruments import DRUMS, INSTRUMENTS
from .plan import MODE_NAMES, ROOTS, Section, Song
from .score import Note, kinship, lead_line
from .talk import ASKER, SLOTS, Talk
from .wish import LONGEST_BAR, PACES, Wish

MOODS = {
    "明亮、開朗": "major", "明亮，但有點飄": "lydian", "樸素、像老歌": "mixolydian", "難過，但帶一點光": "dorian",
    "難過": "minor", "緊張、有戲": "harmonic_minor",
}
LOUD = {"安靜，音很少": 2, "平常": 3, "熱鬧，音很多": 4}
SING = [k for k, i in INSTRUMENTS.items()
        if i.high >= 72 and i.program != DRUMS and k not in ("warm_pad", "choir", "strings", "organ", "viola")]
BACK = ["piano", "electric_piano", "nylon_guitar", "steel_guitar", "harp", "vibraphone", "strings", "warm_pad", "accordion", "marimba",
        "clean_guitar"]
COUNT = 3  # 一次寫幾條
BATCHES = 5  # 都有毛病就再寫一批，最多幾批
SLOW = 84  # 比這個慢又安靜時，音會少到不成旋律；安靜交給演奏的力度


@dataclass
class Tune:
    """一條旋律：從哪一句話來、怎麼決定的、寫出來的音。"""

    source: str
    mood: str
    pace: str
    loud: str
    lead: str
    back: str
    bpm: float
    beats: int
    root: str
    mode: str
    bars: int = 8
    notes: list[list[float]] = field(default_factory=list)  # 起點、長度、音高、樂器
    faults: list[str] = field(default_factory=list)
    own: bool = False  # 使用者自己哼的、彈的；一個音都不改
    heads: list[int] = field(default_factory=lambda: [0])
    audio: str = ""  # 試聽用的檔案

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def played(self) -> list[Note]:
        return [Note(float(a), float(b), int(c), int(d)) for a, b, c, d in self.notes]

    def line(self) -> list[Note]:
        return lead_line(self.played(), INSTRUMENTS[self.lead].program)

    def words(self) -> str:
        who = INSTRUMENTS[self.lead].name + (f"唱，{INSTRUMENTS[self.back].name}伴奏" if self.back else "唱")
        return f"{who}。每分鐘 {self.bpm:g} 拍，{self.beats} 拍子，{self.root} {MODE_NAMES[self.mode]}"

    def song(self, title: str = "旋律") -> Song:
        """只有這一條旋律的小曲子，用來寫和試聽。"""
        energy = LOUD.get(self.loud, 3)
        energy = max(energy, 3) if self.bpm < SLOW else energy
        who = [self.lead, *([self.back] if self.back else [])]
        s = Song(title, self.source, float(self.bpm), self.beats, self.root, self.mode, who, [],
                 [Section("主旋律", self.bars, energy, list(who), self.lead, "theme")], 0.4, [], 0.45)
        s.check()
        return s


FAMILIES = {
    "弦樂": ["strings", "violin", "cello", "viola", "double_bass"], "吉他": ["nylon_guitar", "steel_guitar", "clean_guitar", "drive_guitar"],
    "銅管": ["horn", "trumpet", "trombone", "tuba"], "木管": ["flute", "clarinet", "oboe", "bassoon"], "薩克斯風": ["soprano_sax"],
    "合唱": ["choir"], "人聲": ["choir"], "貝斯": ["electric_bass", "double_bass"], "低音提琴": ["double_bass"], "合成器": ["warm_pad"],
    "打擊": ["drums", "timpani", "marimba"], "鼓": ["drums", "timpani"],
}
ONLY = re.compile(r"就好|就夠|就可以|而已|只要|只用|只有|只想")


def groups(text: str) -> list[list[str]]:
    """他的話裡點名的樂器，照出現的順序。說的是一類（弦樂、吉他），就是那一類的每一件。"""
    names = {**FAMILIES, **{i.name: [i.key] for i in INSTRUMENTS.values()}}
    found = re.findall("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)), text)
    return [names[n] for n in dict.fromkeys(found)]


def named(text: str) -> list[str]:
    """他的話裡點名的樂器。"""
    return list(dict.fromkeys(k for g in groups(text) for k in g))


def paces(text: str) -> list[str]:
    """他說的快慢，合得上哪幾種速度；沒說就是每一種。"""
    keys = list(PACES)
    if re.search(r"(不要|別|不用|不能|不)(太|很)?快", text):
        return keys[:3]
    if re.search(r"(不要|別|不用|不能|不)(太|很)?慢", text):
        return keys[2:]
    slow, fast = bool(re.search(r"慢|緩", text)), bool(re.search(r"快|急", text))
    return keys if slow == fast else keys[:2] if slow else keys[3:]


class Decider:
    """替語言模型準備問題：每次只給說得通的選項，順序打散，不然它老是選第一個。"""

    def __init__(self, lm: LanguageModel, talk: Talk, wish: Wish, seed: int) -> None:
        self.lm, self.page = lm, talk.page
        self.rng = random.Random(seed)
        said = talk.said()
        self.wish = wish.over(self._heard(said, "，".join(talk.page["速度"])))
        self.sheet = talk.sheet() + (f"\n風格：{self.wish.style}" if self.wish.style else "")
        self.banned = set(named("，".join(talk.page["不要"]))) - set(self.wish.players)
        if self.wish.only:
            self.banned |= set(INSTRUMENTS) - set(self.wish.players) - {self.wish.lead}
        if any(re.search(r"鼓", x) for x in talk.page["不要"]):
            self.banned |= {"drums", "timpani"}
        self.needed = groups("，".join(talk.page["聲音"]))  # 整首裡一定聽得到的，每一類至少一件
        if self.needed and not self.wish.players and any(ONLY.search(x) for x in talk.page["聲音"]):  # 「鋼琴跟弦樂就好」
            self.banned |= set(INSTRUMENTS) - {k for g in self.needed for k in g} - {self.wish.lead}
        self.paces = paces("，".join(talk.page["速度"] or talk.page["氣氛"]))
        self.asked = [k for k in ([self.wish.lead] if self.wish.lead else [*self.wish.players, *named(said)]) if k in SING and k not in self.banned]
        self.asked = list(dict.fromkeys(self.asked))

    @staticmethod
    def _heard(said: str, pace: str) -> Wish:
        w = Wish.heard(said)
        if m := re.search(r"\b([A-G][#b]?) ?(dorian|lydian|mixolydian|phrygian|minor|major)\b", said, re.I):
            w.root, w.mode = w.root or m[1], m[2].lower()
        if not w.bpm and (m := re.search(r"(?<![\d/])(\d{2,3})(?![\d/])", pace)) and 40 <= int(m[1]) <= 200:
            w.bpm = float(m[1])
        return w

    def pick(self, ask: str, options: Any, note: str = "", temperature: float = 0.6) -> str:
        o = list(options)
        self.rng.shuffle(o)
        if len(o) == 1:
            return o[0]
        return self.lm.ask(f"有人想寫一首歌，他說：\n{self.sheet}\n\n{note}{ask}\n" + "\n".join(o),
                           _obj(pick={"type": "string", "enum": o}), self.rng.randrange(2**30), temperature, ASKER)["pick"]

    def title(self) -> str:
        """歌名從他自己的話裡找。"""
        d = self.lm.ask(f"有人想寫一首歌，他說：\n{self.sheet}\n\n從他的話裡找一個歌名，六個字以內，要具體，不要形容詞堆在一起，不要標點。",
                        _obj(title={"type": "string", "minLength": 2, "maxLength": 10}), self.rng.randrange(2**30), 0.7, ASKER)
        return re.sub(r"[《》「」『』。，！？\s]", "", d["title"]) or "新歌"

    # ───────────── 三條旋律 ─────────────
    def tune(self, others: list[Tune]) -> Tune:
        """再決定一條，和 others 盡量不同。"""
        w = self.wish
        lines = [x for k in ("題材", "氣氛", "起伏") for x in self.page[k] if len(x) > 3] or [x for k in SLOTS if k != "不要" for x in self.page[k]]
        fresh = [x for x in lines if x not in [t.source for t in others]] or lines or ["一首沒有歌詞的曲子"]
        source = self.pick("哪一句話最該變成一條旋律？", fresh)
        note = f"現在只替這一句話寫旋律：「{source}」\n"

        def free(options: Any, used: list[str]) -> list[str]:
            return [x for x in options if x not in used] or list(options)

        mood = "" if w.mode else self.pick("這條旋律聽起來是哪一種？", free(MOODS, [t.mood for t in others]), note)
        speeds = {PACES[k][2]: PACES[k] for k in self.paces}
        if w.pace:
            speeds = {PACES[w.pace][2]: PACES[w.pace]}
        pace = PACES[w.pace][2] if w.pace else "" if w.bpm else self.pick("這條旋律走得多快？", free(speeds, [t.pace for t in others]), note)
        loud = self.pick("它是安靜還是熱鬧？", LOUD, note)
        sound = "；".join(self.page["聲音"])
        if self.asked:
            lead = self.asked[len(others) % len(self.asked)]
        else:
            able = [k for k in SING if k not in self.banned] or [k for k in w.players if k not in ("drums", "timpani")] or SING
            names = {INSTRUMENTS[k].name: k for k in able}
            lead = names[self.pick("誰來唱這條旋律？" + (f"他想聽到「{sound}」，選聽起來最接近的。" if sound else ""),
                                   free(names, [INSTRUMENTS[t.lead].name for t in others]), note)]
        names = {INSTRUMENTS[k].name: k for k in BACK if k not in self.banned and k != lead}
        back = ""
        if names:
            back = names[self.pick(f"誰替{INSTRUMENTS[lead].name}伴奏？", free(names, [INSTRUMENTS[t.back].name for t in others if t.back]), note)]
        beats = w.beats or self.rng.choice((3, 4, 4))
        bpm = w.bpm or max(self.rng.randint(*speeds[pace][:2]), round(60 * beats / LONGEST_BAR))
        t = Tune(source, mood, pace, loud, lead, back, float(bpm), beats, w.root or self.rng.choice(ROOTS), w.mode or MOODS[mood])
        t.bars = 8 if 8 * beats * 60 / bpm <= 22 else 4
        return t


def write(composer: Composer, tune: Tune, others: list[Tune], slots: int, seed: int, check: Callable[[], None] = lambda: None) -> None:
    """請音樂模型寫這一條，留下毛病最少、最好認、又不像別條的那一版。"""
    song, lead = tune.song(), INSTRUMENTS[tune.lead].program
    lines = [t.line() for t in others if t.notes]
    pool = []
    for n in range(BATCHES):
        for x in composer.sketches(song, slots, seed + n * slots, song.palette, tune.bars, song.sections[0].energy):
            points, faults = catchy(lead_line(x.notes, lead), tune.beats, tune.bars, tune.bpm)
            kin = max((kinship(lead_line(x.notes, lead), other) for other in lines), default=0.0)
            pool.append((not x.ok, len(faults), -(points + 0.4 * x.rank - 2 * kin), len(pool), x, faults))
        best = min(pool)
        if not best[0] and not best[1]:
            break
        check()
    tune.notes = [[n.start, n.dur, n.pitch, n.program] for n in best[4].notes]
    tune.faults = best[5] + best[4].report.faults


def catchy(line: list[Note], beats: int, bars: int, bpm: float) -> tuple[float, list[str]]:
    """一條旋律好不好認。回傳（分數，毛病）。"""
    steps = [abs(b.pitch - a.pitch) for a, b in zip(line, line[1:])]
    moving = [x for x in steps if x]
    if len(line) < max(9, bars * 2) or not moving:
        return -9.0, ["音太少"] * 3  # 比別的毛病都嚴重
    step = sum(x <= 2 for x in moving) / len(moving)
    jump = sum(x > 7 for x in steps) / len(steps)
    same = 1 - len(moving) / len(steps)
    usual = sorted(n.dur for n in line)[len(line) // 2]
    long = sum(n.dur * 60 / bpm >= 0.7 and n.dur >= min(2, 1.5 * usual) for n in line) / len(line)
    rhythms = {tuple(sorted(round((n.start - k * beats) * 4) for n in line if k * beats <= n.start < (k + 1) * beats)) for k in range(bars)}
    kinds = len(rhythms) / bars
    wide = max(n.pitch for n in line) - min(n.pitch for n in line)
    hole = max([b.start - a.end for a, b in zip(line, line[1:])] + [line[0].start, bars * beats - line[-1].end])
    faults = [what for what, bad in (
        ("沒有長音", long < 0.08), ("大跳太多", jump > 0.1), ("一直跳", step < 0.5), ("每小節節奏都一樣", kinds < 0.4),
        ("節奏沒有回來", kinds > 0.95 and bars > 4), ("老是同一個音", same > 0.35), ("幾乎不動", wide < 5), ("中間空太久", hole > 1.5 * beats),
    ) if bad]
    return step - 2 * jump + min(0.3, long) * 2 - same - 0.8 * len(faults), faults
