"""段落：把選好的旋律排成一整首。

語言模型一次決定一段的一件事（做什麼、多強、誰唱、誰一起、多長、高度）；程式只留下這時候說得通的選項，不替它選。
"""

from __future__ import annotations

import re

from .instruments import INSTRUMENTS
from .plan import Section, Song
from .tunes import SING, Decider, Tune

JOBS = {"主題第一次完整出現": "theme", "先聽到一點點主題": "fragment", "把主題往前推、變樣子": "develop", "完全不同的新東西": "contrast", "主題回來": "return"}
NAMES = {"theme": "主題", "fragment": "一點點主題", "develop": "往前推", "contrast": "新的東西", "return": "主題回來"}
POWER = {"幾乎沒有聲音": 1, "安靜": 2, "普通": 3, "強": 4, "整首最強": 5}
MORE = ["electric_bass", "double_bass", "cello", "strings", "drums", "piano", "electric_piano", "clean_guitar", "nylon_guitar", "vibraphone",
        "marimba", "warm_pad", "harp", "horn", "trombone", "timpani", "organ"]
SIZE = {1: 2, 2: 2, 3: 3, 4: 4, 5: 9}  # 強度 → 幾件樂器一起
USUAL = 100  # 沒說長度時大約幾秒，先聽得完整就好
ALONE = 14  # 最後只剩一件樂器時，大約幾秒
DIGITS = {"半": 0.5, "一": 1.0, "兩": 2.0, "二": 2.0, "三": 3.0, "四": 4.0, "五": 5.0}


def seconds(d: Decider) -> int:
    """使用者想要多長。"""
    if d.wish.seconds:
        return d.wish.seconds
    m = re.search(r"([\d.]+|[一兩二三四五半])\s*分鐘(半)?", "，".join(x for v in d.page.values() for x in v))
    return round(60 * ((DIGITS.get(m[1]) or float(m[1])) + (0.5 if m[2] else 0))) if m else USUAL


def _band(d: Decider, tune: Tune, base: str) -> list[str]:
    """整首有哪些樂器：旋律裡的人、他點名的，再一件一件加。"""
    w = d.wish
    band = list(dict.fromkeys([tune.lead, *([tune.back] if tune.back else []), *w.players]))
    for group in d.needed:
        able = {INSTRUMENTS[k].name: k for k in group if k not in d.banned}
        if able and not set(group) & set(band) and not w.only:
            band.append(able[d.pick("這一類裡用哪一件最合適？", able, base)])
    while len(band) < 5 and not w.only:
        left = {INSTRUMENTS[k].name: k for k in MORE if k not in band and k not in d.banned}
        if not left:
            break
        enough = len(band) >= 3
        got = d.pick(f"現在有{'、'.join(INSTRUMENTS[k].name for k in band)}。" + ("再加哪一件？夠了就選「夠了」。" if enough else "再加哪一件最合適？"),
                     [*left, *(["夠了"] if enough else [])], base)
        if got == "夠了":
            break
        band.append(left[got])
    return band


def arrange(d: Decider, tune: Tune, title: str) -> Song:
    """選好的旋律 → 整首的段落。"""
    base = f"曲子用這句話的旋律當主題：「{tune.source}」\n"
    band = _band(d, tune, base)
    bar = 60 / tune.bpm * tune.beats
    curve = d.wish.curve  # 使用者自己畫的起伏：（強度, 長短的比重）
    left = max(16, round(seconds(d) / bar))
    count = len(curve) or min(7, max(4, round(left / 9)))
    told = d.page["起伏"]
    flat = any(re.search("沒有變化|不要有.*起伏|一直很小聲|不要.*起伏", x) for x in told)
    alone = not curve and any(re.search("(最後|結尾).*只剩", x) for x in told)
    bang = any(re.search("(最後|結尾).*(撞|突然|用力|大聲|最強|衝|爆)", x) for x in told)
    singers = [k for k in band if k in SING] or [tune.lead]
    first = "主題第一次完整出現"
    song = Song(title, tune.source, float(tune.bpm), tune.beats, tune.root, tune.mode, band, [], [], 0.45, [], 0.6)
    if d.wish.complexity is not None:
        song.complexity = d.wish.complexity / 10
    if d.wish.bold is not None:
        song.adventurous = d.wish.bold / 10
    jobs_done: list[str] = []
    for i in range(count):
        last = i == count - 1
        done = "\n".join(f"第 {j + 1} 段：{jobs_done[j]}，強度 {s.energy}，{INSTRUMENTS[s.lead].name}唱" for j, s in enumerate(song.sections))
        note = base + f"整首 {count} 段，從頭到尾排下來。\n{done}\n現在決定第 {i + 1} 段{'（最後一段）' if last else ''}。\n"
        job = d.pick("這一段要做什麼？", _jobs(jobs_done, i, count), note)
        if d.wish.turn == i + 1 and first in jobs_done:
            job = "完全不同的新東西"
        note += f"這一段：{job}\n"
        if curve:
            energy = curve[i][0]
        elif last and alone:
            energy = 2
        elif last and bang:
            energy = 5
        else:
            energy = POWER[d.pick("這一段多強？" + (f"他說過起伏是：{'；'.join(told)}。" if told else ""),
                                  _powers([s.energy for s in song.sections], i, count, job == first, flat), note)]
        lead = tune.lead
        if job != first and len(singers) > 1 and not (last and alone):
            names = {INSTRUMENTS[k].name: k for k in singers}
            lead = names[d.pick("這一段誰唱旋律？", names, note + f"強度 {energy}（1 到 5）\n")]
        who = [lead]
        size = 1 if last and alone else min(len(band), SIZE[energy])
        while len(who) < size:
            names = {INSTRUMENTS[k].name: k for k in band if k not in who and not (size == 2 and k == "drums")}
            if not names:
                break
            who.append(names[d.pick(f"這一段{'、'.join(INSTRUMENTS[k].name for k in who)}已經在了，還有誰一起？", names, note + f"強度 {energy}（1 到 5）\n")])
        if curve:
            bars = max(4, min(16, round(max(16, seconds(d) / bar) * curve[i][1] / sum(x for _, x in curve))))
        elif last:
            bars = max(4, min(max(4, round(ALONE / bar)) if alone or bang else 16, left))
        else:
            share = left / (count - i)
            sizes = sorted({max(4, min(16, round(share * f / 2) * 2)) for f in (0.6, 0.8, 1, 1.25, 1.5)})
            if job == first:
                sizes = [x for x in sizes if x >= 8] or [8]
            bars = int(d.pick("這一段多長？", [f"{x} 小節" for x in sizes], note + f"還剩 {left} 小節要分給 {count - i} 段。\n").split()[0])
        move = 0
        if not last and job != first and JOBS[job] != "fragment":
            how = d.pick("這一段的高度？", ["跟前面一樣高", "移高一點", "移低一點"], note)
            move = 0 if how.startswith("跟") else d.rng.choice((2, 3, 5)) * (1 if "高" in how else -1)
        name = "開頭" if i == 0 else "結尾" if last else NAMES[JOBS[job]]
        song.sections.append(Section(_fresh(name, song), bars, energy, who, lead, JOBS[job], "", "", move))
        jobs_done.append(job)
        left = max(4, left - bars)
    song.check()
    return song


def _fresh(name: str, song: Song) -> str:
    """段落名稱不重複，指令和說話才指得到。"""
    used = {s.name for s in song.sections}
    return name if name not in used else next(f"{name}{n}" for n in range(2, 20) if f"{name}{n}" not in used)


def _jobs(had: list[str], i: int, count: int) -> list[str]:
    """第 i 段說得通的任務。"""
    first, back, bit = "主題第一次完整出現", "主題回來", "先聽到一點點主題"
    if first not in had:
        return [first] if i else [first, bit]
    jobs = [x for x in JOBS if x != first and x != had[-1] and not (x == back and had[-1] == first) and not (x == "完全不同的新東西" and x in had)]
    if i == count - 1:
        return [back] if back not in had else [x for x in jobs if x in (back, bit)] or [bit]
    return jobs


def _powers(had: list[int], i: int, count: int, theme: bool, flat: bool) -> list[str]:
    """第 i 段說得通的強度：最強只有一次、在後半；主題不能幾乎沒聲音；兩段連在一起要有差別。"""
    if not flat and i == count - 2 and 5 not in had:
        return ["整首最強"]
    last = i == count - 1
    ps = [p for p, v in POWER.items()
          if not (v == 5 and (flat or i < count // 2 or last or 5 in had)) and not (v == 1 and theme) and not (flat and v > 3)]
    return [p for p in ps if flat or not had or POWER[p] != had[-1]] or ps
