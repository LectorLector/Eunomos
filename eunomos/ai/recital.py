"""鋼琴獨奏的計畫：一次只問語言模型一件小事，它不需要記得整首歌。

大調小調、快慢和兩隻手的手法由它挑，每一段的名字由它取。段落怎麼走是從所有走得通的順序裡抽的。
"""

from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Any, Callable

from .hands import HANDS, JOBS, SINGING
from .hum import Melody
from .idea import LanguageModel, _obj, _text
from .plan import ROOTS, SCALES, Section, Song
from .score import Note
from .sung import _join, _pieces

SHORT, LONG = 28, 76  # 這種寫法最短、最長幾小節
USUAL = (34, 40)
FAST = {"大步走": (112, 122), "奔跑": (122, 134), "飛": (134, 146)}
BLOCK = 4  # 旋律四小節一塊
MOST = 24
FULL = {"pentatonic": "major", "minor_pentatonic": "minor"}  # 五聲音階疊不出和弦，和弦借同一家的七個音


def sound(lm: LanguageModel, request: str, image: str, seed: int) -> dict[str, Any]:
    """調和速度。回傳的格式和平常的歌一樣，使用者填的欄位可以直接蓋上去。"""
    a = lm.ask(
        f"想要的歌：{request}\n這首鋼琴獨奏的畫面：{image}\n\nmode：大調明亮，小調緊張。\npace：畫面裡的東西動得多快。",
        _obj(mode={"type": "string", "enum": ["大調", "小調"]}, pace={"type": "string", "enum": list(FAST)}), seed)
    rnd = random.Random(seed)  # 直接問主音和數字，小模型每次都答同一個
    return {"bpm": rnd.randint(*FAST[a["pace"]]), "beats": 4, "root": rnd.choice(ROOTS), "mode": {"大調": "major", "小調": "harmonic_minor"}[a["mode"]],
            "palette": ["piano"], "adventurous": 4, "simple": False, "seconds": 0}


def _span(snd: dict[str, Any]) -> tuple[int, int]:
    if not snd.get("exact_length"):
        return USUAL
    want = min(LONG, max(SHORT, round(snd["seconds"] * snd["bpm"] / 240 * 0.95)))  # 中間會慢下來，要少寫一點
    return max(SHORT, want - 3), want + 3


def _sizes(job: str, high: int) -> tuple[int, ...]:
    return JOBS[job].bars + (JOBS[job].long if high > USUAL[1] + 3 else ())


def _paths(path: list[tuple[str, int]], low: int, high: int) -> list[list[tuple[str, int]]]:
    """從這裡走到收尾的每一種走法。"""
    jobs, bars = [j for j, _ in path], sum(n for _, n in path)
    if bars > high:
        return []
    if jobs[-1] == "收尾":
        return [path] if bars >= low and "慢下來唱" in jobs else []
    return [p for j in JOBS[jobs[-1]].then if jobs.count(j) < JOBS[j].most for n in _sizes(j, high) for p in _paths([*path, (j, n)], low, high)]


def arrange(
    lm: LanguageModel, direction: dict[str, Any], snd: dict[str, Any], seed: int, melody: Melody | None = None,
    says: Callable[[str], None] = lambda _t: None,
) -> tuple[Song, list[Note], dict[int, list[Note]]]:
    """回傳（計畫，使用者旋律的主題，{第幾段（0 起算）: 那一段要唱的句子}）。"""
    title, image, rnd = direction["title"].strip(), direction["image"], random.Random(seed)
    low, high = _span(snd)
    ways = [p for n in _sizes("開場", high) for p in _paths([("開場", n)], low, high)]
    orders = sorted({tuple(j for j, _ in p) for p in ways})  # 先抽順序，再抽長短；讓模型一步一步選，它每次都走同一條
    order = rnd.choice(orders)
    path = rnd.choice([p for p in ways if tuple(j for j, _ in p) == order])
    song = Song(title, image, float(snd["bpm"]), 4, snd["root"], FULL.get(snd["mode"], snd["mode"]), ["piano"], [], [], snd["adventurous"] / 10, [], 0.5)
    used: list[str] = []

    def pick(right: bool, sings: bool, job: str) -> str:
        pool = [k for k, h in HANDS.items() if h.right == right and job in h.jobs and bool(h.sings) == sings]
        fresh = [k for k in pool if k not in used[-2:] and used.count(k) < 2] or pool
        rnd.shuffle(fresh)
        if len(fresh) > 1:
            fresh = [lm.ask(
                f"畫面：{image}\n現在這一段：{job}，{JOBS[job].says}。\n前面用過的手法：{'、'.join(used) or '沒有'}\n\n"
                f"替{'右手' if right else '左手'}選一種手法：\n" + "\n".join(f"{k}：{HANDS[k].says}" for k in fresh),
                _obj(why=_text(30), pick={"type": "string", "enum": fresh}), seed + 100 + len(used))["pick"]]
        used.append(fresh[0])
        return fresh[0]

    for k, (job, bars) in enumerate(path, 1):
        says(f"正在安排第 {k} 段，共 {len(path)} 段")
        same = next((s for s in song.sections if s.job == job), None)
        if job == "收尾":
            right = left = ""
        elif same:  # 同一種段落第二次出現，手法不變，聽得出是接著上次
            right, left = same.right, same.left
        else:
            right, left = pick(True, job in ("主題", "慢下來唱", "高潮"), job), pick(False, job == "換個唱法", job)
        before = [s.name for s in song.sections]
        for again in range(3):  # 名字和前面一樣就再取一次
            name = lm.ask(
                f"歌名：{title}\n畫面：{image}\n前面的時刻：{'、'.join(before) or '這是第一個'}\n\n"
                f"現在是「{job}」，{JOBS[job].says}。替這一刻取名字，寫畫面裡發生的事，八個字以內，不要寫樂器或音樂術語。",
                _obj(name=_text(10)), seed + 200 + k + 100 * again)["name"].strip()
            name = re.split(r"[，。、；！？,.\s]", name)[0] or job
            if name not in before:
                break
        song.sections.append(Section(name, bars, JOBS[job].energy, ["piano"], "piano", JOBS[job].relation, "", job, 0,
                                     job, right, left, JOBS[job].speed))
    head, lines = share(song, melody) if melody else ([], {})
    song.check()
    return song, head, lines


def share(song: Song, melody: Melody) -> tuple[list[Note], dict[int, list[Note]]]:
    """使用者的旋律分給唱旋律的段落，照順序，一個音都不漏。最後唱的那一段放得下就加長。"""
    blocks: list[list[tuple[list[Note], int]]] = []
    for piece in _pieces(melody, BLOCK):
        if blocks and sum(b for _, b in blocks[-1]) + piece[1] <= BLOCK:
            blocks[-1].append(piece)
        else:
            blocks.append([piece])
    tunes = [_join(b, melody.beats)[0] for b in blocks]
    lines: dict[int, list[Note]] = {}
    left = tunes[1:]
    homes = [i for i, s in enumerate(song.sections) if s.job in SINGING[1:]]
    if not left:
        return tunes[0], {}
    room = {i: song.sections[i].bars // BLOCK for i in homes}
    for i in [homes[-1], *homes[:-1]]:  # 句子比位置多：先加長最後那一段，再加長前面的
        while sum(room.values()) < len(left) and room[i] < MOST // BLOCK:
            room[i] += 1
    for i in homes:
        mine, left = left[: room[i]], left[room[i]:]
        if mine:
            lines[i] = [replace(n, start=n.start + k * BLOCK * 4) for k, t in enumerate(mine) for n in t]
            song.sections[i].bars = max(song.sections[i].bars, len(mine) * BLOCK)
    if left:  # 真的很長：後面每二十四小節多一段
        at = homes[-1]
        while left:
            mine, left = left[: MOST // BLOCK], left[MOST // BLOCK:]
            at += 1
            old = song.sections[at - 1]
            song.sections.insert(at, replace(old, name=f"{song.sections[homes[-1]].name}，接著", players=list(old.players), bars=len(mine) * BLOCK))
            lines[at] = [replace(n, start=n.start + k * BLOCK * 4) for k, t in enumerate(mine) for n in t]
    return tunes[0], lines


def degrees(song: Song) -> tuple[int, tuple[int, ...]]:
    """（主音，七個音離主音幾個半音）。"""
    return ROOTS.index(song.root), SCALES[FULL.get(song.mode, song.mode)]
