"""語言模型的工作：把使用者的話變成這首歌自己的想法，再變成計畫。

模型很小，所以每次只問一件小事，答案的形狀由 JSON schema 固定，程式再補齊和檢查。
它不寫音符，也不從現成的曲式或和弦進行裡挑。
"""

from __future__ import annotations

import json
import random
import urllib.request
from typing import Any

from .instruments import INSTRUMENTS
from .plan import RELATIONS, ROOTS, SCALES, PlanError, Section, Song
from .traditional import traditional
from .wish import PACES

RICH = 0.75  # 平常的豐富程度；使用者可以用 song set complexity 或畫面上的滑桿改
COMPOSER = (
    "你是 Eunomos，一位作曲家。你替每一首歌找它自己的樣子，不重複別人用過的套路。"
    "具體、簡短、用繁體中文。只回答 JSON。"
)
MODE_NOTES = (
    "major 明亮；minor 憂傷；dorian 憂傷但帶光；phrygian 暗、緊；lydian 漂浮、夢幻；"
    "mixolydian 樸素、帶土味；harmonic_minor 戲劇、異域；pentatonic 空靈、東方；minor_pentatonic 蒼涼、藍調"
)


class LanguageModelError(RuntimeError):
    """語言模型沒有回應，或回答不能用。"""


class LanguageModel:
    def __init__(self, url: str, timeout: float = 180.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def ask(self, question: str, schema: dict[str, Any], seed: int, temperature: float = 0.9, system: str = COMPOSER) -> dict[str, Any]:
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "temperature": temperature, "top_p": 0.95, "seed": seed, "max_tokens": 1500,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
        }
        req = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return traditional(json.loads(json.load(r)["choices"][0]["message"]["content"]), keep=question)
        except (OSError, KeyError, IndexError, ValueError) as exc:
            raise LanguageModelError(f"語言模型沒有正確回應：{exc}") from exc


def _obj(**props: Any) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _text(limit: int) -> dict[str, Any]:
    return {"type": "string", "minLength": 2, "maxLength": limit}


def directions(lm: LanguageModel, request: str, seed: int, used: list[str] | None = None) -> list[dict[str, Any]]:
    """三個彼此不同的方向。used：以前做過的歌的畫面，請模型避開。"""
    avoid = "以前已經用過這些畫面，不要再用：" + "；".join(used[-8:]) + "。\n" if used else ""
    q = (
        f"有人想要一首純音樂：「{request}」\n{avoid}"
        "想三個完全不同的方向。每個方向：\n"
        "title：歌名，六個字以內。\n"
        "image：一個具體的畫面，有地點、有東西在動，不要抽象形容詞，也不要出現樂器、鼓、速度和調；使用者指定了樂器，就寫進 arc，不要寫進 image。\n"
        "arc：音樂從頭到尾怎麼走，用聽得到的事來說，例如音變密、變低、只剩一件樂器、換了調；要有一個轉折。"
        "音樂要一直往前走，聽的人可以跟著打拍子，也要有一段記得住的旋律；轉折用換調、換人唱、換節奏來做，不要靠停下來或留白。\n"
        "refusals：三個刻意不照慣例的決定，每一個都要做得到："
        "只能說哪一段由哪件樂器唱旋律、哪一段誰不出聲、哪一段換調或換調式、哪一段突然變安靜或全部進來、最後剩下誰。\n"
        "整首歌只有樂器演奏的音符，沒有人聲、環境音和音效，所以 arc 和 refusals 不要寫海浪聲、口哨、呼吸聲這種東西。"
    )
    item = _obj(title=_text(12), image=_text(60), arc=_text(80),
                refusals={"type": "array", "items": _text(40), "minItems": 3, "maxItems": 3})
    return lm.ask(q, _obj(directions={"type": "array", "items": item, "minItems": 3, "maxItems": 3}), seed, 1.0)["directions"]


def own_direction(lm: LanguageModel, picture: str, seed: int) -> dict[str, Any]:
    """使用者自己的畫面，一個字都不改；只替它取名字，想音樂怎麼走。"""
    q = (
        f"有人想把這個畫面寫成一首純音樂：「{picture}」\n"
        "title：從他的畫面裡找一個歌名，六個字以內。\n"
        "arc：音樂從頭到尾怎麼走，用聽得到的事來說，例如音變密、變低、只剩一件樂器、換了調；要有一個轉折。\n"
        "refusals：三個刻意不照慣例的決定，要從這個畫面來，而且做得到："
        "只能說哪一段由哪件樂器唱旋律、哪一段誰不出聲、哪一段換調或換調式、哪一段突然變安靜或全部進來、最後剩下誰。\n"
        "整首歌只有樂器演奏的音符，沒有人聲、環境音和音效。"
    )
    d = lm.ask(q, _obj(title=_text(12), arc=_text(80),
                       refusals={"type": "array", "items": _text(40), "minItems": 3, "maxItems": 3}), seed, 1.0)
    return {**d, "image": picture}


def wonder(lm: LanguageModel, picture: str, seed: int) -> dict[str, Any]:
    """「帶我做」時的追問：幫使用者把自己的畫面看得更清楚。順便猜哪些樂器適合。"""
    q = (
        f"有人閉上眼睛，看見這個地方：「{picture}」\n你想幫他看得更清楚，讓他寫出只有他寫得出來的音樂。\n"
        "question：問他一個問題。只問他寫到的東西，答案只有他知道，例如那個人在等誰、門後面有什麼、最後一次來是什麼時候。"
        "不要問音樂，不要問他的心情，不要替他回答，二十五個字以內。\n"
        "voices：五件樂器，誰最適合替這個地方唱歌。五件聽起來要差很多。可以用："
        + "、".join(f"{i.key}＝{i.name}" for i in INSTRUMENTS.values() if i.key not in ("drums", "timpani"))
    )
    singers = [k for k in INSTRUMENTS if k not in ("drums", "timpani")]
    return lm.ask(q, _obj(question=_text(40), voices={
        "type": "array", "items": {"type": "string", "enum": singers}, "minItems": 5, "maxItems": 5}), seed, 1.0)


def sound(lm: LanguageModel, request: str, direction: dict[str, Any], seed: int) -> dict[str, Any]:
    """速度、拍號、調性與樂器。"""
    names = "、".join(f"{i.key}＝{i.name}" for i in INSTRUMENTS.values())
    q = (
        f"有人想要：「{request}」\n這首歌的畫面：{direction['image']}\n情緒：{direction['arc']}\n"
        f"刻意的決定：{'；'.join(direction['refusals'])}\n\n替它選聲音。\n"
        f"pace：{'；'.join(f'{k}＝{v[2]}' for k, v in PACES.items())}。看畫面裡的東西動得多快、人的心跳多快來選。多數的歌是 walking 或 moving；安靜或寂寞不等於慢，只有畫面真的停住才選 still。beats：一小節幾拍（3 搖曳、4 平穩、5 和 7 不安定、6 流動）。\n"
        f"mode：{MODE_NOTES}。\n"
        f"palette：五到六件樂器，最重要的寫在前面；最少要有兩件能唱旋律、一件能彈和弦、一件能撐住低音。可以用的樂器：{names}。"
        "選真的適合這個畫面的，不要每次都是鋼琴加弦樂。使用者指定的樂器一定要放進去。\n"
        "adventurous：0 到 10，和聲與旋律要多大膽。\n"
        "simple：使用者有沒有明說要簡單、極簡，或給初學者彈。安靜、溫柔、不悲傷都不算簡單。\n"
        "seconds：全曲大約幾秒，沒說就 120 到 200。"
    )
    snd = lm.ask(q, _obj(
        pace={"type": "string", "enum": list(PACES)},
        beats={"type": "integer", "enum": [3, 4, 5, 6, 7]},
        root={"type": "string", "enum": list(ROOTS)}, mode={"type": "string", "enum": list(SCALES)},
        palette={"type": "array", "items": {"type": "string", "enum": list(INSTRUMENTS)}, "minItems": 5, "maxItems": 6},
        adventurous={"type": "integer", "minimum": 0, "maximum": 10},
        simple={"type": "boolean"},
        seconds={"type": "integer", "minimum": 45, "maximum": 300},
    ), seed)
    low, high, _ = PACES[snd.pop("pace")]  # 直接問數字，小模型幾乎每次都答 58
    snd["bpm"] = random.Random(seed).randint(low, high)
    if snd["simple"]:
        snd["palette"] = snd["palette"][:3]
    return snd


def _bars(snd: dict[str, Any]) -> int:
    return max(12, round(snd["seconds"] * snd["bpm"] / 60 / snd["beats"]))


def form(lm: LanguageModel, direction: dict[str, Any], snd: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """段落：從這首歌的情緒長出來，不是主歌副歌的公式。"""
    total = _bars(snd)
    curve, turn = snd.get("curve") or [], snd.get("turn") or 0
    names = "、".join(f"{k}＝{INSTRUMENTS[k].name}" for k in snd["palette"])
    tonal = [k for k in snd["palette"] if k not in ("drums", "timpani")] or ["piano"]
    q = (
        f"畫面：{direction['image']}\n情緒：{direction['arc']}\n刻意的決定：{'；'.join(direction['refusals'])}\n"
        f"樂器：{names}\n全曲大約 {total} 小節。\n\n"
        + (f"起伏已經決定好了，剛好 {len(curve)} 段，每一段的強度依序是 {'、'.join(str(e) for e, _ in curve)}（1 幾乎靜止，5 全開）。"
           if curve else "照著情緒寫段落表，四到七段。")
        + (f"第 {turn} 段會發生一件沒想到的事，和前後完全不同。" if turn else "")
        + "把上面三個刻意的決定都放進去。每一段：\n"
        "name：這一段在畫面裡是什麼時刻，八個字以內，不要寫音名、樂器或音樂術語。\nfeeling：這一段聽起來怎樣，一句話，只說樂器和音符。\n"
        "bars：幾小節（2 到 16），長短要不一樣。\nenergy：1 幾乎靜止，5 全開；要有起伏，最高點只有一次。\n"
        "players：這一段有誰在演奏。平常兩到四件，最高點全部上場，最多只有一段可以獨奏。\nlead：誰唱旋律。\n"
        "relation：theme 主題第一次完整出現（只能一段）；fragment 只有主題的碎片；develop 主題變形、推進；"
        "contrast 完全不同的新東西；return 主題回來，但換了人唱或換了心情。\n"
        "mode：這一段的調式，可以和整首不同。\n"
        "move：這一段整個移高或移低幾個半音，0 是不轉調。至少有一段要轉，讓耳朵覺得到了別的地方；最後一段要回到 0。"
    )
    item = _obj(
        name=_text(16), feeling=_text(50), bars={"type": "integer", "minimum": 2, "maximum": 16},
        energy={"type": "integer", "minimum": 1, "maximum": 5},
        players={"type": "array", "items": {"type": "string", "enum": snd["palette"]}, "minItems": 1, "maxItems": len(snd["palette"])},
        lead={"type": "string", "enum": tonal}, relation={"type": "string", "enum": list(RELATIONS)},
        mode={"type": "string", "enum": list(SCALES)},
        move={"type": "integer", "enum": [-5, -4, -3, -2, 0, 2, 3, 4, 5]},
    )
    low, high = (len(curve), len(curve)) if curve else (4, 7)
    return lm.ask(q, _obj(sections={"type": "array", "items": item, "minItems": low, "maxItems": high}), seed)["sections"]


def make_song(direction: dict[str, Any], snd: dict[str, Any], sections: list[dict[str, Any]]) -> Song:
    """把模型的回答補齊成能執行的計畫。只修矛盾的地方，不改它的選擇。"""
    palette = list(dict.fromkeys(snd["palette"]))
    if all(k == "drums" for k in palette):
        palette.insert(0, "piano")
    song = Song(
        title=direction["title"].strip(), image=direction["image"], bpm=float(snd["bpm"]), beats=int(snd["beats"]),
        root=snd["root"], mode=snd["mode"], palette=palette, refusals=list(direction["refusals"]),
        adventurous=snd["adventurous"] / 10, complexity=snd.get("complexity", RICH if not snd["simple"] else 0.3),
    )
    for d in sections:
        players = list(dict.fromkeys(k for k in d["players"] if k in palette))
        lead = d["lead"] if d["lead"] in palette else next(k for k in palette if k != "drums")
        if lead not in players:
            players.insert(0, lead)
        song.sections.append(Section(d["name"], int(d["bars"]), int(d["energy"]), players, lead, d["relation"],
                                     "" if d["mode"] == song.mode else d["mode"], d["feeling"], int(d["move"])))
    song.sections[-1].move = 0
    if snd.get("curve"):
        _draw(song.sections, snd["curve"], _bars(snd))
    elif song.complexity >= 0.5 or snd.get("exact_length"):
        _stretch(song.sections, _bars(snd), bool(snd.get("exact_length")))
    if snd.get("turn"):
        _turn(song.sections, min(snd["turn"], len(song.sections)) - 1, song.bars)
    if song.complexity >= 0.5:
        _enough_players(song)
        if not snd.get("curve"):
            _quiet_is_short(song)
    _one_theme(song.sections)
    if snd.get("lead") in palette:
        theme = next(s for s in song.sections if s.relation == "theme")
        theme.lead = snd["lead"]
        if theme.lead not in theme.players:
            theme.players.insert(0, theme.lead)
    song.check()
    return song


def _draw(sections: list[Section], curve: list[tuple[int, float]], bars: int) -> None:
    """起伏是使用者畫的：強度和每一段的長短照他的線。"""
    whole = sum(size for _, size in curve)
    for s, (energy, size) in zip(sections, curve):
        s.energy, s.bars = energy, min(24, max(2, round(bars * size / whole)))


def _turn(sections: list[Section], at: int, seed: int) -> None:
    """使用者說「這裡發生了一件沒想到的事」：那一段是全新的東西，而且到了別的調。"""
    s = sections[at]
    s.relation = "contrast"
    if s.move == 0 and at < len(sections) - 1:
        s.move = random.Random(seed).choice((-4, -3, 3, 4))


def _stretch(sections: list[Section], bars: int, exact: bool = False) -> None:
    """小模型寫的起伏常常太平、太短。形狀照它的，只把最高點撐到 4 以上，長度拉到差不多。

    exact：長度是使用者指定的，太長也要縮回去。"""
    low, top = min(s.energy for s in sections), max(s.energy for s in sections)
    if top == low:
        sections[len(sections) * 2 // 3].energy = max(4, top)
    elif top < 4:
        for s in sections:
            s.energy = low + -(-(s.energy - low) * (4 - low) // (top - low))
    size = bars / sum(s.bars for s in sections)
    if size > 1.2 or exact:
        for s in sections:
            s.bars = max(2, min(24 if exact else 16, round(s.bars * size)))


PLAYERS = {1: 2, 2: 3, 3: 3, 4: 4, 5: 6}  # 段落強度 → 平常最少幾件樂器一起演奏


def _enough_players(song: Song) -> None:
    """小模型常常每段只派一兩件樂器，聽起來很空。補上最少出場的人；第一個獨奏段留著。"""
    seen = {k: sum(k in s.players for s in song.sections) for k in song.palette}
    solo = next((s for s in song.sections if len(s.players) == 1 and s.energy <= 2), None)
    for s in song.sections:
        if s is solo:
            continue
        chords = any(INSTRUMENTS[k].poly > 1 for k in s.players)
        bench = sorted((k for k in song.palette if k not in s.players and k != "drums"),
                       key=lambda k: (not chords and INSTRUMENTS[k].poly == 1, seen[k]))
        for k in bench[: max(0, PLAYERS[s.energy] - len(s.players))]:
            s.players.append(k)
            seen[k] += 1


QUIET = {1: 20, 2: 32}  # 安靜的段落最長幾秒，太長會像音樂停住了


def _quiet_is_short(song: Song) -> None:
    """安靜的段落縮短，省下來的小節分給往前走的段落。"""
    bar, spare = 60 / song.bpm * song.beats, 0
    for s in song.sections:
        most = max(3, round(QUIET.get(s.energy, 999) / bar))
        if len(s.players) == 1:
            most = max(3, min(most, round(16 / bar)))
        if s.bars > most and s.relation != "theme":
            spare, s.bars = spare + s.bars - most, most
    busy = sorted((s for s in song.sections if s.energy >= 3), key=lambda s: s.bars)
    for s in busy:
        more = min(16 - s.bars, max(1, spare // len(busy)), spare)
        if more > 0:
            s.bars, spare = s.bars + more, spare - more


def _one_theme(sections: list[Section]) -> None:
    """主題要剛好出現一次「第一次」，而且夠長，讓人記得住。"""
    if not sections:
        raise PlanError("沒有段落")
    themes = [i for i, s in enumerate(sections) if s.relation == "theme"]
    if not themes:
        early = sections[: max(1, len(sections) // 2 + 1)]
        i = max(range(len(early)), key=lambda k: early[k].bars)
        sections[i].relation = "theme"
        themes = [i]
    for i in themes[1:]:
        sections[i].relation = "return"
    first = themes[0]
    sections[first].bars = max(6, sections[first].bars)
    for s in sections[:first]:
        if s.relation == "return":
            s.relation = "fragment"
