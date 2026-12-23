"""聊想法：先聽使用者說，再一次問一件事，把他的原話排成一頁。

語言模型決定每一句話在講什麼、接下來問哪一件事、怎麼問。程式只記原話、擋掉不能問出口的問題、數題數。
那一頁是整首歌的根據，後面每一步都從它讀，所以裡面只放使用者說過的字，不讓模型改寫。
"""

from __future__ import annotations

import difflib
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .idea import LanguageModel, _obj
from .instruments import INSTRUMENTS

ASKER = (
    "你是幫人做曲子的製作人，做的是沒有人唱的純音樂，正在弄清楚他要什麼。你用台灣人平常講話的繁體中文，句子短、直接、具體，一次只問一件事。"
    "怎麼做是你的事，不丟給他。他講到心情，就當成對曲子的描述；不打聽私事，不安慰，不評論，不用比喻。"
)
SLOTS = {
    "題材": "曲子在描述什麼人、地方、東西或事件。例：下雨的車站、想寫我弟、一首關於追逐的歌",
    "用途": "曲子要放在什麼場合、給誰聽、要多長。例：婚禮進場用、上班時放的、遊戲的選單畫面、三分鐘左右",
    "氣氛": "整體聽起來的性質或情緒。例：冷、空曠、緊張、有點害怕、很溫暖",
    "起伏": "從開頭到結尾怎麼變化、哪裡最強、怎麼結束。例：一開始很安靜，中間變大，最後突然停",
    "聲音": "樂器、音色、有幾種聲音，或像哪一首曲子。例：吉他就好、聲音要悶一點",
    "速度": "快慢、拍子、節奏的樣子。例：慢一點、三拍子、節奏要很規律",
    "不要": "不要出現什麼。例：不要太吵、別放鼓",
}
KINDS = {
    **SLOTS, "不知道": "他說不出來。例：不知道、沒想過", "叫你決定": "他不想再聊，或說他講完了。例：你決定、其他隨便你、我剛才都說了",
    "客套": "沒有內容。例：好、謝謝、嗯",
}
MOST = 6  # 最多問幾題
LOST = re.compile(r"不知道|不曉得|不確定|沒想過|說不|想不|不清楚|沒有想法|都可以|隨便")
YOURS = re.compile(r"決定|交給你|看你|別問|不要.*問|講完|說完|講過|說過|都(講|說)了|隨便")
PLAYS = re.compile("|".join(sorted({i.name for i in INSTRUMENTS.values()} | {"吉他", "銅管", "木管", "弦樂", "鼓", "貝斯", "合唱", "人聲", "合成器"}, key=len, reverse=True)))
JARGON = re.compile(r"調性|大調|小調|和弦|和聲|拍號|音階|編曲|動機|曲式|轉調|樂段|副歌|歌詞")
HOW = re.compile(r"如何|該怎|應該|設計|安排|呈現|層次|描繪|表現|強化|律動|唱|嗎？|是否|是不是")  # 把做法丟給他，或只能答是不是
ABOUT = {  # 問題裡要聽得出在問哪一格
    "題材": "寫|關於|講|主題|描述|故事", "用途": "用|哪裡|場合|誰聽|給誰|多長|多久|放在", "氣氛": "氣氛|感覺|情緒|聽起來|心情",
    "起伏": "開頭|一開始|結尾|結束|最後|中間|變|高潮|從頭", "聲音": "樂器|聲音|音色", "速度": "快|慢|拍|節奏|速度",
    "不要": "不要|不想|不能|避開|討厭",
}


def bare(text: str) -> str:
    return re.sub(r"[\s，。、；！？,.!?「」『』：:…~～]", "", text)


def pieces(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"[，。；!！?？\n]+", text) if len(bare(p)) > 1 or len(bare(text)) == 1]


@dataclass
class Talk:
    """聊到哪裡了。可以整個存成 JSON，關掉程式再打開也接得下去。"""

    page: dict[str, list[str]] = field(default_factory=lambda: {k: [] for k in SLOTS})
    log: list[list[str]] = field(default_factory=list)  # [誰, 說了什麼]，誰是「他」或「你」
    now: str = ""  # 剛才問的是哪一格
    tried: dict[str, int] = field(default_factory=lambda: {k: 0 for k in SLOTS})
    mood: str = "回答"
    over: bool = False  # 聊完了；之後他再說的話照樣收進那一頁，但是不再問

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def told(self) -> str:
        return "\n".join(f"{who}：{text}" for who, text in self.log)

    def sheet(self) -> str:
        return "\n".join(f"{k}：{'；'.join(v)}" for k, v in self.page.items() if v)

    def said(self) -> str:
        """他要的，不含「不要」那一格。"""
        return "，".join(x for k, v in self.page.items() if k != "不要" for x in v)

    def write(self, slot: str, text: str) -> None:
        """使用者自己改那一頁的一格。"""
        self.page[slot] = [x.strip() for x in re.split(r"[；;\n]+", text) if x.strip()]

    # ───────────── 聽 ─────────────
    def hear(self, lm: LanguageModel, said: str) -> None:
        """一句一句問模型這是在說什麼；放進那一格的只有原話。"""
        before = self.told()
        self.log.append(["他", said])
        kinds: list[str] = []
        fresh: set[str] = set()
        for x in pieces(said):
            k = self._kind(lm, before, said, x)
            kinds.append(k)
            if k not in SLOTS:
                continue
            if k in fresh:
                self.page[k][-1] += "，" + x
            else:
                self.page[k].append(x)
                fresh.add(k)
        lost = bool(kinds) and "不知道" in kinds and not any(k in SLOTS for k in kinds)
        self.mood = "夠了" if "叫你決定" in kinds else "說不出來" if lost else "回答"

    def _kind(self, lm: LanguageModel, before: str, said: str, x: str) -> str:
        hint = f"\n\n你剛才問的是「{self.now}」，他多半是在回答這個；明顯在說別的，才選別的。" if self.now else ""
        k = lm.ask(
            (f"{before}\n" if before else "") + f"他剛剛說：「{said}」\n\n只看這一句：「{x}」\n它是在說什麼？\n"
            + "\n".join(f"{a}：{b}" for a, b in KINDS.items()) + hint,
            _obj(kind={"type": "string", "enum": list(KINDS)}), 1, 0.0, ASKER)["kind"]
        # 小模型常弄錯、但是看字就知道的幾種
        if re.match(r"(也|絕對|千萬)?(不要|別|不想要|不能有)", x) and (PLAYS.search(x) or not (k == self.now and k in SLOTS)):  # 問快慢時說「不要太快」，就是在回答快慢
            k = "不要"
        if PLAYS.search(x) and k not in ("不要", "叫你決定", "起伏"):
            k = "聲音"
        if re.search(r"\d+ ?/ ?\d+|\d+ ?拍|bpm", x, re.I) and k != "不要":
            k = "速度"
        if k == "速度" and re.search(r"開始|開頭|最後|結尾", x) and not re.search(r"快|慢|拍|速|\d", x):
            k = "起伏"
        if k == "客套" and not self.now and len(bare(x)) > 3:  # 第一句話裡有內容的，一個字都不能丟
            k = "題材"
        if k == "不知道" and not LOST.search(x) or k == "叫你決定" and not YOURS.search(x) or k == "客套" and len(bare(x)) > 3:
            k = self.now or "題材"  # 不能因為分不清楚就把他的話丟掉
        return "不知道" if len(bare(x)) < 9 and LOST.search(x) and not (k == "叫你決定" and YOURS.search(x)) else k

    # ───────────── 問 ─────────────
    def ask(self, lm: LanguageModel, seed: int, known: frozenset[str] = frozenset()) -> str:
        """下一個問題；空字串＝聊夠了。known：他在「選項」裡已經決定的，不用再問。"""
        rng = random.Random(seed)
        asked = [text for who, text in self.log if who == "你"]
        left = [k for k in SLOTS if not self.page[k] and self.tried[k] < 2 and k not in known]
        if self.mood == "說不出來" and self.now in left:  # 答不出來就不再問，留給作曲的人決定
            self.tried[self.now] = 2
            left.remove(self.now)
        rest = [x for x in left if x != self.now]
        if self.now in left and self.log and self.log[-1][0] == "他":  # 剛問過的那一格他沒答：先問別的，不要馬上再問一次
            left = rest
        if self.over or self.mood == "夠了" or len(asked) >= MOST or not left or sum(map(bool, self.page.values())) >= len(SLOTS) - 1:
            self.over = True
            return ""
        k = left[0]
        if len(left) > 1:
            k = lm.ask(
                f"{self.told()}\n\n這些你都還不知道：\n" + "\n".join(f"{x}：{SLOTS[x].split('。例')[0]}" for x in left)
                + "\n\n要做這首曲子，接下來先確認哪一個最有用？", _obj(next={"type": "string", "enum": left}), rng.randrange(2**30), 0.2, ASKER)["next"]
        q = self._question(lm, k, asked, rng)
        self.now = k
        self.tried[k] += 1
        self.log.append(["你", q])
        return q

    def _question(self, lm: LanguageModel, k: str, asked: list[str], rng: random.Random) -> str:
        want = SLOTS[k].split("。例")[0]
        his = " ".join(text for who, text in self.log if who == "他")

        def near(q: str) -> float:
            return max((difflib.SequenceMatcher(None, bare(q), bare(b)).ratio() for b in asked), default=0.0)

        def fits(q: str) -> bool:
            return (q.count("？") == 1 and q.endswith("？") and "還是" not in q and not HOW.search(q) and bool(re.search(ABOUT[k], q))
                    and near(q) <= 0.6 and not (JARGON.search(q) and not JARGON.search(his)))

        every: list[str] = []
        good: list[str] = []
        for _ in range(3):  # 四句都不能用就再想一次
            got = lm.ask(
                f"{self.told()}\n\n你現在只要問清楚一件事：這首曲子的「{k}」，也就是{want}。\n"
                "想四個不同的問法，每一句都直接問這件事，讓人一聽就知道你在問曲子的哪一部分。二十個字以內，不懂音樂的人也馬上答得出來，用「？」結尾。"
                "不要加他沒說過的東西，不要問做法，不要用「嗎」，不要給答案、例子或選項。",
                _obj(questions={"type": "array", "items": {"type": "string", "minLength": 3, "maxLength": 30}, "minItems": 4, "maxItems": 4}),
                rng.randrange(2**30), 0.8, ASKER)["questions"]
            got = [re.sub("[？?]+$", "", q.strip()) + "？" for q in got]
            every += got
            good = list(dict.fromkeys(q for q in got if fits(q)))
            if good:
                break
        if not good:
            good = sorted(every, key=lambda q: (bool(HOW.search(q)) + (not re.search(ABOUT[k], q)), near(q)))[:1]
        if len(good) == 1:
            return good[0]
        return lm.ask(f"{self.told()}\n\n你想知道：{want}。下面哪一句最清楚、最口語，他最容易答？\n" + "\n".join(good),
                      _obj(best={"type": "string", "enum": good}), 1, 0.0, ASKER)["best"]
