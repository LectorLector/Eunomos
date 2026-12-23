"""使用者自己決定的事：速度、拍子、調、風格、樂器、長度、起伏。沒有填的才由 Eunomos 想。

這些是固定的欄位，不是曲式的範本：填了就一定照做，沒填就完全留給這首歌自己決定。
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field, fields
from typing import Any

from .instruments import INSTRUMENTS
from .plan import MODE_NAMES, ROOTS, SCALES, PlanError

PACES = {
    "still": (50, 64, "幾乎不動"), "slow": (64, 80, "慢慢走"), "walking": (80, 100, "平常走路"),
    "moving": (100, 124, "輕快"), "running": (124, 160, "奔跑"),
}
LONGEST_BAR = 4.2  # 秒
STYLES = ("古典", "電影配樂", "爵士", "氛圍", "極簡", "民謠", "東方", "搖滾", "放克", "Lo-fi", "拉丁", "藍調", "華爾滋", "遊戲音樂")
FIELDS = "bpm、beats、key、mode、style、solo、with、only、lead、length、complexity、bold、curve、turn"
FLAT = {"DB": "C#", "D#": "Eb", "GB": "F#", "G#": "Ab", "A#": "Bb"}


def find_root(text: str) -> str:
    t = text.strip().replace("♯", "#").replace("♭", "b")
    t = FLAT.get(t.upper(), t[:1].upper() + t[1:].lower())
    if t not in ROOTS:
        raise PlanError(f"不認得的主音：{text}（可用：{'、'.join(ROOTS)}）")
    return t


def find_mode(text: str) -> str:
    t = text.strip().lower()
    for key, name in MODE_NAMES.items():
        if t in (key, name.lower()):
            return key
    raise PlanError(f"不認得的調式：{text}（可用：{'、'.join(SCALES)}）")


def find_player(text: str) -> str:
    t = text.strip().lower()
    for i in INSTRUMENTS.values():
        if t in (i.key, i.name.lower()):
            return i.key
    raise PlanError(f"沒有「{text}」這個樂器")


@dataclass
class Wish:
    bpm: float | None = None
    pace: str = ""  # 只說快慢、沒有說數字
    beats: int | None = None
    root: str = ""
    mode: str = ""
    style: str = ""
    players: list[str] = field(default_factory=list)
    only: bool = False  # 只用 players 這幾件
    lead: str = ""  # 誰唱主題
    seconds: int | None = None
    complexity: float | None = None  # 0～10
    bold: float | None = None  # 0～10
    curve: list[tuple[int, float]] = field(default_factory=list)  # 每一段的（強度, 長短的比重）
    turn: int = 0  # 第幾段發生意想不到的事，0 是沒有指定
    solo: bool = False  # 鋼琴獨奏，兩隻手分開寫，可以炫技

    def __bool__(self) -> bool:
        return any(getattr(self, f.name) != getattr(Wish(), f.name) for f in fields(self))

    # ───────────── 填欄位 ─────────────
    def set(self, name: str, text: str) -> None:
        """填一格；text 是空的或 auto 就把那一格還給 Eunomos。"""
        name, text = name.lower(), text.strip()
        off = text.lower() in ("", "auto", "off", "交給 Eunomos")
        run = getattr(self, f"_set_{name}", None)
        if run is None:
            raise PlanError(f"沒有「{name}」這一格（可用：{FIELDS}）")
        run("" if off else text)

    @staticmethod
    def _number(text: str, low: float, high: float, what: str) -> float:
        try:
            x = float(text)
        except ValueError:
            raise PlanError(f"{what}要填數字，不能是「{text}」") from None
        if not low <= x <= high:
            raise PlanError(f"{what}要在 {low:g} 到 {high:g} 之間")
        return x

    def _set_bpm(self, t: str) -> None:
        pace = next((k for k, v in PACES.items() if t.lower() in (k, v[2])), "")
        bpm = None if not t or pace else round(self._number(re.sub(r"\s*(bpm|拍)$", "", t, flags=re.I), 40, 200, "速度"), 1)
        self.bpm, self.pace = bpm, pace

    def _set_beats(self, t: str) -> None:
        self.beats = int(self._number(t.rstrip("拍 ").split("/")[0], 3, 7, "一小節的拍數")) if t else None

    def _set_key(self, t: str) -> None:
        root, _, mode = t.partition(" ")
        new = (find_root(root) if root else "", find_mode(mode) if mode else ("" if not t else self.mode))
        self.root, self.mode = new

    def _set_mode(self, t: str) -> None:
        self.mode = find_mode(t) if t else ""

    def _set_style(self, t: str) -> None:
        self.style = " ".join(t.split())[:40]

    def _names(self, t: str) -> list[str]:
        return list(dict.fromkeys(find_player(x) for x in re.split(r"[,，、]", t) if x.strip()))

    def _set_with(self, t: str) -> None:
        self.players, self.only = self._names(t), False
        self.solo = self.solo and not self.players

    def _set_only(self, t: str) -> None:
        names = self._names(t)
        if names and all(k in ("drums", "timpani") for k in names):
            raise PlanError("至少要有一件會唱旋律的樂器")
        self.players, self.only = names, bool(names)
        self.solo = self.solo and not names

    def _set_solo(self, t: str) -> None:
        if t and t.lower() not in ("on", "piano", "鋼琴", "鋼琴獨奏"):
            raise PlanError(f"獨奏的寫法只有鋼琴（例：solo piano），沒有「{t}」")
        self.solo = bool(t)
        if self.solo:
            self.players, self.only, self.lead = [], False, ""

    def _set_lead(self, t: str) -> None:
        key = find_player(t) if t else ""
        if key in ("drums", "timpani"):
            raise PlanError(f"{INSTRUMENTS[key].name}不能唱旋律")
        self.lead = key

    def _set_length(self, t: str) -> None:
        if not t:
            self.seconds = None
            return
        t = re.sub(r"\s*sec(ond)?s?\b", "秒", re.sub(r"\s*min(ute)?s?\b", "分鐘", t, flags=re.I), flags=re.I)
        m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)\s*分鐘?半?|(\d+):)?\s*(?:(\d+)\s*秒?)?", t)
        if not m or not any(m.groups()):
            raise PlanError(f"長度看不懂：{t}（例：2:30、150 或 2 分鐘）")
        minutes = float(m[1] or m[2] or 0) + (0.5 if "半" in t else 0)
        self.seconds = round(self._number(str(minutes * 60 + int(m[3] or 0)), 30, 360, "長度（秒）"))

    def _set_complexity(self, t: str) -> None:
        self.complexity = self._number(t, 0, 10, "豐富程度") if t else None

    def _set_bold(self, t: str) -> None:
        self.bold = self._number(t, 0, 10, "大膽程度") if t else None

    def _set_curve(self, t: str) -> None:
        """`1:4,3:8,5:6`：強度，冒號後面是長短的比重，可以不寫。"""
        out = []
        for part in filter(None, re.split(r"[,，\s]+", t)):
            e, _, size = part.partition(":")
            out.append((int(self._number(e, 1, 5, "強度")), self._number(size or "1", 0.1, 100, "長短")))
        if out and not 3 <= len(out) <= 7:
            raise PlanError("起伏要有 3 到 7 段")
        self.curve = out
        self.turn = min(self.turn, len(out))

    def _set_turn(self, t: str) -> None:
        self.turn = int(self._number(t, 1, len(self.curve) or 7, "轉折的段落")) if t else 0

    # ───────────── 用它 ─────────────
    @classmethod
    def heard(cls, request: str) -> "Wish":
        """從一句話裡找出明明白白說了的數字和名稱，例如「90 拍的 D 小調華爾滋，鋼琴和大提琴」。"""
        w = cls()
        if m := re.search(r"(?:速度|每分鐘|bpm)\s*(?:是|設|=|:|：)?\s*(\d{2,3})(?!\d)|(?<!\d)(\d{2,3})\s*(?:bpm|拍)", request, re.I):
            if 40 <= int(m[1] or m[2]) <= 200:
                w.bpm = float(m[1] or m[2])
        if m := re.search(r"(?<!\d)([3-7])\s*/\s*[48](?!\d)|([三四五六七])拍子", request):
            w.beats = int(m[1]) if m[1] else "三四五六七".index(m[2]) + 3
        if m := re.search(r"(?<![A-Za-z])([A-Ga-g][#b♯♭]?)\s*(大調|小調|major|minor)", request, re.I):
            w.root, w.mode = find_root(m[1]), {"大調": "major", "小調": "minor"}.get(m[2], m[2].lower())
        if m := re.search(r"(\d+)\s*分鐘(半)?", request):
            w.seconds = min(360, max(30, int(m[1]) * 60 + (30 if m[2] else 0)))
        w.solo = bool(re.search(r"鋼琴獨奏|獨奏鋼琴|鋼琴\s*solo|piano\s*solo|solo\s*piano|炫技的?鋼琴曲", request, re.I))
        return w

    def over(self, other: "Wish") -> "Wish":
        """自己填的優先，沒填的用 other。速度的數字與快慢算同一格。"""
        out = Wish()
        for f in fields(self):
            mine = getattr(self, f.name)
            setattr(out, f.name, mine if mine != getattr(Wish(), f.name) else getattr(other, f.name))
        if self.pace and self.bpm is None:
            out.bpm = None
        out.solo = self.solo or other.solo and not self.players and not self.lead  # 自己挑了別的樂器，就不是獨奏
        return out

    def words(self) -> list[str]:
        """填了哪些，給人看也給語言模型看。"""
        out = []
        if self.bpm or self.pace:
            out.append(f"每分鐘 {self.bpm:g} 拍" if self.bpm else f"速度{PACES[self.pace][2]}")
        if self.beats:
            out.append(f"{self.beats} 拍子")
        if self.root or self.mode:
            out.append(f"{self.root} {MODE_NAMES.get(self.mode, '')}".strip())
        if self.style:
            out.append(self.style)
        if self.solo:
            out.append("鋼琴獨奏")
        if self.players:
            out.append(("只用" if self.only else "要有") + "、".join(INSTRUMENTS[k].name for k in self.players))
        if self.lead:
            out.append(f"{INSTRUMENTS[self.lead].name}唱主題")
        if self.seconds:
            out.append(f"{self.seconds // 60}:{self.seconds % 60:02d}")
        if self.complexity is not None:
            out.append(f"豐富 {self.complexity:g}")
        if self.bold is not None:
            out.append(f"大膽 {self.bold:g}")
        if self.curve:
            out.append("起伏 " + " ".join(str(e) for e, _ in self.curve))
        if self.turn:
            out.append(f"第 {self.turn} 段有意外")
        return out

    def onto(self, snd: dict[str, Any], seed: int) -> dict[str, Any]:
        """蓋過語言模型選的聲音。"""
        snd = dict(snd)
        if self.bpm or self.pace:
            low, high = (PACES[self.pace][:2] if self.bpm is None else (0, 0))
            snd["bpm"] = self.bpm or random.Random(seed).randint(low, high)
        for key, value in (("beats", self.beats), ("root", self.root), ("mode", self.mode), ("seconds", self.seconds)):
            if value:
                snd[key] = value
        if not self.bpm:  # 一小節太久，人就聽不出下一個第一拍在哪裡
            snd["bpm"] = max(snd["bpm"], round(60 * snd["beats"] / LONGEST_BAR))
        if self.players:
            rest = [] if self.only else [k for k in snd["palette"] if k not in self.players]
            snd["palette"] = self.players + rest[: max(0, len(snd["palette"]) - len(self.players))]
        if self.lead:
            snd["palette"] = [self.lead, *(k for k in snd["palette"] if k != self.lead)]
        if self.complexity is not None:
            snd["complexity"] = self.complexity / 10
        if self.bold is not None:
            snd["adventurous"] = self.bold
        snd.update(exact_length=self.seconds is not None, lead=self.lead, curve=list(self.curve), turn=self.turn)
        return snd
