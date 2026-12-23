"""一首歌的計畫：想法階段的結果。存進專案，之後每一步都從這裡讀，模型不需要記得任何事。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .instruments import INSTRUMENTS

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10), "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10), "lydian": (0, 2, 4, 6, 7, 9, 11), "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11), "pentatonic": (0, 2, 4, 7, 9), "minor_pentatonic": (0, 3, 5, 7, 10),
}
MODE_NAMES = {
    "major": "大調", "minor": "小調", "dorian": "多利安", "phrygian": "弗里吉安", "lydian": "利底安", "mixolydian": "米索利底安",
    "harmonic_minor": "和聲小調", "pentatonic": "五聲大調", "minor_pentatonic": "五聲小調",
}
ROOTS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
# 這一段和主題的關係，以及希望旋律裡有多少主題的影子
RELATIONS = {"theme": 1.0, "develop": 0.35, "fragment": 0.5, "contrast": 0.05, "return": 1.0}


class PlanError(ValueError):
    """計畫的內容不合理。"""


@dataclass
class Section:
    name: str
    bars: int
    energy: int  # 1～5
    players: list[str]
    lead: str
    relation: str
    mode: str = ""  # 空字串＝跟整首一樣
    feeling: str = ""
    move: int = 0  # 這一段整個移調幾個半音（轉調）
    job: str = ""  # 鋼琴獨奏才有：這一段的任務，見 hands.JOBS
    right: str = ""  # 兩隻手的手法，見 hands.HANDS
    left: str = ""
    speed: float = 1.0  # 比整首的速度快或慢

    @property
    def solo(self) -> bool:
        """用鋼琴獨奏的寫法。"""
        return bool(self.job) and "piano" in self.players


@dataclass
class Song:
    title: str
    image: str
    bpm: float
    beats: int  # 一小節幾拍
    root: str
    mode: str
    palette: list[str]
    refusals: list[str] = field(default_factory=list)  # 刻意不照慣例的決定
    sections: list[Section] = field(default_factory=list)
    adventurous: float = 0.5  # 0 保守～1 大膽：取樣溫度
    at: list[int] = field(default_factory=list)  # 每一段從第幾小節開始（0 起算）；空的就是一段接一段。使用者加減過小節才會有
    complexity: float = 0.7  # 0 簡單～1 豐富：調外的音、細節奏、和弦厚度、對旋律

    @property
    def bars(self) -> int:
        return sum(s.bars for s in self.sections)

    def start_bar(self, index: int) -> int:
        """第幾小節開始，從 0 算。"""
        return self.at[index] if index < len(self.at) else sum(s.bars for s in self.sections[:index])

    def scale(self, section: Section | None = None) -> set[int]:
        mode = (section.mode if section and section.mode else self.mode)
        r = ROOTS.index(self.root) + (section.move if section else 0)
        return {(r + i) % 12 for i in SCALES[mode]}

    def check(self) -> None:
        """擋掉做不出來的計畫；不評論品味。"""
        if not 40 <= self.bpm <= 200:
            raise PlanError(f"速度 {self.bpm} 不在 40～200")
        if self.beats not in (3, 4, 5, 6, 7):
            raise PlanError(f"一小節 {self.beats} 拍做不到")
        if self.root not in ROOTS or self.mode not in SCALES:
            raise PlanError(f"不認得的調：{self.root} {self.mode}")
        for k in self.palette:
            if k not in INSTRUMENTS:
                raise PlanError(f"沒有這個樂器：{k}")
        if not self.palette or all(k == "drums" for k in self.palette):
            raise PlanError("至少要有一件會唱旋律的樂器")
        for s in self.sections:
            if not 2 <= s.bars <= 24:
                raise PlanError(f"段落「{s.name}」{s.bars} 小節，要在 2～24 之間")
            if not 1 <= s.energy <= 5:
                raise PlanError(f"段落「{s.name}」的強度要在 1～5 之間")
            if not -6 <= s.move <= 6:
                raise PlanError(f"段落「{s.name}」的轉調要在上下 6 個半音之內")
            if s.relation not in RELATIONS or (s.mode and s.mode not in SCALES):
                raise PlanError(f"段落「{s.name}」有不認得的設定")
            if s.lead not in s.players or s.lead == "drums" or not set(s.players) <= set(self.palette):
                raise PlanError(f"段落「{s.name}」的樂器對不上")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Song":
        d = dict(d)
        d["sections"] = [Section(**s) for s in d.get("sections", [])]
        return cls(**d)
