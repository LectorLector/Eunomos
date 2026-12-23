"""AI 作曲可以用的樂器。音色編號是 General MIDI，內附的 SoundFont 每一個都有。"""

from __future__ import annotations

from dataclasses import dataclass

DRUMS = 128


@dataclass(frozen=True)
class Instrument:
    key: str
    name: str
    program: int
    low: int
    high: int
    poly: int  # 同一時間最多幾個音
    level: int  # 基準力度的加減，內附音源各音色的大小聲不同
    pan: float = 0.0

    def pitches(self, scale: set[int]) -> tuple[int, ...]:
        if self.program == DRUMS:
            return DRUM_PITCHES
        return tuple(p for p in range(self.low, self.high + 1) if p % 12 in scale)


# 大鼓、邊擊、小鼓、閉合踏鈸、低通鼓、開放踏鈸、中通鼓、碎音鈸、高通鼓、疊音鈸、沙鈴
DRUM_PITCHES = (36, 37, 38, 42, 45, 46, 47, 49, 50, 51, 70)

_ALL = [
    Instrument("piano", "鋼琴", 0, 33, 88, 4, 0),
    Instrument("electric_piano", "電鋼琴", 4, 40, 84, 4, 0),
    Instrument("celesta", "鋼片琴", 8, 60, 96, 2, 0, 0.3),
    Instrument("music_box", "音樂盒", 10, 60, 90, 2, 0, -0.3),
    Instrument("vibraphone", "電顫琴", 11, 53, 84, 3, 0, 0.25),
    Instrument("marimba", "木琴", 12, 45, 84, 2, 4, -0.25),
    Instrument("dulcimer", "揚琴", 15, 55, 86, 2, 0, 0.2),
    Instrument("organ", "管風琴", 19, 36, 84, 4, -14),
    Instrument("accordion", "手風琴", 21, 53, 84, 3, -10, -0.15),
    Instrument("harmonica", "口琴", 22, 60, 84, 2, -9, 0.1),
    Instrument("nylon_guitar", "尼龍弦吉他", 24, 40, 79, 4, 4, -0.2),
    Instrument("steel_guitar", "鋼弦吉他", 25, 40, 81, 4, 2, 0.2),
    Instrument("clean_guitar", "清音電吉他", 27, 40, 84, 3, 0, 0.25),
    Instrument("drive_guitar", "破音電吉他", 29, 40, 84, 2, -10, 0.25),
    Instrument("timpani", "定音鼓", 47, 38, 57, 2, 0),
    Instrument("double_bass", "低音提琴撥奏", 32, 28, 52, 1, 8),
    Instrument("electric_bass", "電貝斯", 33, 28, 53, 1, 4),
    Instrument("violin", "小提琴", 40, 55, 93, 1, -4, -0.2),
    Instrument("viola", "中提琴", 41, 48, 81, 1, -4, 0.15),
    Instrument("cello", "大提琴", 42, 36, 72, 1, -2, 0.2),
    Instrument("strings", "弦樂群", 48, 40, 88, 4, -14),
    Instrument("harp", "豎琴", 46, 36, 91, 3, -2, 0.3),
    Instrument("choir", "人聲合唱（啊）", 52, 48, 79, 4, -12),
    Instrument("trumpet", "小號", 56, 55, 82, 1, -10, 0.15),
    Instrument("horn", "法國號", 60, 41, 74, 1, -6, -0.15),
    Instrument("soprano_sax", "高音薩克斯風", 64, 58, 85, 1, -8),
    Instrument("trombone", "長號", 57, 40, 70, 1, -8, 0.2),
    Instrument("tuba", "低音號", 58, 28, 55, 1, -4, 0.25),
    Instrument("bassoon", "低音管", 70, 34, 69, 1, -6, 0.1),
    Instrument("oboe", "雙簧管", 68, 58, 86, 1, -8, 0.1),
    Instrument("clarinet", "單簧管", 71, 50, 86, 1, -6, -0.1),
    Instrument("flute", "長笛", 73, 60, 93, 1, -4, 0.1),
    Instrument("pan_flute", "排笛", 75, 60, 91, 1, -6, 0.1),
    Instrument("shakuhachi", "尺八", 77, 55, 84, 1, -4, 0.1),
    Instrument("warm_pad", "溫暖合成鋪底", 89, 40, 81, 4, -10),
    Instrument("sitar", "西塔琴", 104, 48, 77, 1, -4, 0.2),
    Instrument("shamisen", "三味線", 106, 50, 79, 1, -2, -0.2),
    Instrument("koto", "箏", 107, 45, 86, 2, 0, 0.2),
    Instrument("kalimba", "拇指琴", 108, 55, 84, 2, 2, -0.25),
    Instrument("fiddle", "民謠提琴", 110, 55, 88, 1, -6, -0.15),
    Instrument("drums", "鼓組", DRUMS, 35, 81, 3, -6),
]
INSTRUMENTS: dict[str, Instrument] = {i.key: i for i in _ALL}
BY_PROGRAM: dict[int, Instrument] = {i.program: i for i in _ALL}
