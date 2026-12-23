"""讀別的軟體做的多軌 MIDI 檔，拆成一軌一個樂器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mido

from eunomos.ai.instruments import BY_PROGRAM, DRUMS, INSTRUMENTS, Instrument

from .midi_edit import EditError, EditModel, EditNote

_KEEP = ("control_change", "pitchwheel", "aftertouch", "polytouch")


@dataclass
class Part:
    name: str
    sound: Instrument
    notes: list[EditNote]
    other: list[tuple[int, Any]] = field(default_factory=list)


def nearest_sound(program: int) -> Instrument:
    """沒有收錄的音色換成同一類裡最接近的。"""
    return BY_PROGRAM.get(program) or min((i for i in INSTRUMENTS.values() if i.program != DRUMS),
                                          key=lambda i: (i.program // 8 != program // 8, abs(i.program - program)))


def read(path: Path) -> tuple[EditModel, list[Part]]:
    """回傳（原檔的模型，用來看速度和拍號；拆好的各軌）。一條軌用到好幾個頻道就再拆開。"""
    try:
        model = EditModel.from_midi(path)
    except Exception as exc:
        raise EditError(f"無法讀取 MIDI 檔 `{path}`：{exc}") from exc
    programs: dict[int, int] = {}
    for td in model.tracks.values():
        for _, m in td.other:
            if getattr(m, "type", "") == "program_change":
                programs.setdefault(m.channel, m.program)
    parts, used = [], set()
    for td in model.tracks.values():
        mine: dict[int, int] = {}
        for _, m in td.other:
            if getattr(m, "type", "") == "program_change":
                mine.setdefault(m.channel, m.program)
        channels = sorted({n.ch for n in td.notes})
        for ch in channels:
            sound = INSTRUMENTS["drums"] if ch == 9 else nearest_sound(mine.get(ch, programs.get(ch, 0)))
            title = (td.title or "").strip() if len(channels) == 1 else ""
            base = "_".join((title or sound.name).split()) or sound.name
            base = "".join(c for c in base if c not in '.:="\'')[:24] or sound.key
            name, i = base, 2
            while name in used:
                name, i = f"{base}_{i}", i + 1
            used.add(name)
            parts.append(Part(name, sound, [n for n in td.notes if n.ch == ch],
                              [(t, m) for t, m in td.other if isinstance(m, mido.Message) and m.type in _KEEP and m.channel == ch]))
    if not parts:
        raise EditError(f"`{path.name}` 裡沒有音符")
    return model, parts


def place(m: EditModel, key: str, part: Part, tpb: int, offset: int = 0) -> None:
    """把一軌放進模型裡已經開好的編輯軌。"""
    k = m.tpb / tpb
    ch = 9 if part.sound.program == DRUMS else 0
    for n in part.notes:
        m.add_note(key, offset + round(n.start * k), n.pitch, max(1, round(n.dur * k)), n.vel, ch)
    td = m.tracks[m.groups[key][0]]
    td.other += [(offset + round(t * k), x.copy(channel=ch, time=0)) for t, x in part.other]
    td.other.sort(key=lambda x: x[0])
