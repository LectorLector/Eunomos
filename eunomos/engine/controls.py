"""控制器：表情、調變、踏板、彎音等。存在每一軌 MIDI 的其他事件裡。"""

from __future__ import annotations

import mido

from .midi_edit import EditError, EditModel

NAMES = {"mod": 1, "breath": 2, "volume": 7, "pan": 10, "expr": 11, "pedal": 64, "soft": 67, "cutoff": 74}
LABELS = {"expr": "表情", "mod": "調變", "pedal": "踏板", "bend": "彎音", "volume": "音量", "pan": "左右", "breath": "氣息", "soft": "弱音踏板", "cutoff": "亮度"}
BEND = "bend"


def find(name: str) -> int | str:
    """名稱或編號 → 控制器編號，或 bend。"""
    t = name.strip().lower()
    t = next((k for k, v in LABELS.items() if v == t), t)
    if t == BEND:
        return BEND
    if t in NAMES:
        return NAMES[t]
    if t.isdigit() and 0 <= int(t) <= 119:
        return int(t)
    raise EditError(f"不認得的控制器：{name}（可用：{'、'.join([*NAMES, BEND])}，或 0～119）")


def limits(which: int | str) -> tuple[int, int, int]:
    """最小、最大、沒有設定時的值。"""
    return (-8192, 8191, 0) if which == BEND else (0, 127, {7: 100, 10: 64, 11: 127}.get(which, 0))


def _value(msg: mido.Message, which: int | str) -> int | None:
    if which == BEND:
        return msg.pitch if msg.type == "pitchwheel" else None
    return msg.value if msg.type == "control_change" and msg.control == which else None


def points(m: EditModel, key: str, which: int | str) -> list[tuple[int, int]]:
    """(tick, 值)，依時間排好。"""
    out = {}
    for src in m.groups.get(m.resolve_key(key), []):
        for t, msg in m.tracks[src].other if src in m.tracks else []:
            v = _value(msg, which)
            if v is not None:
                out[t] = v
    return sorted(out.items())


def used(m: EditModel, key: str) -> list[int | str]:
    seen: dict[int | str, None] = {}
    for src in m.groups.get(m.resolve_key(key), []):
        for _, msg in m.tracks[src].other if src in m.tracks else []:
            if msg.type == "pitchwheel":
                seen[BEND] = None
            elif msg.type == "control_change":
                seen[msg.control] = None
    return list(seen)


def clear(m: EditModel, key: str, which: int | str, a: int = 0, b: int | None = None) -> int:
    n = 0
    for src in m.groups.get(m.resolve_key(key), []):
        td = m.tracks.get(src)
        if td is None:
            continue
        keep = [(t, x) for t, x in td.other if _value(x, which) is None or t < a or (b is not None and t >= b)]
        n += len(td.other) - len(keep)
        td.other = keep
    return n


def put(m: EditModel, key: str, which: int | str, pts: list[tuple[int, int]]) -> None:
    """放上這些點；同一個時間原本有的會換掉。"""
    key = m.resolve_key(key)
    low, high, _ = limits(which)
    for _, v in pts:
        if not low <= v <= high:
            raise EditError(f"數值要在 {low}～{high} 之間")
    src = m._target_src(key)
    ch = next((n.ch for n in m.tracks[src].notes), 0)
    when = {t for t, _ in pts}
    for s in m.groups[key]:
        if s in m.tracks:
            m.tracks[s].other = [(t, x) for t, x in m.tracks[s].other if t not in when or _value(x, which) is None]
    fresh = [(t, mido.Message("pitchwheel", pitch=v, channel=ch) if which == BEND
              else mido.Message("control_change", control=which, value=v, channel=ch)) for t, v in pts]
    td = m.tracks[src]
    td.other = sorted([*td.other, *fresh], key=lambda x: x[0])
    td.end_tick = max(td.end_tick, max(when, default=0))


def line(m: EditModel, key: str, which: int | str, a: int, b: int, first: int, last: int) -> int:
    """從 a 到 b 畫一條直線，每三十二分之一拍一個點，數值沒變就不重複放。"""
    clear(m, key, which, a, b + 1)
    step = max(1, m.tpb // 32)
    pts, before = [], None
    for t in [*range(a, b, step), b]:
        v = round(first + (last - first) * (t - a) / max(1, b - a))
        if v != before:
            pts.append((t, v))
            before = v
    put(m, key, which, pts)
    return len(pts)
