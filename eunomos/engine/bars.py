"""整首歌一起剪貼小節：插入、刪除、複製。音符、控制、速度、拍號、段落、音訊片段和自動化都跟著走。"""

from __future__ import annotations

import copy
from bisect import bisect_right
from dataclasses import replace
from typing import Any

import mido

from . import audio_clips as ac
from .midi_edit import EditError, EditModel


def _times(m: EditModel, a: int, b: int) -> tuple[float, float]:
    return m.tick_to_seconds(a), m.tick_to_seconds(b)


def _move_plan(rec: dict[str, Any], bar: int, count: int) -> None:
    """Eunomos 寫的歌記得每一段在第幾小節；插入（count > 0）或刪除（count < 0）小節時一起移。"""
    song = (rec.get("ui") or {}).get("song")
    if not song:
        return
    plan, first = song["plan"], bar - 1
    secs, at = plan["sections"], list(plan.get("at") or [])
    if not at:
        for i in range(len(secs)):
            at.append(sum(s["bars"] for s in secs[:i]))
    keep = []
    for i, s in enumerate(secs):
        a, b = at[i], at[i] + s["bars"]
        if count > 0:
            if a >= first:
                at[i] = a + count
            elif b > first:
                s["bars"] += count
        else:
            last = first - count  # 刪到這裡之前
            s["bars"] -= max(0, min(b, last) - max(a, first))
            at[i] = a if a < first else max(first, a + count)
        if s["bars"] > 0:
            keep.append(i)
    plan["sections"], plan["at"] = [secs[i] for i in keep], [at[i] for i in keep]
    for key in ("versions", "chosen"):
        song[key] = {str(n + 1): song[key][str(i + 1)] for n, i in enumerate(keep) if str(i + 1) in (song.get(key) or {})}
    if not keep:
        rec["ui"].pop("song")


def ticks_of(m: EditModel, rec: dict[str, Any]) -> list[tuple[dict[str, Any], str, int]]:
    """音訊片段和自動化記的是秒。改速度之前，先記住它們在第幾拍。"""
    out: list[tuple[Any, Any, int]] = []
    for o in [*rec["tracks"], *(rec.get("buses") or [])]:
        out += [(c, "start", m.seconds_to_tick(c["start"])) for c in o.get("clips") or []]
        out += [(p, "t", m.seconds_to_tick(p["t"])) for pts in (o.get("lanes") or {}).values() for p in pts]
    for blk in rec.get("automation") or []:
        out += [(blk["window_s"], i, m.seconds_to_tick(t)) for i, t in enumerate(blk["window_s"])]
    return out


def put_back(m: EditModel, marks: list[tuple[Any, Any, int]]) -> None:
    """速度改好以後，放回同一拍。"""
    for box, key, tick in marks:
        box[key] = round(m.tick_to_seconds(tick), 6)


def _at(events: list[tuple], tick: int) -> tuple | None:
    """tick 這一刻生效的速度或拍號。"""
    i = bisect_right([e[0] for e in events], tick) - 1
    return events[i] if i >= 0 else None


def insert(m: EditModel, rec: dict[str, Any], bar: int, count: int) -> None:
    """在第 bar 小節前面放 count 個空白小節。"""
    if count < 1:
        raise EditError("至少要插入 1 小節")
    tick = m.bar_to_tick(bar)
    size = count * m.bar_length_ticks(max(1, bar))
    keep_tempo, keep_sig = _at(m.tempo, tick), _at(m.timesig, tick)
    t0 = m.tick_to_seconds(tick)
    cut_audio(rec, t0)
    for td in m.tracks.values():
        for n in list(td.notes):
            if n.start >= tick:
                m._swap_note(n, replace(n, start=n.start + size))
            elif n.end > tick:  # 橫跨的音收在插入點
                m._swap_note(n, replace(n, dur=tick - n.start))
        td.other = [(t + size if t >= tick and t > 0 else t, x) for t, x in td.other]
        td.end_tick += size
    m.tempo = [(t + size, *r) if t >= tick and t > 0 else (t, *r) for t, *r in m.tempo]
    m.timesig = [(t + size, *r) if t >= tick and t > 0 else (t, *r) for t, *r in m.timesig]
    if keep_tempo and tick and keep_tempo[0] == tick:  # 空白小節用原本那裡的速度與拍號
        m.tempo = sorted([*m.tempo, (tick, *keep_tempo[1:])], key=lambda e: e[0])
    if keep_sig and tick and keep_sig[0] == tick:
        m.timesig = sorted([*m.timesig, (tick, *keep_sig[1:])], key=lambda e: e[0])
    dt = m.tick_to_seconds(tick + size) - t0
    _move_audio(rec, t0, dt)
    _move_lanes(rec, t0, dt)
    _move_plan(rec, bar, count)
    for s in rec.get("sections") or []:
        if s["bar_start"] >= bar:
            s["bar_start"] += count
            s["bar_end"] += count
        elif s["bar_end"] >= bar:
            s["bar_end"] += count


def delete(m: EditModel, rec: dict[str, Any], first: int, last: int) -> None:
    """拿掉第 first 到 last 小節，後面往前補。"""
    a, b = m.bar_to_tick(first), m.bar_to_tick(last + 1)
    if a >= m.end_tick():
        raise EditError("這幾小節在歌的後面，沒有東西可以刪")
    size, count = b - a, last - first + 1
    t0, t1 = _times(m, a, b)
    tempo, sig = _at(m.tempo, b), _at(m.timesig, b)
    cut_audio(rec, t0)
    cut_audio(rec, t1)
    for td in m.tracks.values():
        for n in list(td.notes):
            if a <= n.start < b:
                td.notes.remove(n)
            elif n.start >= b:
                m._swap_note(n, replace(n, start=n.start - size))
            elif n.end > a:
                m._swap_note(n, replace(n, dur=a - n.start))
        td.other = [(t - size if t >= b else t, x) for t, x in td.other if t < a or t >= b or t == 0]
        td.end_tick = max(0, td.end_tick - size) if td.end_tick >= b else min(td.end_tick, a)
    for name, now in (("tempo", tempo), ("timesig", sig)):
        events = [(t - size if t >= b else t, *r) for t, *r in getattr(m, name) if t < a or t >= b]
        if now and all(e[0] != a for e in events):  # 接起來的地方沿用後面那一段的速度與拍號
            events.append((a, *now[1:]))
        setattr(m, name, sorted(events, key=lambda e: e[0]))
    for tr in rec["tracks"]:
        if tr.get("clips"):
            tr["clips"] = [c for c in tr["clips"] if not t0 - 1e-6 <= c["start"] < t1 - 1e-6]
    _move_audio(rec, t1, t0 - t1)
    _move_lanes(rec, t1, t0 - t1, drop=(t0, t1))
    _move_plan(rec, first, -count)
    left = []
    for s in rec.get("sections") or []:
        s0, s1 = s["bar_start"], s["bar_end"]
        inside = max(0, min(s1, last) - max(s0, first) + 1)
        size_now = s1 - s0 + 1 - inside
        if size_now > 0:
            s["bar_start"] = s0 if s0 < first else max(first, s0 - count)
            s["bar_end"] = s["bar_start"] + size_now - 1
            left.append(s)
    if "sections" in rec:
        rec["sections"] = left


def paste(m: EditModel, rec: dict[str, Any], first: int, last: int, to: int, make_room: bool) -> None:
    """把第 first 到 last 小節複製到第 to 小節；make_room 時先插入空白，否則疊在原本的內容上面。"""
    count = last - first + 1
    a, b = m.bar_to_tick(first), m.bar_to_tick(last + 1)
    notes = {k: [n for n in td.notes if a <= n.start < b] for k, td in m.tracks.items()}
    other = {k: [(t - a, x) for t, x in td.other if a <= t < b and isinstance(x, mido.Message)
                 and x.type in ("control_change", "pitchwheel", "aftertouch", "polytouch")] for k, td in m.tracks.items()}
    t0, t1 = _times(m, a, b)
    clips = {tr["id"]: _slice(tr["clips"], t0, t1) for tr in rec["tracks"] if tr.get("clips")}
    groups = {src: key for key, srcs in m.groups.items() for src in srcs}
    if make_room:
        insert(m, rec, to, count)
    at = m.bar_to_tick(to)
    room = b - a
    if m.bar_length_ticks(max(1, to)) * count != room:
        raise EditError("兩個地方的拍號不一樣，不能直接貼過去")
    for k, some in notes.items():
        for n in some:
            nid = m._new_id(groups.get(k, k))
            m.tracks[k].notes.append(replace(n, id=nid, start=n.start - a + at, dur=min(n.dur, room - (n.start - a))))
        m.tracks[k].other = sorted([*m.tracks[k].other, *((t + at, x.copy()) for t, x in other[k])], key=lambda x: x[0])
        if some:
            m.tracks[k].end_tick = max(m.tracks[k].end_tick, at + room)
    where = m.tick_to_seconds(at)
    for tr in rec["tracks"]:
        for c in clips.get(tr["id"], []):
            new = ac.new_clip(tr["clips"], c["file"], where + c["start"], c["length_s"], c["src_offset_s"])
            new.update({k: v for k, v in c.items() if k not in ("id", "start")})


def _slice(clips: list[dict[str, Any]], a: float, b: float) -> list[dict[str, Any]]:
    """a 到 b 之間的片段，起點改成從 a 算。"""
    work = copy.deepcopy(clips)
    for t in (a, b):
        for c in list(work):
            if c["start"] + 1e-6 < t < ac.clip_end(c) - 1e-6:
                ac.split_clip(work, c, t)
    return [{**c, "start": max(0.0, c["start"] - a)} for c in work if a - 1e-6 <= c["start"] < b - 1e-6]


def cut_audio(rec: dict[str, Any], t: float) -> None:
    """在 t 把每一軌橫跨的音訊片段切開。"""
    for tr in rec["tracks"]:
        for c in list(tr.get("clips") or []):
            if c["start"] + 1e-6 < t < ac.clip_end(c) - 1e-6:
                ac.split_clip(tr["clips"], c, t)


def _move_audio(rec: dict[str, Any], after: float, dt: float) -> None:
    for tr in rec["tracks"]:
        for c in tr.get("clips") or []:
            if c["start"] >= after - 1e-6:
                c["start"] = max(0.0, c["start"] + dt)


def _move_lanes(rec: dict[str, Any], after: float, dt: float, drop: tuple[float, float] | None = None) -> None:
    owners = [*rec["tracks"], *(rec.get("buses") or [])]
    for o in owners:
        for target, pts in list((o.get("lanes") or {}).items()):
            kept = [p for p in pts if not (drop and drop[0] <= p["t"] < drop[1])]
            fresh = [{**p, "t": round(p["t"] + dt, 6)} if p["t"] >= after - 1e-6 else p for p in kept]
            if fresh:
                o["lanes"][target] = [p for i, p in enumerate(fresh) if i == 0 or p["t"] > fresh[i - 1]["t"]]
            else:
                o["lanes"].pop(target)
    for blk in rec.get("automation") or []:
        blk["window_s"] = [round(t + dt, 6) if t >= after - 1e-6 else t for t in blk["window_s"]]
