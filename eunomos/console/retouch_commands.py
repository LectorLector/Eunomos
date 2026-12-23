"""微調指令：`song redo`（只重寫幾小節或幾個音）、`song swap`（換剛才的另一個版本）、`song ask`（選好以後用說的）。

不是 Eunomos 寫的專案也可以用：從專案裡的軌道看出有哪些樂器，再請音樂模型接著前後的音樂寫。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from eunomos.ai.amt import MusicModelError
from eunomos.ai.compose import Composer, Take, overlay
from eunomos.ai.instruments import BY_PROGRAM, DRUMS, INSTRUMENTS, Instrument
from eunomos.ai.perform import loosen, on_grid, pedals, perform, swells
from eunomos.ai.plan import ROOTS, SCALES, Section, Song
from eunomos.ai.refine import WRITES, Wanted, refine
from eunomos.ai.runtime import MUSIC_SLOTS
from eunomos.ai.score import Note
from eunomos.ai.solo import touch
from eunomos.engine import controls
from eunomos.engine.midi_edit import NOTE_NAMES, EditError, EditModel, EditSyntaxError, pitch_name

from .parser import ParsedCommand, parse_command_line, quote

if TYPE_CHECKING:
    from .executor import CommandResult


def _heard(want: str, new: list[Note], old: list[Note]) -> bool:
    """跟原來比，聽得出他要的那個改變嗎？原來沒什麼音就不用比。"""
    if len(old) < 3 or not new:
        return True
    high = lambda x: sum(n.pitch for n in x) / len(x)  # noqa: E731
    return {"busier": len(new) > len(old), "simpler": len(new) < len(old), "climb": high(new) > high(old) + 1, "sink": high(new) < high(old) - 1}.get(want, True)


def _thinned(notes: list[Note], keep: int, beats: int) -> list[Note]:
    """拿掉最不重要的音：不在拍子上的、短的先拿。"""
    weight = lambda n: (n.start % beats < 0.05, n.start % 1 < 0.05, n.dur)  # noqa: E731
    return sorted(sorted(notes, key=weight, reverse=True)[:keep])


REDO_USAGE = "song redo <軌|all> <小節-小節|ids 1,2,3> [busier|simpler|bolder|climb|sink]"
ASK_USAGE = 'song ask <軌|all> <小節-小節|ids 1,2,3> "<你的話>"'
MOST_BARS = 16  # 一次最多重寫幾小節，再長就該重寫整段
# 沒有內附樂器音色的軌道（合成器、插件），照群組猜它像誰
LIKE = {
    "piano": ("piano", "electric_piano", "celesta"), "strings": ("violin", "cello", "strings", "viola"), "brass": ("trumpet", "horn", "trombone"),
    "woodwind": ("flute", "clarinet", "oboe"), "percussion": ("drums",), "bass": ("electric_bass", "double_bass"), "vocal": ("choir",),
}
ANY = ("electric_piano", "warm_pad", "vibraphone", "clean_guitar", "marimba", "harp", "organ")


@dataclass
class Spot:
    """使用者選到的地方。拍從曲首算。"""

    tracks: list[str]
    a: float
    b: float
    ids: list[int]  # 指名的音；空的就是整個範圍

    def bars(self, beats: int) -> str:
        first, last = int(self.a // beats) + 1, max(1, math.ceil(self.b / beats))
        return f"第 {first} 小節" if first >= last else f"第 {first}～{last} 小節"


class RetouchCommandsMixin:
    recipe: dict[str, Any] | None

    # ───────────── 這個專案裡有誰 ─────────────
    def _cast(self, m: EditModel, rec: dict[str, Any]) -> tuple[Song, dict[str, Instrument]]:
        """（這首歌的計畫，每一軌算哪一件樂器）。沒有計畫的專案，從軌道和音階湊一份出來。"""
        ui = rec.get("ui") or {}
        planned = bool(ui.get("song"))
        cast: dict[str, Instrument] = {}
        if planned:
            song, _ = self._song(rec)  # type: ignore[attr-defined]
            cast = {tid: BY_PROGRAM[p] for p, tid in self._song_tracks(rec, song).items()}  # type: ignore[attr-defined]
        for t in rec["tracks"]:
            tid = t["id"]
            if tid in cast or t["instrument_type"] in ("audio", "audio_wav") or tid not in m.groups:
                continue
            taken = {i.key for i in cast.values()}
            own = INSTRUMENTS.get(str(t.get("sound") or ""))
            kit = t["instrument_type"] == "sampler" and (t.get("sampler") or {}).get("pads")
            pitches = sorted(n.pitch for n in m.notes(tid))
            low = bool(pitches) and pitches[len(pitches) // 2] < 48
            likely = ("drums",) if kit else (*((own.key,) if own else ()), *(LIKE["bass"] if low else ()), *LIKE.get(t.get("group", ""), ()), *ANY)
            key = next((k for k in likely if k not in taken), None) or next((k for k in INSTRUMENTS if k not in taken and k != "drums"), None)
            if key:
                cast[tid] = INSTRUMENTS[key]
        if planned:
            return song, cast
        sigs = m.timesig_events()
        beats = sigs[0][1] * 4 // sigs[0][2] if sigs else 4
        scale = ui.get("scale") or self._guess_scale(m, cast)
        root = ROOTS[NOTE_NAMES.index(scale["root"])] if scale["root"] in NOTE_NAMES else scale["root"]
        keys = [i.key for i in cast.values()] or ["piano"]
        lead = self._singer(m, cast) or "piano"
        bars = max(1, m.total_bars())
        song = Song(rec["project"]["name"], "", m.tempo_events()[0][1] if m.tempo_events() else 120.0, beats, root,
                    scale["mode"] if scale["mode"] in SCALES else "major", keys, [], [Section("全曲", bars, 3, keys, lead, "develop")])
        return song, cast

    @staticmethod
    def _singer(m: EditModel, cast: dict[str, Instrument]) -> str | None:
        """最像在唱旋律的那一軌：平均音高最高、又不是鼓。"""
        mean = {i.key: sum(n.pitch for n in m.notes(t)) / len(m.notes(t)) for t, i in cast.items() if i.program != DRUMS and m.notes(t)}
        return max(mean, key=lambda k: mean[k]) if mean else next((i.key for i in cast.values() if i.program != DRUMS), None)

    @staticmethod
    def _guess_scale(m: EditModel, cast: dict[str, Instrument]) -> dict[str, str]:
        """沒有設定音階：找一個最裝得下現有音符的大調或小調，差不多時看最低的音。"""
        weight = [0.0] * 12
        for t, i in cast.items():
            for n in m.notes(t) if i.program != DRUMS else ():
                weight[n.pitch % 12] += n.dur
        def fit(r: int, mode: str) -> float:
            return sum(weight[(r + x) % 12] for x in SCALES[mode]) + 0.3 * weight[r] + 0.1 * weight[(r + 7) % 12]
        r, mode = max(((r, mode) for r in range(12) for mode in ("major", "minor")), key=lambda x: fit(*x))
        return {"root": NOTE_NAMES[r], "mode": mode}

    @staticmethod
    def _all_notes(m: EditModel, rec: dict[str, Any], song: Song, cast: dict[str, Instrument]) -> dict[tuple[str, int], Note]:
        """（軌道，音符 id）→ 從曲首算的音符，已經放回格子上。"""
        bpm = max(song.bpm, ((rec.get("ui") or {}).get("song") or {}).get("was_bpm") or 0)
        out = {}
        for tid, inst in cast.items():
            for n in m.notes(tid):
                start = n.start / m.tpb
                home = on_grid(start, bpm)
                out[tid, n.id] = Note(home, max(0.05, n.dur / m.tpb + start - home), n.pitch, inst.program)
        return out

    def _spot(self, m: EditModel, rec: dict[str, Any], a: list[str], usage: str) -> tuple[Spot, list[str]]:
        self._need(a, 2, None, usage)  # type: ignore[attr-defined]
        everyone = [t["id"] for t in rec["tracks"] if t["instrument_type"] not in ("audio", "audio_wav") and t["id"] in m.groups]
        tracks = everyone if a[0].lower() == "all" else [m.resolve_key(a[0])]
        if tracks[0] not in everyone:
            raise EditError("錄音的軌道沒有音符可以改")
        if a[1].lower() == "ids":
            self._need(a, 3, None, usage)  # type: ignore[attr-defined]
            if len(tracks) > 1:
                raise EditSyntaxError("指名音符的時候，一次只能一軌")
            ids = self._ids(a[2].split(","))  # type: ignore[attr-defined]
            picked = [m.get(tracks[0], i) for i in ids]
            t0, t1 = min(n.start for n in picked), max(n.end for n in picked)
            return Spot(tracks, math.floor(t0 / m.tpb + 0.02), math.ceil(t1 / m.tpb - 0.02), ids), a[3:]
        mark = a[1]
        if "." in mark:
            t0, t1 = self._rng(m, mark)  # type: ignore[attr-defined]
        else:
            from .tool_commands import _bar_range

            first, last = _bar_range(mark)
            t0, t1 = m.bar_to_tick(first), m.bar_to_tick(last + 1)
        return Spot(tracks, t0 / m.tpb, t1 / m.tpb, []), a[2:]

    # ───────────── song redo ─────────────
    def _song_redo(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """只重寫選到的地方，前後和沒選到的音都不動。寫好幾個版本，可以用 song swap 換。"""
        self._steps = (0, 2)

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            spot, rest = self._spot(m, rec, a, REDO_USAGE)
            want = rest[0].lower() if rest else "rewrite"
            if want not in WRITES or len(rest) > 1:
                raise EditSyntaxError(f"用法：{REDO_USAGE}")
            song, cast = self._cast(m, rec)
            self._same_beats(m, song)  # type: ignore[attr-defined]
            if spot.b - spot.a > MOST_BARS * song.beats:
                raise EditError(f"一次最多重寫 {MOST_BARS} 小節，再長就重寫整段")
            tracks = [t for t in spot.tracks if t in cast]
            if not tracks:
                raise EditError("這一軌不能請 AI 寫")
            notes = self._all_notes(m, rec, song, cast)
            inside = {k for k, n in notes.items() if k[0] in tracks and spot.a - 1e-6 <= n.start < spot.b - 1e-6}
            chosen = {(tracks[0], i) for i in spot.ids} if spot.ids else {k for k in inside if not m.get(*k).own}
            old, base = [notes[k] for k in chosen], sorted(n for k, n in notes.items() if k not in chosen)
            self._song_says(f"正在改{spot.bars(song.beats)}")  # type: ignore[attr-defined]
            takes = self._patches(m, rec, song, cast, spot, tracks, base, old, want)
            if not takes:
                raise EditError("這裡接不出適合的音，歌沒有改變。可以選長一點的範圍再試一次")
            for tid, nid in chosen:
                m.delete_notes(tid, [nid])
            versions = [self._voiced(m, rec, song, cast, base, t.notes, spot, tracks) for t in takes]
            redo = {"tracks": tracks, "takes": versions, "chosen": 0, "where": spot.bars(song.beats)}
            rec.setdefault("ui", {})["redo"] = redo
            ids = self._lay(m, versions[0])
            self._ride(m, rec, song, cast, spot, tracks)
            many = f"，有 {len(versions)} 個版本可以換" if len(versions) > 1 else ""
            who = "、".join(cast[t].name if len(tracks) > 1 else t for t in tracks)
            left = sum(k[0] in tracks and m.get(*k).own for k in inside - chosen)
            kept = f"，你自己改過的 {left} 個音留著" if left else ""
            return f"改好 {who} 的{spot.bars(song.beats)}{many}{kept}", {"redo": {"versions": len(versions), "chosen": 1}, "ids": ids, "track": tracks[0]}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _patches(
        self, m: EditModel, rec: dict[str, Any], song: Song, cast: dict[str, Instrument], spot: Spot, tracks: list[str],
        base: list[Note], old: list[Note], want: str,
    ) -> list[Take]:
        state = (rec.get("ui") or {}).get("song") or {}
        beats = song.beats
        bar0, last = int(spot.a // beats), math.ceil(spot.b / beats)
        i = next((k for k, s in enumerate(song.sections) if song.start_bar(k) <= bar0 < song.start_bar(k) + s.bars), len(song.sections) - 1)
        here, at = song.sections[i], song.start_bar(i) * beats
        composer: Composer = self._composer(song, state)  # type: ignore[attr-defined]
        keys = [cast[t].key for t in tracks]
        plain = want == "rewrite" and not spot.ids and here.job != "收尾"
        if plain and here.solo and keys == ["piano"] and state.get("solo") and spot.b <= at + here.bars * beats:
            soloist = self._soloist(composer, song, state)  # type: ignore[attr-defined]
            now = [replace(n, start=n.start - at) for n in base + old if n.program == INSTRUMENTS["piano"].program and at <= n.start < at + here.bars * beats]
            takes = []
            for _ in range(2):
                t = soloist.patch(i, now, (spot.a - at, spot.b - at), self._seed())  # type: ignore[attr-defined]
                t.notes = [replace(n, start=round(n.start + at, 4)) for n in t.notes]
                took = [n for n in base if n.program == INSTRUMENTS["piano"].program and spot.a <= n.start < spot.b]
                t.notes = [n for n in overlay(t.notes, took) if n not in set(took)]
                takes.append(t)
                self._check_cancel()  # type: ignore[attr-defined]
            return composer._order([t for t in takes if t.notes])
        energy = here.energy + {"busier": 1, "simpler": -1}.get(want, 0)
        around = [k for k in dict.fromkeys([*(x for x in here.players), *keys]) if INSTRUMENTS[k] in cast.values()]
        singer = here.lead if here.lead in around else next((k for k in around if k != "drums"), keys[0])
        sec = replace(here, bars=last - bar0, energy=min(5, max(1, energy)), players=around, lead=singer, relation="develop", job="")
        rich = song.complexity + {"busier": 0.3, "simpler": -0.35, "bolder": 0.2}.get(want, 0)
        song = replace(song, complexity=min(1.0, max(0.1, rich)), adventurous=min(1.0, song.adventurous + (0.4 if want == "bolder" else 0)))
        lift = {"climb": 7, "sink": -7}.get(want, 0)
        span = (spot.a, spot.b)
        tonal, found = [k for k in keys if k != "drums"], []
        for _ in range(3):
            bases = [base] * MUSIC_SLOTS
            takes: list[Take] = []
            if tonal:
                takes = composer.patch(song, sec, bar0, span, bases, [n for n in old if n.program != DRUMS], tonal, self._seed(), lift)  # type: ignore[attr-defined]
                self._check_cancel()  # type: ignore[attr-defined]
            if "drums" in keys:  # 鼓手聽著大家新寫的打
                good = [t for t in takes if t.ok] or takes
                mine = [(good * MUSIC_SLOTS)[k].notes for k in range(MUSIC_SLOTS)] if good else [[]] * MUSIC_SLOTS
                hits = composer.patch(song, sec, bar0, span, [sorted(base + x) for x in mine], [n for n in old if n.program == DRUMS], ["drums"], self._seed())  # type: ignore[attr-defined]
                rest = {id(t): x for t, x in zip(hits, mine)} if len(hits) == len(mine) else {}
                takes = [replace(t, notes=sorted(t.notes + rest.get(id(t), []))) for t in hits]
            found = composer._order([*found, *(t for t in takes if t.notes)])
            if found and found[0].ok and any(t.ok and _heard(want, t.notes, old) for t in found):
                break
            self._check_cancel()  # type: ignore[attr-defined]
        found.sort(key=lambda t: (not t.ok, not _heard(want, t.notes, old)))  # 說要簡單，第一個就要真的比原來簡單
        if want == "simpler" and found and not _heard(want, found[0].notes, old):
            found[0] = replace(found[0], notes=_thinned(found[0].notes, max(2, round(len(old) * 0.7)), beats))
        out: list[Take] = []
        for t in found:  # 好的都留；不夠兩個時，次好的也給使用者換換看
            if (t.ok or len(out) < 2) and all({(n.start, n.pitch) for n in t.notes} != {(n.start, n.pitch) for n in o.notes} for o in out):
                out.append(t)
        return out[:MUSIC_SLOTS]

    def _voiced(
        self, m: EditModel, rec: dict[str, Any], song: Song, cast: dict[str, Instrument], base: list[Note], fresh: list[Note], spot: Spot, tracks: list[str]
    ) -> list[list[Any]]:
        """新寫的音配上力度和時間感：放在整首裡一起算，才跟前後一樣大聲。回傳 [軌, 起點, 長度, 音高, 力度]。"""
        every = sorted(base + fresh)
        parts = []
        for i, s in enumerate(song.sections):
            a = song.start_bar(i) * song.beats
            parts.append([replace(n, start=round(n.start - a, 4)) for n in every if a <= n.start < a + s.bars * song.beats])
        played = perform(song, parts)
        state = (rec.get("ui") or {}).get("song") or {}
        if any(s.solo for s in song.sections):
            played = touch(song, played, self._solo_tunes(state))  # type: ignore[attr-defined]
        steady = {(n.program, n.pitch, round(n.start, 3)): n.vel for n in played}
        late = {}
        for n in loosen(song, played):
            late.setdefault((n.program, n.pitch, round(on_grid(n.start, song.bpm), 3)), n)
        back = {i.program: t for t, i in cast.items()}
        out = []
        for n in fresh:
            k = (n.program, n.pitch, round(n.start, 3))
            x = late.get(k)
            start = x.start if x else n.start
            out.append([back[n.program], round(start * m.tpb), max(1, round(n.dur * m.tpb) - 4), n.pitch, x.vel if x else steady.get(k, 80)])
        return out

    @staticmethod
    def _lay(m: EditModel, version: list[list[Any]]) -> list[int]:
        return [m.add_note(tid, start, pitch, dur, vel) for tid, start, dur, pitch, vel in version]

    def _ride(self, m: EditModel, rec: dict[str, Any], song: Song, cast: dict[str, Instrument], spot: Spot, tracks: list[str]) -> None:
        """改過的地方，踏板和長音的漸強漸弱也要跟著新的音。只有原本就有的才重畫。"""
        from eunomos.ai.perform import Played

        now = sorted(Played(n.start / m.tpb, n.dur / m.tpb, n.pitch, cast[t].program, n.vel) for t in tracks for n in m.notes(t))
        t0, t1 = round(spot.a * m.tpb), round(spot.b * m.tpb)
        for which, by in {11: swells(now, song.bpm), 64: pedals(now, song.beats)}.items():
            for t in tracks:
                if which in controls.used(m, t) and cast[t].program in by:
                    controls.clear(m, t, which, t0, t1)
                    pts = [(round(x * m.tpb), v) for x, v in by[cast[t].program] if t0 <= round(x * m.tpb) < t1]
                    if pts:
                        controls.put(m, t, which, pts)

    # ───────────── song swap ─────────────
    def _song_swap(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """剛才那幾小節換成另一個版本。你後來又動過的音不會被換掉。"""
        self._need(a, 0, 1, "song swap [第幾個版本]")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            redo = (rec.get("ui") or {}).get("redo")
            if not redo:
                raise EditError("還沒有請 AI 改過哪幾小節")
            takes, now = redo["takes"], redo["chosen"]
            k = self._int(a[0], "版本") - 1 if a else (now + 1) % len(takes)  # type: ignore[attr-defined]
            if not 0 <= k < len(takes):
                raise EditError(f"那幾小節有 {len(takes)} 個版本")
            gone = 0
            for tid in redo["tracks"]:
                laid = {(x[1], x[3]) for x in takes[now] if x[0] == tid}
                ids = [n.id for n in m.notes(tid) if (n.start, n.pitch) in laid and not n.own] if tid in m.groups else []
                gone += m.delete_notes(tid, ids) if ids else 0
            if gone < len(takes[now]) / 2:
                raise EditError("那幾小節後來又改過很多，換不回去了。再請 AI 改一次就好")
            redo["chosen"] = k
            return f"{redo['where']}換成第 {k + 1} 個版本（共 {len(takes)} 個）", {
                "redo": {"versions": len(takes), "chosen": k + 1}, "ids": self._lay(m, takes[k]), "track": redo["tracks"][0]}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    @property
    def redo_versions(self) -> tuple[int, int]:
        """剛才改的那幾小節（現在第幾個版本，共幾個）；沒有就是 (0, 0)。"""
        d = ((self.recipe or {}).get("ui") or {}).get("redo")
        return (d["chosen"] + 1, len(d["takes"])) if d else (0, 0)

    # ───────────── song ask ─────────────
    def _song_ask(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """選好的地方用說的改。語言模型只決定做什麼，選到哪裡由使用者決定。"""
        m, rec = self._ensure_model(), self.recipe  # type: ignore[attr-defined]
        assert rec is not None
        spot, rest = self._spot(m, rec, a, ASK_USAGE)
        said = " ".join(rest).strip()
        if not said:
            raise EditSyntaxError(f"用法：{ASK_USAGE}")
        song, cast = self._cast(m, rec)
        t0, t1 = round(spot.a * m.tpb), round(spot.b * m.tpb)
        picked = {t: spot.ids or m.select_range(t, t0, t1) for t in spot.tracks}
        here = sorted((n for t, ids in picked.items() for n in m.notes(t) if n.id in set(ids)), key=lambda n: n.start)
        who = "、".join(cast[t].name for t in spot.tracks if t in cast)
        names = " ".join(pitch_name(n.pitch) for n in here[:24]) or "沒有音"
        self._steps = (0, 1)
        lm = self.runtime.language()  # type: ignore[attr-defined]
        self._song_says("正在聽你說的話")  # type: ignore[attr-defined]
        wants, say = refine(lm, said, f"{who}，{spot.bars(song.beats)}" + (f"裡的 {len(here)} 個音" if spot.ids else ""), names)
        lines = self._retouch_lines(m, a, spot, picked, wants)
        done, depth = [], len(self._undo_stack)  # type: ignore[attr-defined]
        self._ai_hands = True
        try:
            for line in lines:
                done.append(self.execute_command(parse_command_line(line)))  # type: ignore[attr-defined]
        except Exception:  # 要嘛全部做完，要嘛像沒說過一樣
            while len(self._undo_stack) > depth:  # type: ignore[attr-defined]
                self.execute_command(parse_command_line("undo"))  # type: ignore[attr-defined]
            raise
        finally:
            self._ai_hands = False
        if not lines:
            say = say if any(w.do == "talk" for w in wants) and say else "這句話我沒有改到任何東西。可以說想要變成怎樣，例如「簡單一點」「往上走」「輕一點」"
        last = next(((r.data or {}) for r in reversed(done) if (r.data or {}).get("redo")), {})
        return self._done(cmd, say if not lines else "好了", say=say if not lines else "", steps=lines, then=done,  # type: ignore[attr-defined]
                          **({"redo": last["redo"]} if last else {}))

    @staticmethod
    def _retouch_lines(m: EditModel, a: list[str], spot: Spot, picked: dict[str, list[int]], wants: list[Wanted]) -> list[str]:
        """動作 → 指令。先重寫，其他的再用在新寫好的音上。"""
        lines: list[str] = []
        write = next((w.do for w in wants if w.do in WRITES), None)
        if write:
            where = f"ids {a[2]}" if spot.ids else a[1]
            lines.append(f"song redo {quote(a[0])} {where}{'' if write == 'rewrite' else ' ' + write}")
        span = f"{m.format_position(round(spot.a * m.tpb))}-{m.format_position(round(spot.b * m.tpb))}"
        for t, ids in picked.items():
            if not ids and not write:
                continue
            q = quote(t)
            who = f"range {span}" if write or not spot.ids else f"ids {','.join(map(str, ids))}"
            if write and not spot.ids and t not in spot.tracks:
                continue
            listed = " ".join(map(str, ids))
            for w in wants:
                x = max(1, min(5, abs(w.amount) or 2))
                if w.do in WRITES or w.do == "talk":
                    continue
                if w.do in ("pitch", "remove"):
                    if write:  # 新寫的音還沒有編號；往上往下交給重寫那一步
                        continue
                    by = max(-24, min(24, w.amount))
                    if w.do == "remove":
                        lines.append(f"note del {q} {listed}")
                    elif by:
                        lines.append(f"note move {q} {listed} +0 {by:+d}")
                    continue
                if w.do in ("louder", "softer"):
                    lines.append(f"note push {q} {who} {8 * x if w.do == 'louder' else -8 * x}")
                    continue
                now = [m.get(t, i).vel for i in ids] if ids and not write else []
                mean = sum(now) / len(now) if now else 75
                tool = {
                    "grow": f"ramp {round(mean * 0.75)} {min(120, round(mean * 1.35))}", "fade": f"ramp {round(mean)} {max(20, round(mean * 0.45))}", "accent": f"accent {x}", "even": f"accent {-x}", "legato": "legato",
                    "short": f"gate {90 - 12 * x}", "breathe": "breathe 0.5", "human": f"humanize {5 + 3 * x} {3 + 2 * x}",
                    "swing": f"swing 1/8 {52 + 3 * x}", "arpeggio": "arp 1/16 up", "slower": "stretch 2", "faster": "stretch 0.5", "scale": "snap",
                }.get(w.do)
                if w.do == "straight":
                    lines.append(f"quantize {q} 1/16 range {span}")
                elif tool:
                    name, _, tail = tool.partition(" ")
                    lines.append(f"note {name} {q} {who} {tail}".strip())
        return lines
