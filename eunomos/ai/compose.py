"""把計畫寫成音符。

流程固定，內容不固定：先自由寫幾段多樂器草稿，從中選出主題；之後每一段都讓模型「聽著」主題和上一段的
結尾繼續寫，寫好幾個版本再挑。程式不提供任何旋律、和弦進行或節奏型。
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable

from .amt import Event, MusicModel, Part, Voice, beat_units, grid, lengths, snap
from .ear import hear_all
from .instruments import BY_PROGRAM, DRUMS, INSTRUMENTS, Instrument
from .plan import RELATIONS, Section, Song
from .pulse import breaths, connect, groove_of, roles, triplets
from .score import Note, Report, examine, kinship, lead_line, liking
from .sung import EVERY, spans, statements
from .taste import Taste

SKETCH_BARS = 8
# 強度 → （半拍、四分之一拍、三連音位置的偏好，疊音的代價）：只調疏密，不決定音
DENSITY = {
    1: (-1.6, -4.0, -4.0, 1.8), 2: (-0.9, -3.0, -3.0, 1.3), 3: (-0.4, -2.0, -2.5, 0.9),
    4: (0.0, -1.0, -2.0, 0.6), 5: (0.0, -0.4, -1.6, 0.3),
}
HABIT = {1: 0.7, 2: 0.8, 3: 0.9, 4: 1.0, 5: 1.0}  # 強度 → 多想重複自己的節奏
TAIL_BARS = 4  # 寫下一段時，模型聽得到上一段的最後幾小節
ABSENT = 3.0  # 計畫裡的樂器整段沒出聲，要扣多少分
DRUM_HITS = {1: 0.8, 2: 1.4, 3: 2.2, 4: 2.8, 5: 3.4}  # 強度 → 鼓手平均一拍打幾下
DRUM_BARS = {1: 0.0, 2: 0.3, 3: 0.75, 4: 0.85, 5: 0.9}  # 強度 → 至少多少小節要有鼓
HOLE = "中間整個停住"
LISTEN_TO = 3  # 每一批只把排在最前面的幾個送去聽


@dataclass
class Take:
    """一段音樂的一個版本。音符的起點從這一段的開頭算。"""

    notes: list[Note]
    lead: int
    seed: int
    surprise: float = 0.0
    report: Report = field(default_factory=Report)
    rank: float = 0.0
    kin: float | None = None
    bars: int = SKETCH_BARS

    @property
    def ok(self) -> bool:
        return not self.report.faults

    @property
    def features(self) -> dict[str, float]:
        return {**self.report.numbers, "surprise": self.surprise}


class Composer:
    def __init__(
        self, model: MusicModel, slots: int = 4, progress: Callable[[str], None] | None = None, taste: Taste | None = None
    ) -> None:
        self.model = model
        self.slots = slots
        self.taste = taste
        self.progress = progress or (lambda _t: None)
        self.sung: list[Note] = []  # 使用者給的旋律；有的話，每一段都從它發展
        self.lines: dict[int, list[Note]] = {}  # 第幾段（0 起算）要唱使用者的哪幾句
        self.own: dict[int, list[Note]] = {}  # 第幾段（0 起算）裡使用者自己改過的音，一個都不動

    # ───────────── 主題草稿 ─────────────
    def sketches(self, song: Song, count: int, first_seed: int, players: list[str] | None = None,
                 bars: int = SKETCH_BARS, energy: int = 3) -> list[Take]:
        """自由寫幾段草稿。旋律和伴奏一起寫，因為模型單獨寫旋律時會很機械。"""
        players = players or self._sketch_players(song)
        sec = Section("草稿", bars, energy, players, players[0], "theme")
        jobs = [(_parts(song, sec, 0.0, seed, third=seed % 3 == 0), []) for seed in range(first_seed, first_seed + count)]
        takes = self._run(song, sec, jobs, [])
        for t in takes:
            t.bars = bars
        return self._sorted(takes, song, sec, None)

    def develop(self, song: Song, melody: list[Note], count: int, first_seed: int) -> list[Take]:
        """從哼出來的旋律長出完整的主題：旋律一個音都不改，由模型配上伴奏，再接著把後面的句子唱完。"""
        players = self._sketch_players(song)
        lead = INSTRUMENTS[players[0]]
        end = math.ceil(max(n.end for n in melody) / song.beats - 1e-6)  # 哼了幾小節
        bars = min(16, max(SKETCH_BARS, 2 * end if end <= 4 else end))
        sec = Section("動機", bars, 3, players, players[0], "theme")
        jobs = []
        for seed in range(first_seed, first_seed + count):
            # 哼得很短：中間換個樣子再說一次，主題才記得住；原本那一次一個音都不改
            more = statements(melody, song, sec, seed, max(EVERY, end)) if end <= EVERY else []
            sung = _revoice([Note(n.start, n.dur, n.pitch, lead.program) for n in [*melody, *more]], lead)
            part = _continue(_parts(song, sec, 0.0, seed, third=triplets(melody)), lead.program, end * song.beats, song.bpm)
            jobs.append((_leave_room(part, lead.program, spans(sung), song.bpm), sung))
        takes = self._run(song, sec, jobs, [])
        for t, (_, sung) in zip(takes, jobs):
            t.notes, t.bars = sorted(_give_way(t.notes, sung) + sung), bars
        return self._sorted(takes, song, sec, None)

    @staticmethod
    def _sketch_players(song: Song) -> list[str]:
        tonal = [k for k in song.palette if k != "drums"]
        leads = [s.lead for s in song.sections if s.relation == "theme"] or [s.lead for s in song.sections] or tonal
        rest = sorted((k for k in tonal if k != leads[0]), key=lambda k: -INSTRUMENTS[k].poly)
        return [leads[0], *rest[:2]]

    # ───────────── 段落 ─────────────
    def section(
        self, song: Song, index: int, theme: Take, before: list[Note], count: int, first_seed: int,
        keep: list[Note] | None = None, rewrite: list[str] | None = None,
    ) -> list[Take]:
        """寫一段的幾個版本，好的在前面。

        before：這一段之前已經定下來的全曲音符（起點從曲首算）。
        keep：這一段要保留的音符（起點從段落開頭算）；rewrite：只重寫這些樂器。
        """
        sec = song.sections[index]
        t0 = song.start_bar(index) * song.beats
        given = list(keep or [])
        mine = keep is None and index in self.lines  # 這一段唱使用者的句子，一個音都不改
        if mine:
            line = _revoice(self.lines[index], INSTRUMENTS[sec.lead], sings=True)
        else:
            line = self._theme_line(theme, sec, song) if keep is None and sec.relation in ("theme", "return") else []
        if rewrite == ["drums"]:
            return self._drummer(song, index, theme, before, [Take(given, INSTRUMENTS[sec.lead].program, 0, bars=sec.bars)] * count, first_seed)
        players = rewrite or list(sec.players)
        own = [n for n in self.own.get(index, []) if n.program in {INSTRUMENTS[k].program for k in players}]
        past, heard = self._memory(song, sec, theme, before, t0)
        groove = {} if sec.relation == "contrast" else groove_of(heard, song.beats)
        third = triplets(theme.notes)
        lead = INSTRUMENTS[sec.lead].program
        # 主題段把主題唱完，再自己走下去；主題回來時只唱開頭，後面要有新的東西。旋律從頭到尾都有人唱
        openings: list[list[Note]] = [[]]
        if mine:
            openings = [line]
        elif line:
            head = self._theme_head(theme, sec, song)
            half = [n for n in line if n.start < max(2, min(theme.bars, sec.bars) // 2) * song.beats]
            openings = [line] if sec.relation == "theme" else [head or half, half]
        elif keep is None and sec.relation == "develop" and sec.lead in players:  # 另一半的版本完全自由
            openings = [self._theme_head(theme, sec, song), []]
        # 獨奏的主題段，又剛好唱得完：一個版本照原樣，其他的唱完第一句再自己走下去，才有得選
        whole = line and line[-1].end > (sec.bars - 1) * song.beats
        alone = []
        if sec.relation == "theme" and not mine and whole and players == [sec.lead]:
            alone = [Take(overlay(line, own), lead, first_seed, bars=sec.bars)]
            openings = [head]
        jobs, starts = [], []
        growing = keep is None and self.sung and not mine and sec.lead in players and sec.relation != "theme"
        for i in range(count):
            part = _parts(song, sec, t0, first_seed + i, players, third, groove)
            opening = openings[i % len(openings)]
            if growing:  # 動機一直換樣子回來，中間讓模型接著唱
                first = opening if sec.relation == "return" else []
                at = math.ceil(max((n.end for n in first), default=0.0) / song.beats / EVERY - 1e-6) * EVERY
                more = statements(self.sung, song, sec, first_seed + i, at) if at <= max(0, sec.bars - 3) else []
                opening = first + _revoice(more, INSTRUMENTS[sec.lead], sings=True)
                part = _leave_room(part, lead, spans(_shift(opening, t0)), song.bpm)
            if opening:
                part = _continue(part, lead, t0 + (spans(opening)[0][1] if growing else max(n.end for n in opening)), song.bpm)
                if whole and opening is line:
                    part = replace(part, voices={p: v for p, v in part.voices.items() if p != lead})
            for p in {n.program for n in own}:
                if BY_PROGRAM[p].poly == 1:  # 一次只能出一個音的樂器，使用者的音在響的時候讓開
                    part = _leave_room(part, p, spans(_shift([n for n in own if n.program == p], t0)), song.bpm)
            starts.append(given + overlay(opening, own))
            jobs.append((part, _shift(starts[-1], t0)))
        takes = self._run(song, sec, jobs, past, t0)
        for t, start in zip(takes, starts):
            t.notes = overlay((_give_way(t.notes, [n for n in start if n.program == lead]) if growing else t.notes) + start, own)
        return self._sorted(alone + takes, song, sec, theme, fixed=mine or bool(rewrite) and sec.lead not in rewrite,
                            own=max(n.end for n in line) if mine else 0.0)

    def with_counter(
        self, song: Song, index: int, theme: Take, before: list[Note], count: int, first_seed: int, best: int = 2
    ) -> list[Take]:
        """先寫旋律和伴奏，再請一件單音樂器聽著它們加一條對旋律，這樣它才會有自己的走向。"""
        sec = song.sections[index]
        if "drums" in sec.players:  # 鼓手最後才進來，聽著大家打，才跟得上低音和旋律，也不會跟別人搶位置
            band = replace(sec, players=[k for k in sec.players if k != "drums"])
            quiet = replace(song, sections=[band if s is sec else s for s in song.sections])
            bases = self.with_counter(quiet, index, theme, before, count, first_seed, best)
            good = [t for t in bases if t.ok] or bases
            return self._drummer(song, index, theme, before, (good * count)[:count], first_seed + 500)
        singer = next((k for k in reversed(sec.players) if k != sec.lead and INSTRUMENTS[k].poly == 1 and _sings(k)), None)
        others = [k for k in sec.players if k != singer]
        if singer is None or len(others) < 2 or sec.energy < 2 or song.complexity < 0.4:
            return self.section(song, index, theme, before, count, first_seed)
        smaller = replace(song, sections=[replace(s, players=others) if s is sec else s for s in song.sections])
        bases = [t for t in self.section(smaller, index, theme, before, count, first_seed) if t.ok][:best]
        if not bases:
            return self.section(song, index, theme, before, count, first_seed)
        out: list[Take] = []
        for i, base in enumerate(bases):
            out += self.section(song, index, theme, before, max(2, count // best), first_seed + 100 * (i + 1),
                                keep=base.notes, rewrite=[singer])
        return self._order(out)

    def _drummer(
        self, song: Song, index: int, theme: Take, before: list[Note], bases: list[Take], first_seed: int
    ) -> list[Take]:
        """其他人都寫好了，鼓手聽著整段打。上一段的鼓怎麼打，這一段就從那裡接下去。"""
        sec = song.sections[index]
        t0 = song.start_bar(index) * song.beats
        past, _ = self._memory(song, sec, theme, before, t0)
        bar = song.beats
        last = [n for n in before if n.program == DRUMS and n.start >= t0 - 8 * bar]
        groove = groove_of(last, bar) if last and sec.relation != "contrast" else {}
        own = [n for n in self.own.get(index, []) if n.program == DRUMS]
        jobs = []
        for i, base in enumerate(bases):
            part = _parts(song, sec, t0, first_seed + i, ["drums"], triplets(base.notes), groove)
            half, quarter = (0.0, -1.2) if sec.energy >= 3 else (-0.8, -2.5)
            fine = {False: (quarter, None), True: (None, quarter)}[triplets(base.notes)]
            jobs.append((replace(
                part, budget=DRUM_HITS[sec.energy], crowd=0.2, push=0.5 * sec.energy, temperature=min(part.temperature, 0.95),
                onsets=grid(song.bpm, t0, sec.bars * bar, half, *fine, bar, 1.6),
            ), _shift(sorted(base.notes + own), t0)))
        takes = self._run(song, sec, jobs, past, t0)
        for t, base in zip(takes, bases):
            t.surprise = base.surprise or t.surprise
            t.notes = overlay(t.notes + base.notes, own)
        return self._sorted(takes, song, sec, theme, fixed=True)

    # ───────────── 只改幾小節 ─────────────
    def patch(
        self, song: Song, sec: Section, bar0: int, span: tuple[float, float], bases: list[list[Note]], old: list[Note],
        rewrite: list[str], first_seed: int, lift: int = 0,
    ) -> list[Take]:
        """只重寫 span（曲首算起的拍）裡的幾件樂器，前後和其他人都照舊。

        sec：這幾小節的樣子，從第 bar0 小節（0 起算）開始；bases：每個版本裡不動的全曲音符；old：原本在那裡、要換掉的音；
        lift：想往高（正）或往低（負）幾個半音。回傳的音符從曲首算，只有新寫的。
        """
        t0, (a, b) = bar0 * song.beats, span
        unit = beat_units(song.bpm)
        programs = {INSTRUMENTS[k].program for k in rewrite}
        near = [n for n in bases[0] + old if t0 - 8 * song.beats <= n.start < b + 8 * song.beats]
        mine = {p: [n for n in near if n.program == p] or [n for n in bases[0] + old if n.program == p] for p in programs}
        jobs, past = [], []
        for i, base in enumerate(bases):
            part = _parts(song, sec, t0, first_seed + i, rewrite, triplets([replace(n, start=n.start % song.beats) for n in near]),
                          groove_of([n for n in base if n.program in programs and t0 - 8 * song.beats <= n.start < t0], song.beats))
            voices = {}
            for p, v in part.voices.items():
                if p != DRUMS and mine[p]:  # 留在這一軌原本的音域附近，才接得起來
                    low, high = min(n.pitch for n in mine[p]) - 4 + lift, max(n.pitch for n in mine[p]) + 4 + lift
                    fit = tuple(x for x in v.pitches if low <= x <= high)
                    if len(fit) >= 5:
                        v = replace(v, pitches=fit, colour=tuple(x for x in v.colour if low <= x <= high))
                voices[p] = replace(v, since=round(a * unit), rests=v.rests if sec.bars > 2 else ())
            part = replace(part, end=round(b * unit) - 1, voices=voices)
            here = [n for n in base if a <= n.start < b]
            for p in programs:
                if BY_PROGRAM[p].poly == 1:
                    part = _leave_room(part, p, spans([n for n in here if n.program == p]), song.bpm)
            tune = [n for n in base if n.program == part.leader and a - 8 * song.beats <= n.start < a]
            jobs.append((part, sorted(set(tune + [n for n in base if a <= n.start < b + 2 * song.beats]))))
            past = _events([n for n in base if a - 12 * song.beats <= n.start < a], song.bpm)
        takes = self._run(song, sec, jobs, past)
        was = {(n.start, n.pitch, n.program) for n in old}
        for t, base in zip(takes, bases):
            fresh = [replace(n, dur=round(min(n.dur, b - n.start), 4)) for n in t.notes if a <= n.start < b - 1e-6]
            after = [n for n in base if n.program in programs and a <= n.start]
            t.notes = [n for n in overlay(fresh + after, after) if n not in set(after)]
            self._seam(t, song, sec, base, (a, b), programs)
            if was and {(n.start, n.pitch, n.program) for n in t.notes} == was:
                t.report.faults.append("和原來一樣")
        return self._order(takes)

    def _seam(self, t: Take, song: Song, sec: Section, base: list[Note], span: tuple[float, float], programs: set[int]) -> None:
        """連前後兩小節一起看：接得順不順、有沒有撞在一起、有沒有人整段沒出聲。"""
        (a, b), bar = span, song.beats
        first = max(0, int(a // bar) - 2)
        last = max(first + 4, math.ceil(b / bar) + 1)
        every = sorted([n for n in base if first * bar <= n.start < last * bar] + t.notes)
        t.report = examine(every, t.lead, bar, first * bar, last - first)
        hard = ("半音碰撞太多", "旋律跳得太遠")
        t.report.faults = [x for x in t.report.faults if x in hard]
        if not t.notes:
            t.report.faults.append("沒有音符")
        if _nobody(_shift([n for n in every if n.end > a], -a), b - a) > 1.25 * bar:
            t.report.faults.append(HOLE)
        t.rank = liking(t.report, t.surprise, [t.surprise], None, 0.0, song.complexity) if t.report.numbers else -9.0
        for p in programs - {DRUMS}:
            line = lead_line([n for n in every if n.program == p], p)
            t.rank -= sum(0.25 * max(0, abs(y.pitch - x.pitch) - 9) for x, y in zip(line, line[1:]) if x.start < a <= y.start or x.start < b <= y.start)
        t.rank -= ABSENT * len(programs - {n.program for n in t.notes}) / len(programs)

    @staticmethod
    def _theme_line(theme: Take, sec: Section, song: Song) -> list[Note]:
        """主題的旋律，換給這一段的主角；音域放不下就整條移八度。"""
        line = [n for n in lead_line(theme.notes, theme.lead) if n.start < sec.bars * song.beats]
        return _revoice(line, INSTRUMENTS[sec.lead], sec.move, sings=True)

    @staticmethod
    def _theme_head(theme: Take, sec: Section, song: Song) -> list[Note]:
        """主題的第一句：到第一個換氣的地方，最多兩小節，而且不超過這一段的三分之一。"""
        line = lead_line(theme.notes, theme.lead)
        limit = min(2, sec.bars / 3) * song.beats
        head: list[Note] = []
        for n in line:
            if n.start >= limit or (len(head) >= 3 and n.start - head[-1].end >= 1.0):
                break
            head.append(n)
        return _revoice(head, INSTRUMENTS[sec.lead], sec.move, sings=True) if len(head) >= 3 else []

    @staticmethod
    def _memory(song: Song, sec: Section, theme: Take, before: list[Note], t0: float) -> tuple[list[Event], list[Note]]:
        """模型寫這一段時記得的東西：主題，接著是上一段的結尾。

        模型只會繼續用它聽過的樂器，所以主題先換成這一段的編制再給它聽：主角唱旋律，其他人分伴奏。
        也回傳換好編制的主題，每件樂器從那裡接過自己的節奏。
        """
        lead = INSTRUMENTS[sec.lead]
        rest = [INSTRUMENTS[k] for k in sec.players if k != sec.lead]
        parts: dict[int, list[Note]] = {}
        for n in theme.notes:
            parts.setdefault(n.program, []).append(n)
        heard = _revoice(parts.pop(theme.lead, []), lead, sec.move, sings=True)
        # 主題回來時不給它聽原本的伴奏，逼它想一套新的和聲
        fresh = sec.relation == "return" and song.complexity >= 0.4
        backing = [] if fresh else [p for p in parts if p != DRUMS]
        for i, inst in enumerate(x for x in rest if x.program != DRUMS):
            if backing:
                heard += _revoice(_thin(parts[backing[i % len(backing)]], inst.poly, low=i % 2 == 1), inst, sec.move)
        tail_len = min(TAIL_BARS * song.beats, t0)
        tail = [n for n in before if n.start >= t0 - tail_len]
        return _events(_shift(heard, t0 - tail_len - theme.bars * song.beats) + tail, song.bpm), heard

    # ───────────── 共用 ─────────────
    def _run(
        self, song: Song, sec: Section, jobs: list[tuple[Part, list[Note]]], past: list[Event], t0: float = 0.0
    ) -> list[Take]:
        """jobs：每個版本要寫的內容，以及那個版本裡已經定下來的音符（起點從曲首算）。"""
        # 主題的記憶放在這一段之前，第一段時會是負的時間，所以整體往後移
        lift = -min((e.time for e in past), default=0)
        lift = max(0, lift)
        past = [Event(e.time + lift, e.dur, e.pitch, e.program) for e in past]
        lead = INSTRUMENTS[sec.lead].program

        def one(job: tuple[int, tuple[Part, list[Note]]]) -> Take:
            i, (part, given) = job
            others = [Event(e.time + lift, e.dur, e.pitch, e.program) for e in _events(given, song.bpm)]
            p = replace(part, start=part.start + lift, end=part.end + lift,
                        onsets={t + lift: w for t, w in part.onsets.items()},
                        voices={k: replace(v, since=v.since + lift if v.since else 0, rests=tuple((a + lift, b + lift) for a, b in v.rests))
                                for k, v in part.voices.items()})
            w = self.model.write(p, past, others, i % self.slots)
            notes = [
                Note(round(snap(e.time - lift, song.bpm) - t0, 4), round(max(0.25, snap(e.dur + 1, song.bpm)), 4), e.pitch, e.program)
                for e in w.events
            ]
            kinds = {p: v.kind for p, v in part.voices.items()}
            notes = connect(notes, kinds, {p for p, v in part.voices.items() if v.poly == 1})
            self.progress(f"「{sec.name}」寫好第 {i + 1} 個版本")
            return Take(sorted(set(notes)), lead, part.seed, sum(w.surprise) / max(1, len(w.surprise)), bars=sec.bars)

        with ThreadPoolExecutor(self.slots) as ex:
            return list(ex.map(one, enumerate(jobs)))

    def _sorted(self, takes: list[Take], song: Song, sec: Section, theme: Take | None, fixed: bool = False, own: float = 0.0) -> list[Take]:
        """好的在前面。排在最前面的幾個再請音樂模型聽一遍，聽起來不對勁的往後放。

        own：使用者自己的句子唱到第幾拍。

        fixed：這次沒有寫旋律，旋律的毛病不能算在這些版本頭上。"""
        self._judge(takes, song, sec, theme)
        if fixed:
            for t in takes:
                t.report.faults = [x for x in t.report.faults if not x.startswith("旋律")]
        if self.sung and (own or not fixed):  # 使用者自己停的不算，只看模型接著唱的地方
            for t in takes:
                if _silence([n for n in lead_line(t.notes, t.lead) if n.end >= own], sec.bars * song.beats) > 1.25 * song.beats:
                    t.report.faults.append("旋律停太久")
        first = [t for t in self._order(takes) if t.ok][:LISTEN_TO]
        for t, h in zip(first, hear_all(self.model, [_events(t.notes, song.bpm) for t in first], self.slots)):
            if h.verdict:
                t.report.faults.append(h.verdict)
        return self._order(takes)

    @staticmethod
    def _order(takes: list[Take]) -> list[Take]:
        return sorted(takes, key=lambda t: (not t.ok, -t.rank))

    def _judge(self, takes: list[Take], song: Song, sec: Section, theme: Take | None) -> None:
        line = lead_line(theme.notes, theme.lead) if theme else []
        for t in takes:
            t.report = examine(t.notes, t.lead, song.beats, 0.0, sec.bars)
            hit = {int(n.start // song.beats) for n in t.notes if n.program == DRUMS}
            if "drums" in sec.players and len(hit) < DRUM_BARS[sec.energy] * sec.bars:
                t.report.faults.append("鼓斷斷續續")
            if _nobody(t.notes, (sec.bars - 1) * song.beats) > 1.25 * song.beats:  # 最後一小節可以留給尾音
                t.report.faults.append(HOLE)
            t.kin = kinship(lead_line(t.notes, t.lead), line) if line else None
        pool = [t.surprise for t in takes if t.ok] or [t.surprise for t in takes]
        for t in takes:
            t.rank = liking(t.report, t.surprise, pool, t.kin, RELATIONS[sec.relation], song.complexity) if t.report.numbers else -9.0
            heard = {n.program for n in t.notes}
            t.rank -= ABSENT * sum(INSTRUMENTS[k].program not in heard for k in sec.players) / len(sec.players)
            if self.taste and t.ok:
                t.rank += self.taste.score(t.features, [x.features for x in takes if x.ok])


def _parts(
    song: Song, sec: Section, t0: float, seed: int, players: list[str] | None = None, third: bool = False,
    groove: dict[int, dict[int, float]] | None = None,
) -> Part:
    """third：細的節奏用三連音還是十六分音符。一首歌只用一種，兩種混在一起就聽不出拍子。"""
    scale = song.scale(sec)
    outside = set(range(12)) - scale
    rich = song.complexity
    unit = beat_units(song.bpm)
    jobs = roles(sec.players, sec.lead, sec.energy, seed)
    voices = {}
    for k in players or sec.players:
        inst = INSTRUMENTS[k]
        poly = max(1, min(inst.poly, sec.energy + 1 + round(2 * rich)))
        shy = 4.0 - 3.2 * rich
        if k == sec.lead:  # 有人伴奏時主角只唱單音；獨奏時可以自己配和弦
            poly = 1 if len(sec.players) > 1 else min(inst.poly, 3 + round(rich))
            shy += 0.8
        colour = () if inst.program == DRUMS else tuple(p for p in range(inst.low, inst.high + 1) if p % 12 in outside)
        job, rests = jobs[k], ()
        if k == sec.lead or (inst.poly == 1 and job.kind != "floor"):  # 唱的人要換氣，每個人換氣的地方不同
            pauses = breaths(sec.bars, song.beats, song.bpm, sec.energy, seed + 97 * list(sec.players).index(k))
            rests = tuple((round((t0 + a) * unit), round((t0 + b) * unit)) for a, b in pauses)
        reach = inst.pitches(scale)
        if k == sec.lead and inst.program != DRUMS:  # 旋律放在這件樂器唱得最清楚的地方，太低會變成低音的線
            floor = min(60, inst.high - 19)
            reach, colour = tuple(p for p in reach if p >= floor), tuple(p for p in colour if p >= floor)
        voices[inst.program] = Voice(reach, poly, colour, shy, 0, job.kind, job.off, job.weak, job.run, rests)
    length = sec.bars * song.beats
    half, quarter, triple, crowd = DENSITY[sec.energy]
    ease = 1.6 * rich
    fine = rich >= 0.3 or sec.energy >= 4
    quarter = min(0.0, quarter + ease) if fine and not third else None
    triple = min(0.0, triple + ease) if fine and third else None
    return Part(
        start=round(t0 * unit), end=round((t0 + length) * unit) - 1, voices=voices,
        onsets=grid(song.bpm, t0, length, min(0.0, half + ease / 2), quarter, triple, song.beats, 1.3),
        crowd=max(0.0, crowd - 0.3 * rich),
        durations=lengths(song.bpm, song.beats * 1.5, quarter is not None, triple is not None),
        temperature=0.92 + 0.16 * song.adventurous, top_p=0.94 + 0.04 * song.adventurous, seed=seed,
        max_notes=int(length * 9), beat=unit, beats=song.beats, budget=1.5 + 0.6 * sec.energy + 1.5 * rich, habit=HABIT[sec.energy], groove=groove or {},
        leader=INSTRUMENTS[sec.lead].program,
    )


def _continue(part: Part, program: int, beat: float, bpm: float) -> Part:
    """這件樂器前面已經有音了，從 beat（曲首算起）才開始寫。"""
    v = part.voices.get(program)
    if v is None:
        return part
    return replace(part, voices={**part.voices, program: replace(v, since=round(beat * beat_units(bpm)))})


def _leave_room(part: Part, program: int, taken: list[tuple[float, float]], bpm: float) -> Part:
    """這幾段時間（曲首算起的拍）已經有使用者的動機，這件樂器先讓開。"""
    v = part.voices.get(program)
    if v is None or not taken:
        return part
    unit = beat_units(bpm)
    rests = tuple(sorted([*v.rests, *((round(a * unit), round(b * unit) - 1) for a, b in taken)]))
    return replace(part, voices={**part.voices, program: replace(v, rests=rests)})


def _give_way(notes: list[Note], given: list[Note]) -> list[Note]:
    """模型寫的長音不能壓到已經定下來的動機。"""
    if not given:
        return notes
    taken, program, out = spans(given), given[0].program, []
    for n in notes:
        if n.program == program:
            if any(a <= n.start < b for a, b in taken):
                continue
            n = replace(n, dur=min([n.dur, *(a - n.start for a, _ in taken if a > n.start)]))
        out.append(n)
    return out


def overlay(notes: list[Note], own: list[Note]) -> list[Note]:
    """把使用者自己的音放上去：同一件樂器同一時間撞到的，讓給使用者的。"""
    out = set(own)
    for n in notes:
        mine = [o for o in own if o.program == n.program]
        if BY_PROGRAM[n.program].poly > 1:
            mine = [o for o in mine if o.pitch == n.pitch]
        if any(o.start - 1e-6 <= n.start < o.end - 1e-6 for o in mine):
            continue
        stop = min((o.start for o in mine if o.start > n.start), default=n.end)
        out.add(replace(n, dur=round(min(n.dur, stop - n.start), 4)))
    return sorted(out)


def _silence(line: list[Note], end: float) -> float:
    """旋律最長停了幾拍，開頭和結尾不算。"""
    line = [n for n in line if n.start < end]
    return max((b.start - a.end for a, b in zip(line, line[1:])), default=0.0)


def _nobody(notes: list[Note], end: float) -> float:
    """所有人都沒聲音，最久幾拍。"""
    longest = at = 0.0
    for n in sorted(notes):
        longest, at = max(longest, n.start - at), max(at, n.end)
    return max(longest, end - at)


def _revoice(notes: list[Note], inst: Instrument, move: int = 0, sings: bool = False) -> list[Note]:
    """換一件樂器演奏，可以同時轉調；整條移八度到最合適的地方，仍然放不下的音拿掉。

    sings：這條是主旋律，要高過伴奏，低的樂器就唱在自己的高音區。"""
    if inst.program == DRUMS or not notes:
        return []
    middle = sorted(n.pitch for n in notes)[len(notes) // 2]
    home = min(60, inst.high - 9) if sings else 0
    best = min(
        (move + 12 * k for k in range(-4, 5)),
        key=lambda s: (sum(not inst.low <= n.pitch + s <= inst.high for n in notes), max(0, home - middle - s) if sings else 0, abs(s)),
    )
    return [
        Note(n.start, n.dur, n.pitch + best, inst.program) for n in notes if inst.low <= n.pitch + best <= inst.high
    ]


def _sings(key: str) -> bool:
    return key not in ("double_bass", "electric_bass", "tuba", "timpani", "drums")


def _thin(notes: list[Note], poly: int, low: bool) -> list[Note]:
    """每個時間點最多留 poly 個音，給單音樂器用；low 時留低的。"""
    at: dict[float, list[Note]] = {}
    for n in notes:
        at.setdefault(n.start, []).append(n)
    return [n for k in sorted(at) for n in sorted(at[k], key=lambda x: x.pitch, reverse=not low)[:poly]]


def _shift(notes: list[Note], by: float) -> list[Note]:
    return [Note(n.start + by, n.dur, n.pitch, n.program) for n in notes]


def _events(notes: list[Note], bpm: float) -> list[Event]:
    unit = beat_units(bpm)
    return [Event(round(n.start * unit), max(1, round(n.dur * unit) - 1), n.pitch, n.program) for n in sorted(notes)]


def players_of(notes: list[Note]) -> list[str]:
    return [BY_PROGRAM[p].key for p in dict.fromkeys(n.program for n in sorted(notes))]
