"""AI 作曲指令：`song`（想法、寫段落、換版本）、`hum`（哼唱）與 `ai`（一句話）。

計畫存在 recipe.ui.song，寫過的每個版本存在專案資料夾的 takes.json。改音符走和手動編輯一樣的路，所以都能復原。
"""

from __future__ import annotations

import json
import random
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import soundfile as sf

from eunomos import speak
from eunomos.ai import idea, recital
from eunomos.ai.amt import MusicModelError
from eunomos.ai.compose import HOLE, Composer, Take, _shift, overlay
from eunomos.ai.idea import LanguageModelError
from eunomos.ai.hum import HumError, Melody, RawNote, listen, placed, tidy
from eunomos.ai.instruments import BY_PROGRAM, DRUMS, INSTRUMENTS, Instrument
from eunomos.ai.listen import STYLES, Action, Scene, understand
from eunomos.ai.perform import loosen, on_grid, pedals, perform, swells, tempo_curve
from eunomos.ai.plan import MODE_NAMES, RELATIONS, ROOTS, SCALES, PlanError, Song
from eunomos.ai.runtime import MUSIC_SLOTS, ModelError, Runtime
from eunomos.ai.score import Note
from eunomos.ai.solo import Soloist, pace, pack_plan, touch
from eunomos.ai.sung import THEME, share
from eunomos.ai.taste import Taste
from eunomos.ai.wish import Wish
from eunomos.assets.config import get_config_dir
from eunomos.engine import bars, controls, plugin_scan
from eunomos.engine.midi_edit import NOTE_NAMES, EditError, EditModel, EditSyntaxError, parse_pitch
from eunomos.engine.tone import TONES
from eunomos.files import write_text

from .parser import CommandSyntaxError, ParsedCommand, parse_command_line, quote
from .tracks import BUILT_IN_SOUNDS, find_sound, new_track, source_name

if TYPE_CHECKING:
    from .executor import CommandResult

TPB = 480
_TELL = threading.Lock()
KEPT = 5  # 每一段留幾個版本給使用者換
TRIES = 3  # 一批裡沒有一個能用時，最多寫幾批
GROUPS = ((8, "piano"), (16, "percussion"), (24, "piano"), (40, "other"), (56, "strings"), (64, "brass"), (80, "woodwind"))
SONG_USAGE = "song auto|fresh|start|talk|page|tunes|tune|arrange|write|take|redo|swap|ask|keep|kept|open|set|cut|add|remove|move|show|back|want|new|mine|pick …"
VERBS = ("want", "new", "mine", "pick", "write", "take", "set", "cut", "add", "remove", "move", "show",
         "auto", "fresh", "start", "talk", "page", "tunes", "tune", "say", "arrange", "back", "resume", "leave", "redo", "swap", "ask", "keep", "kept", "open")
HUM_USAGE = "hum <錄音檔> | hum notes C4:1 -:0.5 … | hum key|bpm|beats|step|start|move … | hum song [想要的歌] | hum place <軌> <小節>"


def group_of(inst: Instrument) -> str:
    if inst.program in (DRUMS, 47):
        return "percussion"
    return next((g for top, g in GROUPS if inst.program < top), "other")


def track_id(inst: Instrument) -> str:
    return inst.key.title()


def pack(notes: Iterable[Note]) -> list[list[float]]:
    return [[n.start, n.dur, n.pitch, n.program] for n in notes]


def unpack(rows: list[list[float]]) -> list[Note]:
    return [Note(float(a), float(b), int(c), int(d)) for a, b, c, d in rows]


def _tune(notes: list[Note]) -> set[tuple[int, int, int]]:
    """比較兩段音樂是不是同一段，只看誰在什麼時候彈什麼；長度會被演奏方式改掉，不算。"""
    return {(round(n.start * 12), n.pitch, n.program) for n in notes}


class SongCommandsMixin:
    recipe: dict[str, Any] | None
    recipe_path: Path | None
    projects_dir: Path

    def _init_song_state(self) -> None:
        self.runtime = Runtime(lambda t: self._song_says(t))
        self.taste = Taste(get_config_dir() / "taste.json")
        self.ideas: list[dict[str, Any]] = []  # 最近一次想到的三個方向
        self.hummed: Melody | None = None
        self.wish = Wish()  # 使用者自己填的欄位，下一首新歌照做
        self._request = ""
        self._idea_melody: Melody | None = None
        self._steps = (0, 1)

    # ───────────── 共用 ─────────────
    _said: tuple[tuple[int, int], str, int] = ((0, 1), "", 0)  # 現在這一步、說過的話、這一步寫好幾個版本了

    def _song_says(self, text: str) -> None:
        """空字串＝同一步裡又寫好一個版本：話不變，進度往前一點。"""
        with _TELL:  # 好幾個版本同時在寫
            at, was, n = self._said
            n = n + (not text) if at == self._steps else int(not text)
            opening = text.startswith("正在打開")  # 打開模型是暫時的，開好了要說回原本在做的事
            self._said = (self._steps, was if opening else text or was, n)
            step, total = self._steps
            part = 0.9 * n / (n + 6)  # 不知道總共要寫幾個，所以越後面走得越慢，但是一直在動
            self._report_stage_progress("song", round(100 * (step + part)) if total else 0, 100 * total, text or was)  # type: ignore[attr-defined]

    @staticmethod
    def _seed() -> int:
        return random.SystemRandom().randrange(1, 2**30)

    def _song(self, recipe: dict[str, Any] | None = None) -> tuple[Song, dict[str, Any]]:
        d = (((recipe or self.recipe) or {}).get("ui") or {}).get("song")
        if not d:
            raise self._exec_error("這個專案不是 Eunomos 寫的歌。先用 `song new <想要的歌>` 開一首新的")  # type: ignore[attr-defined]
        return Song.from_json(d["plan"]), d

    @property
    def song(self) -> Song | None:
        """目前這首歌的計畫；不是 AI 寫的專案回傳 None。"""
        d = ((self.recipe or {}).get("ui") or {}).get("song")
        return Song.from_json(d["plan"]) if d else None

    def versions(self, section: int) -> list[str]:
        """第幾段（1 起算）留著的版本代號，好的在前面。"""
        d = ((self.recipe or {}).get("ui") or {}).get("song") or {}
        return list((d.get("versions") or {}).get(str(section), []))

    def chosen_version(self, section: int) -> str:
        d = ((self.recipe or {}).get("ui") or {}).get("song") or {}
        return str((d.get("chosen") or {}).get(str(section), ""))

    def _takes_path(self) -> Path:
        assert self.recipe_path is not None
        return self.recipe_path.parent / "takes.json"

    def _load_takes(self) -> dict[str, Any]:
        path = self._takes_path()
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as exc:  # 壞掉的檔案不能當成空的，不然會蓋掉其他版本
            raise self._exec_error(f"版本檔壞了：{path}。把它移走就能繼續，但以前留著的版本會找不到") from exc  # type: ignore[attr-defined]

    def _store_takes(self, takes: list[Take], state: dict[str, Any]) -> list[str]:
        """版本只會增加，不會改；復原時舊的代號仍然找得到。"""
        d = self._load_takes()
        ids = []
        for t in takes:
            i = f"v{len(d) + 1}"
            d[i] = {"notes": pack(t.notes), "lead": t.lead, "bars": t.bars, "features": t.features, "moved": int(state.get("moved") or 0)}
            ids.append(i)
        write_text(self._takes_path(), json.dumps(d, separators=(",", ":")))
        return ids

    @staticmethod
    def _stored_notes(d: dict[str, Any], state: dict[str, Any]) -> list[Note]:
        """存著的版本；存了以後整首移過調，就補上差的半音。"""
        by = int(state.get("moved") or 0) - int(d.get("moved") or 0)
        return [n if n.program == DRUMS else replace(n, pitch=max(0, min(127, n.pitch + by))) for n in unpack(d["notes"])]

    def _composer(self, song: Song, state: dict[str, Any] | None = None) -> Composer:
        c = Composer(self.runtime.music(), MUSIC_SLOTS, self._song_says, self.taste)
        if state and state.get("hum"):
            c.sung = self._stored_notes({"notes": state["hum"]}, state)
            c.lines = {int(k) - 1: self._stored_notes({"notes": x}, state) for k, x in (state.get("lines") or {}).items()}
        return c

    def _check_cancel(self) -> None:
        ev = getattr(self, "cancel_event", None)
        if ev is not None and ev.is_set():
            raise EditError("已取消，歌沒有改變")

    # ───────────── song ─────────────
    def _cmd_song(self, cmd: ParsedCommand) -> "CommandResult":
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        run = getattr(self, f"_song_{sub}", None) if sub in VERBS else None
        if run is None:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, f"用法：{SONG_USAGE}")
        try:
            return run(cmd, a)
        except EditSyntaxError as exc:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, str(exc)) from exc
        except (EditError, PlanError, ModelError, LanguageModelError, MusicModelError) as exc:
            raise self._exec_error(str(exc)) from exc  # type: ignore[attr-defined]

    def _done(self, cmd: ParsedCommand, message: str, **data: Any) -> "CommandResult":
        from .executor import CommandResult

        return CommandResult(op=cmd.op, raw=cmd.raw, ok=True, message=message, data=data)

    def _song_want(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song want <欄位> <值>：自己決定的事。值寫 auto 就交還給 Eunomos；song want clear 全部清掉。"""
        if a and a[0].lower() == "clear":
            self.wish = Wish()
        elif a:
            self.wish.set(a[0], " ".join(a[1:]))
        words = self.wish.words()
        return self._done(cmd, "你指定了：" + "，".join(words) if words else "速度、調、樂器都交給 Eunomos 決定", want=words)

    def _asked(self) -> tuple[str, Wish]:
        """使用者的話加上他填的欄位，給語言模型看；以及一定要照做的部分。"""
        wish = self.wish.over(Wish.heard(self._request))
        words = "，".join(wish.words())
        return self._request + (f"\n（他已經決定：{words}。都要照做。）" if words else ""), wish

    def _song_mine(self, cmd: ParsedCommand, a: list[str], melody: Melody | None = None) -> "CommandResult":
        """畫面是使用者自己的，不另外想三個方向，直接建立專案。"""
        self._need(a, 1, None, 'song mine "<你的畫面>"')  # type: ignore[attr-defined]
        self._request, self._idea_melody = " ".join(a), melody
        self._steps = (1, 3)
        self._song_says("正在替你的畫面取名字")
        return self._begin(cmd, idea.own_direction(self.runtime.language(), self._request, self._seed()))

    def _song_new(self, cmd: ParsedCommand, a: list[str], melody: Melody | None = None) -> "CommandResult":
        """想三個不同的方向，不動目前的專案。"""
        self._need(a, 1, None, "song new <想要的歌>")  # type: ignore[attr-defined]
        self._request, self._idea_melody = " ".join(a), melody
        self._steps = (1, 3)
        lm = self.runtime.language()
        self._song_says("正在想三個不同的方向")
        self.ideas = idea.directions(lm, self._asked()[0], self._seed(), self.taste.used)
        lines = [f"{i}. {d['title']}：{d['image']}{d['arc']}" for i, d in enumerate(self.ideas, 1)]
        return self._done(cmd, "想到三個方向，用 `song pick 1` 選一個：\n" + "\n".join(lines), ideas=self.ideas)

    def _song_pick(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """選一個方向，決定聲音和段落，建立新專案。還沒有音符。"""
        self._need(a, 1, 1, "song pick <1|2|3>")  # type: ignore[attr-defined]
        k = self._int(a[0], "編號")  # type: ignore[attr-defined]
        if not 1 <= k <= len(self.ideas):
            raise self._exec_error("先用 `song new <想要的歌>` 想方向，再選 1 到 3")  # type: ignore[attr-defined]
        return self._begin(cmd, self.ideas[k - 1])

    def _begin(self, cmd: ParsedCommand, direction: dict[str, Any]) -> "CommandResult":
        melody = self._idea_melody
        asked, wish = self._asked()
        self._steps = (2, 3)
        lm = self.runtime.language()
        self._song_says(f"「{direction['title']}」：正在選速度、調性和樂器")
        seed = self._seed()
        solo = wish.solo and (melody.beats if melody else wish.beats or 4) == 4
        snd = wish.onto(recital.sound(lm, asked, direction["image"], seed) if solo else idea.sound(lm, asked, direction, seed), seed)
        if wish.solo:
            snd["palette"] = ["piano"]
        if melody is not None:
            snd.update(bpm=round(melody.bpm), beats=melody.beats, root=melody.root, mode=melody.mode)
        self._song_says(f"「{direction['title']}」：正在安排段落")
        if solo:
            song, head, lines = recital.arrange(lm, direction, snd, self._seed(), melody, self._song_says)
        else:
            song = idea.make_song(direction, snd, idea.form(lm, direction, snd, self._seed()))
            head, lines = share(song, melody) if melody is not None else ([], {})
        self._open_song(cmd, song, head, lines)
        self.taste.remember(direction["image"])
        note = "。兩隻手分開寫的寫法只會四拍子，這首照平常的方式寫" if wish.solo and not solo else ""
        return self._done(cmd, f"已建立「{song.title}」：{self._describe(song)}{note}", recipe_path=str(self.recipe_path), plan=song.to_json())

    @staticmethod
    def _describe(song: Song) -> str:
        names = "、".join(INSTRUMENTS[k].name for k in song.palette)
        secs = "、".join(f"{s.name}（{s.bars} 小節）" for s in song.sections)
        return f"每分鐘 {song.bpm:g} 拍，{song.root} {MODE_NAMES[song.mode]}，{names}。段落：{secs}"

    def _open_song(
        self, cmd: ParsedCommand, song: Song, sung: list[Note] | None = None, lines: dict[int, list[Note]] | None = None,
        theme: Take | None = None, flow: dict[str, Any] | None = None,
    ) -> None:
        """sung：使用者給的主題；lines：其他段要唱的句子；theme：已經選好的主旋律；flow：前面幾步的內容。"""
        if speak.english():
            self._in_english([song.title])  # type: ignore[attr-defined]
            song.title = speak.tr(song.title)
        safe = re.sub(r'[\\/:*?"<>|\s]+', "_", song.title).strip("._") or "新歌"
        folder, n = self.projects_dir / safe, 2
        while folder.exists():
            folder, n = self.projects_dir / f"{safe}_{n}", n + 1
        rec = self._empty_recipe(folder.name if n > 2 or not speak.english() else song.title)  # type: ignore[attr-defined]
        for key in song.palette:
            self._add_song_track(rec, INSTRUMENTS[key])
        self._name_sections(rec, song)
        rec["midi"]["time_signature"] = f"{song.beats}/4"
        rec["master"].update(mode="tp_limiter", target_lufs=-16.0)
        rec["ui"] = {"scale": {"root": NOTE_NAMES[ROOTS.index(song.root)], "mode": song.mode},
                     "song": {"plan": song.to_json(), "request": self._request, "theme": None, "versions": {}, "chosen": {}}}
        if sung:
            rec["ui"]["song"]["hum"] = pack(sung)
        if lines:
            rec["ui"]["song"]["lines"] = {str(i + 1): pack(x) for i, x in lines.items()}
        if theme:
            rec["ui"]["song"]["theme"] = "v1"
        if flow:
            rec["ui"]["song"]["flow"] = flow
        m = EditModel(TPB)
        m.set_tempo(0, song.bpm)
        m.set_timesig(0, song.beats, 4)
        self._create_project(folder, rec, m, cmd)  # type: ignore[attr-defined]
        if theme:
            self._store_takes([theme], {})

    @staticmethod
    def _add_song_track(rec: dict[str, Any], inst: Instrument) -> str:
        tid = track_id(inst)
        if all(t["id"] != tid for t in rec["tracks"]):
            group = group_of(inst)
            tr = new_track(tid, group, "sound", BUILT_IN_SOUNDS, sound=inst.key)
            tr["mix"].update(wet=0.1 if inst.program in (DRUMS, 32, 33) else 0.22, pan=inst.pan)
            rec["tracks"].append(tr)
            rec["mix"]["group_gains_db"].setdefault(group, 0.0)
        return tid

    @staticmethod
    def _name_sections(rec: dict[str, Any], song: Song) -> None:
        rec["sections"] = [
            {"name": f"{i + 1} {s.name}", "bar_start": song.start_bar(i) + 1, "bar_end": song.start_bar(i) + s.bars}
            for i, s in enumerate(song.sections)
        ]

    # ───────────── song write ─────────────
    def _song_write(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """寫全部、寫一段，或只重寫一段裡的某些樂器。"""
        song, _ = self._song()
        word = a[0].lower() if a else "all"
        every = list(range(len(song.sections)))
        stale = [i for i in self.stale() if i in every]
        only = every if word == "all" else self.unwritten() if word == "rest" else stale if word == "changed" else [self._section_no(song, a[0])]
        if not only:
            raise self._exec_error("每一段都寫好了" if word != "changed" else "沒有改過、需要重寫的段落")  # type: ignore[attr-defined]
        some = [find_sound(x).key for x in a[1:]]
        self._steps = (0, len(only) + 1)

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            for k in some:
                if any(k not in song.sections[i].players for i in only):
                    raise EditError(f"{INSTRUMENTS[k].name}沒有在這一段演奏，先用 `song add {k} <段>` 加進來")
            composer = self._composer(song, state)
            parts = [self._read_part(m, rec, song, i) for i in range(len(song.sections))]
            composer.own = {i: self._read_part(m, rec, song, i, own=True) for i in only}
            soloist = self._soloist(composer, song, state) if any(s.solo for s in song.sections) else None
            theme = self._theme(composer, song, state)
            report = []
            stopped = ""
            for step, i in enumerate(only, 1):
                self._steps = (step, len(only) + 1)
                name = song.sections[i].name
                self._song_says(f"正在寫「{name}」，第 {step} 段，共 {len(only)} 段")
                try:
                    self._check_cancel()
                    for again in (True, False):
                        try:
                            if soloist and song.sections[i].solo and (not some or "piano" in some):
                                takes = self._play_section(composer, soloist, song, theme, parts, i, some)
                            else:
                                takes = self._write_section(composer, song, theme, parts, i, some)
                            break
                        except MusicModelError:  # 模型偶爾會有一次沒回應：重新接上，這一段再寫一次就好，不要整首停住
                            self._check_cancel()
                            if not again:
                                raise
                            old, composer = composer, self._composer(song, state)
                            composer.own = old.own
                            soloist = self._soloist(composer, song, state) if soloist else None
                except (EditError, ModelError, MusicModelError) as exc:
                    if not report:
                        raise
                    stopped = f"。停在「{name}」（{'你按了取消' if isinstance(exc, EditError) else exc}），前面寫好的都留著，用 `song write rest` 接著寫"
                    only[step - 1:] = []
                    break
                older = state["versions"].get(str(i + 1), []) if song.sections[i].solo else []  # 獨奏一次只寫一個，舊的留著可以換回來
                own = set(composer.own[i])  # 自己的音不存進版本，換版本時才不會出現兩次
                ids = [*self._store_takes([replace(t, notes=[n for n in t.notes if n not in own]) for t in takes[:KEPT]], state), *older][:KEPT]
                state["versions"][str(i + 1)] = ids
                state["chosen"][str(i + 1)] = ids[0]
                parts[i] = takes[0].notes
                state["stale"] = [k for k in state.get("stale") or [] if k != i]
                report.append({"section": i + 1, "name": name, "faults": takes[0].report.faults, "versions": len(ids)})
            self._put(m, rec, song, parts, only, {INSTRUMENTS[k].program for k in some})
            names = "、".join(f"「{r['name']}」" for r in report)
            weak = [r["name"] for r in report if r["faults"]]
            tail = f"。{'、'.join(weak)}不太滿意，建議再寫一次" if weak else ""
            kept = sum(len(composer.own[i]) for i in only)
            tail += f"。你自己改過的 {kept} 個音都留著" if kept else ""
            return f"寫好{names}{stopped or tail}", {"sections": report}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def unwritten(self) -> list[int]:
        """還沒寫過的段落。"""
        song = self.song
        return [i for i in range(len(song.sections)) if not self.versions(i + 1)] if song else []

    def stale(self) -> list[int]:
        """寫好以後，段落的安排又改過的那幾段。"""
        d = ((self.recipe or {}).get("ui") or {}).get("song") or {}
        return list(d.get("stale") or [])

    @staticmethod
    def _mark_stale(state: dict[str, Any], sections: Iterable[int]) -> None:
        now = {*(state.get("stale") or []), *(i for i in sections if state["versions"].get(str(i + 1)))}
        state["stale"] = sorted(now)

    def _theme(self, composer: Composer, song: Song, state: dict[str, Any]) -> Take:
        d = self._load_takes().get(state["theme"] or "")
        if d:
            return Take(self._stored_notes(d, state), d["lead"], 0, bars=d["bars"])
        self._song_says("正在找主題")
        hum = self._stored_notes({"notes": state["hum"]}, state) if state.get("hum") else None
        best: list[Take] = []
        for _ in range(TRIES):
            seed = self._seed()
            best += composer.develop(song, hum, MUSIC_SLOTS, seed) if hum else composer.sketches(song, MUSIC_SLOTS, seed)
            best = composer._order(best)
            if best[0].ok:
                break
            self._check_cancel()
        state["theme"] = self._store_takes(best[:1], state)[0]
        return best[0]

    def _soloist(self, composer: Composer, song: Song, state: dict[str, Any]) -> Soloist:
        """鋼琴獨奏的旋律與和聲只定一次，存在專案裡。"""
        s = Soloist(composer, song, self._song_says, self._check_cancel)
        d = state.get("solo")
        if d:
            s.tunes = {int(i): self._stored_notes({"notes": x, "moved": d["moved"]}, state) for i, x in d["tunes"].items()}
            s.chords, s.given = {int(i): c for i, c in d["chords"].items()}, set(d["given"])
            return s
        s.prepare(self._seed(), composer.sung, composer.lines)
        state["solo"] = pack_plan(s, pack, int(state.get("moved") or 0))
        state["theme"] = self._store_takes([Take(s.theme, 0, 0, bars=recital.BLOCK)], state)[0]  # 後來加別的樂器時，也聽得到主題
        return s

    def _play_section(
        self, composer: Composer, soloist: Soloist, song: Song, theme: Take, parts: list[list[Note]], i: int, some: list[str]
    ) -> list[Take]:
        """兩隻手寫一段。這一段如果還有別的樂器：只改鋼琴時照舊，全部重寫時請它們聽著鋼琴再寫。"""
        before = [n for k in range(i) for n in _shift(parts[k], song.start_bar(k) * song.beats)]
        take = soloist.write(i, before, self._seed())
        take.notes = overlay(take.notes, [n for n in composer.own.get(i, []) if n.program == INSTRUMENTS["piano"].program])
        others = [k for k in (some or song.sections[i].players) if k != "piano"]
        kept = [n for n in parts[i] if some and BY_PROGRAM[n.program].key not in some]
        if others:
            return composer.section(song, i, theme, before, MUSIC_SLOTS, self._seed(), keep=sorted(take.notes + kept), rewrite=others)
        take.notes = sorted(take.notes + kept)
        return [take]

    def _write_section(
        self, composer: Composer, song: Song, theme: Take, parts: list[list[Note]], i: int, some: list[str]
    ) -> list[Take]:
        before = [n for k in range(i) for n in _shift(parts[k], song.start_bar(k) * song.beats)]
        keep = [n for n in parts[i] if BY_PROGRAM[n.program].key not in some] if some else None
        found: list[Take] = []
        for n in range(TRIES + 2):
            if n >= TRIES and HOLE not in found[0].report.faults:  # 整段停住最難聽，多給兩次機會
                break
            seed = self._seed()
            if some:
                found += composer.section(song, i, theme, before, MUSIC_SLOTS, seed, keep=keep, rewrite=some)
            else:
                found += composer.with_counter(song, i, theme, before, MUSIC_SLOTS, seed)
            new = [t for t in found if _tune(t.notes) != _tune(parts[i])]  # 「再寫一次」不能端出一樣的東西
            found = composer._order(new or found)
            if found[0].ok:
                break
            self._check_cancel()
        return found

    def _section_no(self, song: Song, text: str) -> int:
        names = [s.name for s in song.sections]
        if text in names:
            return names.index(text)
        if not text.isdigit() or not 1 <= int(text) <= len(names):
            raise self._exec_error(f"沒有「{text}」這一段（{'、'.join(f'{i} {n}' for i, n in enumerate(names, 1))}）")  # type: ignore[attr-defined]
        return int(text) - 1

    # ───────────── 計畫與音符之間 ─────────────
    @staticmethod
    def _song_tracks(rec: dict[str, Any], song: Song) -> dict[int, str]:
        """音色編號 → 軌道。使用者換過音色的軌道仍然算原本那個角色。"""
        ids = {t["id"] for t in rec["tracks"]}
        out = {}
        for k in song.palette:
            tid = track_id(INSTRUMENTS[k])
            found = tid if tid in ids else next((t["id"] for t in rec["tracks"] if t.get("sound") == k), None)
            if found:
                out[INSTRUMENTS[k].program] = found
        return out

    def _read_part(self, m: EditModel, rec: dict[str, Any], song: Song, i: int, own: bool = False) -> list[Note]:
        """目前專案裡這一段真正的音符，包含使用者自己改過的。own：只要使用者自己的。"""
        a = song.start_bar(i) * song.beats * m.tpb
        b = a + song.sections[i].bars * song.beats * m.tpb

        def note(n: Any, prog: int) -> Note:
            start = (n.start - a) / m.tpb
            home = on_grid(start, max(song.bpm, (rec["ui"]["song"].get("was_bpm") or 0)))
            return Note(home, n.dur / m.tpb + start - home, n.pitch, prog)

        return sorted(
            note(n, prog)
            for prog, tid in self._song_tracks(rec, song).items() if tid in m.groups
            for n in m.notes(tid) if a <= n.start < b and (n.own or not own)
        )

    def _put(
        self, m: EditModel, rec: dict[str, Any], song: Song, parts: list[list[Note]], only: list[int], programs: set[int]
    ) -> None:
        """把寫好的段落放進專案；programs 不是空的時候只換那幾件樂器。"""
        self._same_beats(m, song)
        for k in song.palette:
            tid = self._add_song_track(rec, INSTRUMENTS[k])
            if tid not in m.groups:
                m.add_group(tid)
        tracks = self._song_tracks(rec, song)
        played = perform(song, parts)
        if any(s.solo for s in song.sections):
            played = touch(song, played, self._solo_tunes(rec["ui"]["song"]))
        played = loosen(song, played)
        controls_of = {11: swells(played, song.bpm), 64: pedals(played, song.beats)}
        for i in only:
            a = song.start_bar(i) * song.beats
            b = a + song.sections[i].bars * song.beats
            for prog, tid in tracks.items():
                if programs and prog not in programs:
                    continue
                here = [n for n in m.notes(tid) if a * m.tpb <= n.start < b * m.tpb]
                m.delete_notes(tid, [n.id for n in here if not n.own])
                own = [(n.start / m.tpb, n.pitch) for n in here if n.own]
                for n in played:
                    if n.program == prog and a <= n.start < b and not any(p == n.pitch and abs(t - n.start) < 0.13 for t, p in own):
                        m.add_note(tid, round(n.start * m.tpb), n.pitch, max(1, round(n.dur * m.tpb) - 4), n.vel)
                for which, by in controls_of.items():
                    if prog in by:
                        controls.clear(m, tid, which, a * m.tpb, b * m.tpb)
                        last = b >= max(n.start for n in played)  # 最後一段的踏板要等聲音停了才放
                        pts = [(round(t * m.tpb), v) for t, v in by[prog] if a <= t and (t < b or last)]
                        if pts:
                            controls.put(m, tid, which, pts)
        self._breathe(m, rec, song, parts)

    def _solo_tunes(self, state: dict[str, Any]) -> dict[int, list[Note]]:
        d = state.get("solo") or {"tunes": {}, "moved": 0}
        return {int(i): self._stored_notes({"notes": x, "moved": d["moved"]}, state) for i, x in d["tunes"].items()}

    def breathing(self) -> bool:
        """現在的速度起伏是不是程式照著樂句畫的（使用者沒有自己改過）。"""
        state = ((self.recipe or {}).get("ui") or {}).get("song") or {}  # type: ignore[attr-defined]
        now = [round(b, 1) for _, b in self.edit_model.tempo_events()] if self.edit_model else []  # type: ignore[attr-defined]
        return len(now) > 1 and now == state.get("tempo")

    def main_bpm(self) -> float:
        """整首歌的基本速度，不算樂句裡的快慢。"""
        if self.breathing():
            return float(self.song.bpm)
        m = self.edit_model  # type: ignore[attr-defined]
        return m.tempo_events()[0][1] if m and m.tempo_events() else 120.0

    @staticmethod
    def _breathe(m: EditModel, rec: dict[str, Any], song: Song, parts: list[list[Note]]) -> None:
        """讓整首歌的速度跟著樂句呼吸。使用者自己改過速度的歌不動。"""
        state = rec["ui"]["song"]
        now = [round(b, 1) for _, b in m.tempo_events()]
        if now not in (state.get("tempo"), [round(song.bpm, 1)]) or not any(parts):
            return
        marks = bars.ticks_of(m, rec)
        m.tempo = []
        curve = tempo_curve(song, parts)
        for beat, bpm in pace(song, curve) if any(s.solo for s in song.sections) else curve:
            m.set_tempo(round(beat * m.tpb), bpm)
        bars.put_back(m, marks)
        state["tempo"] = [round(b, 1) for _, b in m.tempo_events()]

    @staticmethod
    def _same_beats(m: EditModel, song: Song) -> None:
        """拍號被改過，計畫裡的小節就對不上音符了。"""
        if any(n * 4 / d != song.beats for _, n, d in m.timesig_events()):
            raise EditError(f"這首歌是照 {song.beats}/4 拍寫的，拍號改過以後不能再換版本或重寫。用 `timesig` 改回 {song.beats}/4 就可以")

    # ───────────── 換版本、改計畫 ─────────────
    def _song_take(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        self._need(a, 1, 2, "song take <段> [第幾個版本]")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            i = self._section_no(song, a[0])
            ids = state["versions"].get(str(i + 1), [])
            if len(ids) < 2:
                raise EditError(f"「{song.sections[i].name}」沒有其他版本，用 `song write {i + 1}` 再寫一次")
            now = ids.index(state["chosen"][str(i + 1)])
            k = self._int(a[1], "版本") - 1 if len(a) > 1 else (now + 1) % len(ids)  # type: ignore[attr-defined]
            if not 0 <= k < len(ids):
                raise EditError(f"「{song.sections[i].name}」有 {len(ids)} 個版本")
            stored = self._load_takes()
            if k != now:  # 指名現在這個版本只是說「我喜歡」，不動音符
                parts = [self._read_part(m, rec, song, j) for j in range(len(song.sections))]
                parts[i] = overlay(self._stored_notes(stored[ids[k]], state), self._read_part(m, rec, song, i, own=True))
                state["chosen"][str(i + 1)] = ids[k]
                self._put(m, rec, song, parts, [i], set())
            if len(a) > 1:  # 指名要這個版本，才算是喜歡
                self.taste.learn(stored[ids[k]]["features"], [stored[x]["features"] for x in ids])
            if k == now:
                return f"記住了，你喜歡「{song.sections[i].name}」的第 {k + 1} 個版本", {"section": i + 1, "take": k + 1, "liked": True}
            return f"「{song.sections[i].name}」換成第 {k + 1} 個版本（共 {len(ids)} 個）", {"section": i + 1, "take": k + 1}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_set(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song set complexity|bold <0-10> 或 song set <段> bars|energy|move|mode|lead|relation <值>；加減號開頭是相對調整。"""
        self._need(a, 2, 3, "song set complexity|bold <0-10> 或 song set <段> energy|move|mode|lead|relation <值>")  # type: ignore[attr-defined]

        def amount(text: str, now: float, low: float, high: float) -> float:
            x = self._f(text, "數值")  # type: ignore[attr-defined]
            return min(high, max(low, now + x if text[0] in "+-" else x))

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            solo = song.sections[self._section_no(song, a[0])].solo if len(a) == 3 else all(s.solo for s in song.sections)
            if solo and (len(a) == 2 or a[1].lower() not in ("energy", "move")):
                raise EditError("鋼琴獨奏的寫法不看這一項。可以改段落的強度，或請它重寫那一段")
            if len(a) == 2:
                key = {"complexity": "complexity", "bold": "adventurous"}.get(a[0].lower())
                if key is None:
                    raise EditSyntaxError("整首可以設 complexity 或 bold")
                value = amount(a[1], getattr(song, key) * 10, 0, 10)
                setattr(song, key, value / 10)
                what = f"{'豐富' if key == 'complexity' else '大膽'}程度改成 {value:g}"
            else:
                sec, key, text = song.sections[self._section_no(song, a[0])], a[1].lower(), a[2]
                if key == "bars":
                    if any(state["versions"].values()):
                        raise EditError("已經寫了音符，段落長度不能這樣改。用 `bars insert`、`bars del` 加減小節")
                    sec.bars = int(amount(text, sec.bars, 2, 24))
                elif key == "energy":
                    sec.energy = int(amount(text, sec.energy, 1, 5))
                elif key == "move":
                    sec.move = int(self._f(text, "半音"))  # type: ignore[attr-defined]
                elif key == "mode" and text in SCALES:
                    sec.mode = "" if text == song.mode else text
                elif key == "lead":
                    sec.lead = find_sound(text).key
                    if sec.lead not in sec.players:
                        sec.players.insert(0, sec.lead)
                elif key == "relation" and text in RELATIONS:
                    sec.relation = text
                else:
                    raise EditSyntaxError(f"不能把段落的 {a[1]} 設成 {text}")
                what = f"「{sec.name}」的 {key} 改成 {text}"
                self._mark_stale(state, [song.sections.index(sec)])
                self._name_sections(rec, song)
            song.check()
            state["plan"] = song.to_json()
            return f"{what}，下次寫的時候生效", {}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_cut(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """還沒寫音符以前，拿掉一段。"""
        self._need(a, 1, 1, "song cut <段>")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            i = self._section_no(song, a[0])
            if any(state["versions"].values()):
                raise EditError("已經寫了音符，不能這樣拿掉一段。用 `bars del` 刪掉那幾小節")
            if song.sections[i].relation == "theme" or str(i + 1) in (state.get("lines") or {}):
                raise EditError(f"「{song.sections[i].name}」要唱主旋律，不能拿掉")
            if len(song.sections) <= 2:
                raise EditError("至少要留兩段")
            name = song.sections.pop(i).name
            if state.get("lines"):
                state["lines"] = {str(int(k) - (int(k) > i + 1)): v for k, v in state["lines"].items()}
            self._name_sections(rec, song)
            state["plan"] = song.to_json()
            return f"拿掉「{name}」", {}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_add(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        self._need(a, 1, 2, "song add <樂器> [段]")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            inst = find_sound(a[0])
            where = [self._section_no(song, a[1])] if len(a) > 1 else range(len(song.sections))
            if inst.key not in song.palette:
                song.palette.append(inst.key)
            for i in where:
                if inst.key not in song.sections[i].players:
                    song.sections[i].players.append(inst.key)
                    self._mark_stale(state, [i])
            tid = self._add_song_track(rec, inst)
            if tid not in m.groups:
                m.add_group(tid)
            state["plan"] = song.to_json()
            return f"加入{inst.name}", {"track": tid}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_remove(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        self._need(a, 1, 2, "song remove <樂器> [段]")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            song, state = self._song(rec)
            inst = find_sound(a[0])
            where = [self._section_no(song, a[1])] if len(a) > 1 else range(len(song.sections))
            tid = self._song_tracks(rec, song).get(inst.program)
            self._same_beats(m, song)
            for i in where:
                sec = song.sections[i]
                if inst.key not in sec.players:
                    continue
                rest = [k for k in sec.players if k != inst.key]
                singers = [k for k in rest if k != "drums"]
                if not singers:
                    raise EditError(f"「{sec.name}」只剩{inst.name}，拿掉就沒有聲音了")
                sec.players = rest
                if sec.lead == inst.key:
                    sec.lead = singers[0]
                start = song.start_bar(i) * song.beats * m.tpb
                if tid:
                    m.delete_notes(tid, m.select_range(tid, start, start + sec.bars * song.beats * m.tpb))
            state["plan"] = song.to_json()
            return f"{f'「{song.sections[where[0]].name}」' if len(a) > 1 else '整首'}拿掉{inst.name}", {}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_move(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """整首升降幾個半音，鼓不動。"""
        self._need(a, 1, 1, "song move <+/-半音>")  # type: ignore[attr-defined]
        by = self._int(a[0], "半音")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            for t in rec["tracks"]:
                drums = t.get("sound") == "drums" or t["instrument_type"] == "sampler" and (t.get("sampler") or {}).get("pads")
                if t["instrument_type"] != "audio" and not drums and t["id"] in m.groups:
                    m.move_notes(t["id"], [n.id for n in m.notes(t["id"])], 0, by)
            ui = rec.setdefault("ui", {})
            if ui.get("scale"):
                ui["scale"]["root"] = NOTE_NAMES[(NOTE_NAMES.index(ui["scale"]["root"]) + by) % 12]
            d = ui.get("song")
            if d:
                d["plan"]["root"] = ROOTS[(ROOTS.index(d["plan"]["root"]) + by) % 12]
                d["moved"] = int(d.get("moved") or 0) + by  # 以前存的版本還在原來的調，拿出來時要補上
            left = [t["id"] for t in rec["tracks"] if t["instrument_type"] == "audio" and (t.get("clips") or t.get("audio_path"))]
            tail = f"。錄音「{'、'.join(left)}」沒有跟著移，要移可以在片段上按右鍵選移調" if left else ""
            return f"整首{'升高' if by > 0 else '降低'} {abs(by)} 個半音{tail}", {}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_show(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        song, state = self._song()
        lines = [f"「{song.title}」：{self._describe(song)}", f"豐富 {song.complexity * 10:g}，大膽 {song.adventurous * 10:g}"]
        for i, s in enumerate(song.sections, 1):
            who = "、".join(INSTRUMENTS[k].name for k in s.players)
            lines.append(f"{i} {s.name}：第 {song.start_bar(i - 1) + 1} 小節起，強度 {s.energy}，{who}；{INSTRUMENTS[s.lead].name}唱旋律；"
                         f"{len(state['versions'].get(str(i), []))} 個版本")
        return self._done(cmd, "\n".join(lines), plan=song.to_json())

    # ───────────── hum ─────────────
    def _cmd_hum(self, cmd: ParsedCommand) -> "CommandResult":
        """hum <錄音檔>；之後用 key／bpm／beats／step／move 修，再用 song 或 place。"""
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        try:
            if sub == "notes":
                self.hummed = self._typed(a)
            elif sub == "played":
                self.hummed = self._played(a)
            elif sub in ("key", "bpm", "beats", "step", "start", "move", "song", "tune", "mine", "place"):
                if self.hummed is None:
                    raise HumError("還沒有旋律，先哼一段、彈一段，或用 `hum notes C4:1 E4:1 …`")
                if sub == "song":
                    return self._song_new(cmd, a or ["用這段旋律發展成一首完整的曲子"], self.hummed)
                if sub == "tune":
                    return self._hum_tune(cmd, a)  # type: ignore[attr-defined]
                if sub == "mine":
                    return self._song_mine(cmd, a, self.hummed)
                if sub == "place":
                    return self._hum_place(cmd, a)
                self._need(a, 1, 2, HUM_USAGE)  # type: ignore[attr-defined]
                self.hummed = self._retouch(self.hummed, sub, a)
            else:
                x, sr = sf.read(" ".join(cmd.args), dtype="float32", always_2d=True)
                self.hummed = tidy(listen(x.T, sr))
        except EditSyntaxError as exc:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, str(exc)) from exc
        except (HumError, EditError, ModelError, LanguageModelError, OSError, sf.LibsndfileError) as exc:
            raise self._exec_error(str(exc)) from exc  # type: ignore[attr-defined]
        m = self.hummed
        split = f"分成 {len(m.phrases)} 句，" if len(m.phrases) > 1 else ""
        return self._done(cmd, f"{len(m.notes)} 個音，{m.bars} 小節，{split}每分鐘 {m.bpm:g} 拍，{m.root} {MODE_NAMES[m.mode]}", bars=m.bars)

    def _typed(self, a: list[str]) -> Melody:
        """`C4:1 E4:0.5 -:0.5`：音名（或 MIDI 編號）、冒號、幾拍；減號是休息。"""
        self._need(a, 1, None, "hum notes C4:1 E4:0.5 -:0.5 …")  # type: ignore[attr-defined]
        items: list[tuple[int | None, float]] = []
        for x in a:
            name, _, size = x.partition(":")
            length = self._f(size or "1", "長度")  # type: ignore[attr-defined]
            if not 0 < length <= 16:
                raise HumError(f"「{x}」的長度要大於 0，最多 16 拍")
            items.append((None if name == "-" else parse_pitch(name, 4), length))
        w = self.wish
        return placed(items, w.bpm or 90.0, w.beats or 4, (w.root, w.mode) if w.root and w.mode else None)

    def _played(self, a: list[str]) -> Melody:
        """`C4@0-0.48`：音名、按下的秒數、放開的秒數。和哼唱一樣要整理。"""
        self._need(a, 1, None, "hum played C4@0-0.48 …")  # type: ignore[attr-defined]
        raw = []
        for x in a:
            m = re.fullmatch(r"(.+)@([\d.]+)-([\d.]+)", x)
            if not m or float(m[3]) <= float(m[2]):
                raise EditSyntaxError(f"看不懂「{x}」（例：C4@0-0.48）")
            raw.append(RawNote(float(m[2]), float(m[3]), float(parse_pitch(m[1], 4))))
        w = self.wish
        return tidy(sorted(raw, key=lambda n: n.start), w.bpm, w.beats or 4, (w.root, w.mode) if w.root and w.mode else None)

    def _retouch(self, m: Melody, sub: str, a: list[str]) -> Melody:
        """改一項猜測。移動音高只移整理好的音；其他三項從原始的哼唱重新整理。"""
        if sub == "move":
            return m.transpose(self._int(a[0], "半音"))  # type: ignore[attr-defined]
        if sub == "start":
            beat = self._f(a[0], "拍")  # type: ignore[attr-defined]
            if not 1 <= beat < m.beats + 1:
                raise HumError(f"第一個音可以放在第 1 拍到第 {m.beats} 拍")
            return m.begin(beat)
        moved = m.moved
        key = (ROOTS[(ROOTS.index(m.root) - moved) % 12], m.mode)
        bpm, beats, step = m.bpm, m.beats, m.step
        if sub == "key":
            root, mode = a[0][:1].upper() + a[0][1:], (a[1].lower() if len(a) > 1 else m.mode)
            if root not in ROOTS or mode not in SCALES:
                raise HumError(f"不認得的調：{' '.join(a)}（例：hum key A minor）")
            key = (ROOTS[(ROOTS.index(root) - moved) % 12], mode)
        elif sub == "bpm":
            bpm = min(200.0, max(40.0, self._f(a[0], "速度")))  # type: ignore[attr-defined]
        elif sub == "beats":
            beats = self._int(a[0], "拍數")  # type: ignore[attr-defined]
            if beats not in (3, 4, 5, 6, 7):
                raise HumError("一小節可以是 3 到 7 拍")
        else:
            step = {"1/4": 1.0, "1/8": 0.5, "1/16": 0.25}.get(a[0], 0.0)
            if not step:
                raise HumError("最小的音可以是 1/4、1/8 或 1/16")
        if m.exact:  # 本來就是準的，只換說法，音和長短都不動
            if sub == "step":
                raise HumError("這段是一個一個放的，長短已經是準的")
            root = ROOTS[(ROOTS.index(key[0]) + moved) % 12]
            return replace(m, bpm=bpm, beats=beats, root=root, mode=key[1])
        return tidy(m.raw, bpm, beats, key, step).transpose(moved).begin(min(m.first, beats - step) + 1)

    def _hum_place(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        self._need(a, 2, 2, "hum place <軌> <小節>")  # type: ignore[attr-defined]
        melody = self.hummed
        assert melody is not None

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            tid = m.resolve_key(a[0])
            t0 = m.bar_to_tick(self._int(a[1], "小節"))  # type: ignore[attr-defined]
            ids = [m.add_note(tid, t0 + round(n.start * m.tpb), n.pitch, max(1, round(n.dur * m.tpb)), 88) for n in melody.notes]
            return f"把哼的旋律放到 `{tid}` 第 {a[1]} 小節", {"track": tid, "ids": ids}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── ai ─────────────
    def _cmd_ai(self, cmd: ParsedCommand) -> "CommandResult":
        """一句話 → 一串指令，依序執行。回傳的 data.steps 是實際執行的指令。"""
        said = " ".join(cmd.args)
        self._steps = (0, 1)
        lm = self.runtime.language()
        self._song_says("正在聽你說的話")
        actions, say = understand(lm, said, self._scene())
        lines, ui = self._plan_commands(actions, said)
        done = []
        depth = len(self._undo_stack)  # type: ignore[attr-defined]
        try:
            for line in lines:
                parsed = parse_command_line(line)
                assert parsed is not None
                done.append(self.execute_command(parsed))  # type: ignore[attr-defined]
        except Exception:  # 一句話要嘛全部做完，要嘛像沒說過一樣
            back = parse_command_line("undo")
            while len(self._undo_stack) > depth:  # type: ignore[attr-defined]
                self.execute_command(back)  # type: ignore[attr-defined]
            raise
        idle = not lines and not ui and all(a.do != "talk" for a in actions)
        if idle:  # 不能說做了其實沒做的事
            say = "這句話我沒有改到任何東西。可以說清楚是哪一軌或哪一段，還有想要變成怎樣嗎？"
        if done:  # 模型的那句話是動手前說的，做完要講真正做了什麼
            say = ""
        return self._done(cmd, say or "好了", say=say, steps=lines, ui=ui, then=done)

    def _scene(self) -> Scene:
        if self.recipe is None:
            return Scene()
        song = self.song
        m = self._ensure_model()  # type: ignore[attr-defined]
        return Scene(
            song.title if song else self.recipe["project"]["name"], [s.name for s in song.sections] if song else [],
            {t["id"]: source_name(t) for t in self.recipe["tracks"]},
            self.main_bpm(),
            *([p.name for p in plugin_scan.known(k)] for k in (plugin_scan.INSTRUMENT, plugin_scan.EFFECT)),
        )

    def _style_lines(self, tracks: list[str], how: str, amount: float, section: int | None) -> list[str]:
        """彈法 → 每一軌一條音符指令；沒有音符可以改的軌跳過。"""
        m = self._ensure_model()  # type: ignore[attr-defined]
        x = max(1, min(5, abs(amount) or 2))
        tail = {"accent": f"{x:g}", "even": f"{-x:g}", "breathe": "0.5", "legato": "", "short": f"{90 - 12 * x:g}", "swing": f"1/8 {52 + 3 * x:g}",
                "human": f"{5 + 3 * x:g} {3 + 2 * x:g}"}[how]
        tool = {"even": "accent", "short": "gate", "human": "humanize"}.get(how, how)
        where, first, last = "all", 0, None
        if section:
            song, _ = self._song()
            a = song.start_bar(section - 1) + 1
            b = a + song.sections[section - 1].bars
            where, first, last = f"range {a}.1-{b}.1", m.bar_to_tick(a), m.bar_to_tick(b)
        return [f"note {tool} {quote(t)} {where} {tail}".strip() for t in tracks
                if any(first <= n.start and (last is None or n.start < last) for n in m.notes(t))]

    def _plan_commands(self, actions: list[Action], said: str) -> tuple[list[str], list[str]]:
        """動作 → 指令。改了計畫就把需要重寫的段落排在後面；播放、停止交給介面做。"""
        lines: list[str] = []
        ui: list[str] = []
        rewrite: dict[str, None] = {}
        scene = self._scene()
        song = self.song
        tracks = {t["id"]: t for t in (self.recipe or {}).get("tracks", [])}
        sound_changed = False

        def step(x: float, top: int) -> str:
            return f"{max(-top, min(top, x or 1)):+g}"

        for a in actions:
            sec = str(a.section) if a.section else ""
            mix = tracks[a.track]["mix"] if a.track in tracks else None
            who = tracks[a.track].get("sound") if a.track in tracks else None
            if a.do == "new_song":
                return [f'song start "{said.replace(chr(34), "")}"'], []  # 用他原本的話，不用模型改寫過的
            if a.do == "talk":
                continue
            if a.do in ("undo", "redo"):
                lines.append(a.do)
            elif a.do in ("play", "stop"):
                ui.append(a.do)
            elif a.do == "render":
                sound_changed = True
            elif a.do == "export":
                lines.append("export midi" if "midi" in a.text.lower() else "export review")
            elif a.do in ("tempo", "faster"):
                bpm = a.amount if a.do == "tempo" else scene.bpm * (1 + a.amount / 100)
                lines.append(f"tempo set 1.1 {min(200, max(40, round(bpm)))}")
                sound_changed = True
            elif a.do == "transpose" and a.amount:
                lines.append(f"song move {int(max(-12, min(12, a.amount))):+d}")
                sound_changed = True
            elif a.do == "volume" and mix is not None:
                lines.append(f"set extra_db {quote(a.track)} {max(-30.0, min(12.0, mix['extra_db'] + max(-12, min(12, a.amount or 2)))):.1f}")
            elif a.do == "reverb" and mix is not None:
                lines.append(f"set wet {quote(a.track)} {max(0.0, min(1.0, mix['wet'] + 0.08 * max(-5, min(5, a.amount or 1)))):.2f}")
            elif a.do == "reverb":  # 沒說是哪一軌，就整首一起
                more = 0.05 * max(-5, min(5, a.amount or 1))
                lines += [f"set wet {quote(i)} {max(0.0, min(1.0, float(t['mix'].get('wet', 0.0)) + more)):.2f}" for i, t in tracks.items()]
            elif a.do == "find_plugins":
                lines.append("plugins scan")
            elif a.do in ("swap", "plugin") and a.track and (a.sound or "").startswith("vst3:"):
                name = a.sound[5:]
                own = any(p.name == name and p.kind == plugin_scan.EFFECT for p in plugin_scan.known())
                lines.append(f'fx add {quote(a.track)} vst3 "{name}"' if own else f'track sound {quote(a.track)} vst3 "{name}"')
                sound_changed = True
            elif a.do == "swap" and a.track and a.sound:
                lines.append(f"synth {quote(a.track)} {a.sound[6:]}" if a.sound.startswith("synth:") else f"track sound {quote(a.track)} {a.sound}")
                sound_changed = True
            elif a.do == "mix":
                lines.append("balance")
                sound_changed = True
            elif a.do in ("loud", "volume"):  # 沒說是哪一軌，就是整首
                now = float(self.recipe["master"].get("target_lufs", -16.0))
                lines += ["set master mode tp_limiter", f"set master target_lufs {max(-30.0, min(-8.0, now + max(-8, min(8, a.amount or 2)))):.1f}"]
                sound_changed = True
            elif a.do == "pan" and mix is not None:
                lines.append(f"set pan {quote(a.track)} {max(-100, min(100, a.amount)) / 100:.2f}")
            elif a.do == "tone" and a.how in (*TONES, "off"):
                amount = "" if a.how == "off" else f" {max(1, min(5, abs(a.amount) or 2)):g}"
                lines.append(f"tone {quote(a.track or 'all')} {a.how}{amount}")
                sound_changed = True
            elif a.do == "play_style" and a.how in STYLES.values():
                everyone = [i for i, t in tracks.items() if t["instrument_type"] != "audio"]
                singers = [i for i in everyone if song and tracks[i].get("sound") in {x.lead for x in song.sections}]
                many = singers if a.how == "breathe" and singers else everyone  # 換氣是唱旋律的人的事
                lines += self._style_lines([a.track] if a.track else many, a.how, a.amount, a.section)
                sound_changed = True
            elif a.do in ("mute", "solo") and a.track:
                lines.append(f"{a.do} {quote(a.track)} on")
            elif a.do == "unmute":
                lines += [f"{k} {quote(i)} off" for i, t in tracks.items() if a.track in (None, i) for k in ("mute", "solo") if t["mix"].get(k)]
            elif song is None:
                raise self._exec_error("這個專案不是 Eunomos 寫的歌，不能請 AI 改音符；其他編輯都可以")  # type: ignore[attr-defined]
            elif a.do in ("complexity", "bold"):
                lines.append(f"song set {a.do} {step(a.amount, 5)}")
                rewrite[sec or "all"] = None
            elif a.do == "energy" and sec:
                lines.append(f"song set {sec} energy {step(a.amount, 3)}")
                rewrite[sec] = None
            elif a.do == "add" and a.sound:
                lines.append(f"song add {a.sound} {sec}".strip())
                for i in [sec] if sec else map(str, range(1, len(song.sections) + 1)):
                    rewrite[f"{i} {a.sound}"] = None
            elif a.do == "remove" and who:
                lines.append(f"song remove {who} {sec}".strip())
                sound_changed = True
            elif a.do == "other" and sec:
                lines.append(f"song take {sec}")
                sound_changed = True
            elif a.do == "write":
                rewrite[f"{sec} {who}" if sec and who else sec or "all"] = None
        if rewrite and song is not None and len(self.unwritten()) == len(song.sections) and not any(a.do == "write" for a in actions):
            return lines, ui  # 還在看段落的安排，改了計畫就好，等他說可以再寫
        lines += ["song write all"] if "all" in rewrite else [f"song write {x}" for x in rewrite]
        if lines and (sound_changed or rewrite):
            lines.append("run")
        return lines, ui
