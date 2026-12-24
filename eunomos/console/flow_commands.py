"""做一首新歌的流程：聊想法 → 三條主旋律 → 段落 → 初稿。前三步都等使用者。

做到哪裡記在 `Flow`：那一頁原話、三條旋律、選了哪一條。它存成一個檔，關掉程式還在；選了旋律以後也存進
專案，所以寫完的歌隨時可以回到前面任何一步。每一步都有三種參與的方法：交給它、用說的、自己動手改。
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eunomos import speak
from eunomos.ai import form, tunes
from eunomos.ai.compose import Take
from eunomos.ai.hum import Melody
from eunomos.ai.idea import _obj
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.plan import MODE_NAMES, ROOTS
from eunomos.ai.runtime import MUSIC_SLOTS
from eunomos.ai.score import Note
from eunomos.ai.sung import share
from eunomos.ai.talk import ASKER, SLOTS, Talk
from eunomos.ai.tunes import Decider, Tune
from eunomos.assets.config import get_config_dir
from eunomos.engine.midi_edit import NOTE_NAMES, EditError, EditModel, pitch_name
from eunomos.files import safe_name, write_text

from .parser import ParsedCommand
from .tracks import find_sound

if TYPE_CHECKING:
    from .executor import CommandResult

HUMMED = "你給的旋律"
# 用說的改旋律：給模型看的說法 → 動作
SAID = {
    "就用這一條": "pick", "這一條重寫，要不一樣的": "write", "這一條快一點": "faster", "這一條慢一點": "slower", "這一條換樂器": "swap",
    "全部重寫": "all", "補充或修改他想要的東西": "page",
}


@dataclass
class Flow:
    talk: Talk = field(default_factory=Talk)
    tunes: list[Tune] = field(default_factory=list)
    chosen: int = 0  # 選了第幾條，0 是還沒選
    changed: bool = False  # 那一頁在寫旋律以後又改過
    name: str = ""  # 使用者存過檔的名字；存過以後每一步都會跟著更新
    home: str = ""  # 排好段落以後建立的那個專案；還沒寫音符就換旋律，會留在同一個專案

    def to_json(self) -> dict[str, Any]:
        return {"talk": self.talk.to_json(), "tunes": [t.to_json() for t in self.tunes], "chosen": self.chosen, "changed": self.changed, "name": self.name, "home": self.home}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Flow":
        return cls(Talk(**d["talk"]), [Tune(**t) for t in d["tunes"]], int(d["chosen"]), bool(d.get("changed")), str(d.get("name") or ""),
                   str(d.get("home") or ""))

    def title(self) -> str:
        """還沒取名字的時候，用他說的第一句話。"""
        first = next((text for who, text in self.talk.log if who == "他"), "") or self.talk.said() or "新的想法"
        return self.name or safe_name(speak.tr(first))[:32].strip()

    def words(self) -> str:
        """人看得懂的樣子：說過的話、那一頁、每一條旋律。"""
        out = [f"# {self.title()}", "", "## 說過的話", "", *(f"- {'我' if who == '他' else 'Eunomos'}：{text}" for who, text in self.talk.log)]
        out += ["", "## 整理好的想法", "", *(f"- {k}：{'；'.join(v)}" for k, v in self.talk.page.items() if v)]
        for i, t in enumerate(self.tunes, 1):
            line = " ".join(f"{pitch_name(n.pitch)}:{n.dur:g}" for n in t.line())
            out += ["", f"## 旋律 {i}{'（選了這一條）' if i == self.chosen else ''}", "", f"- {t.words()}", f"- 寫的是「{t.source}」", f"- 音（音名:拍數）：{line}"]
        return "\n".join(out) + "\n"

    @property
    def step(self) -> str:
        """現在在等使用者做什麼：ask 回答問題、page 檢查那一頁、tunes 選旋律、plan 看段落。"""
        return "plan" if self.chosen else "tunes" if any(not t.own for t in self.tunes) else "page" if self.talk.over else "ask"


class FlowCommandsMixin:
    def _init_flow(self) -> None:
        self.flow: Flow | None = None
        try:
            self.flow = Flow.from_json(json.loads(self._flow_path().read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):  # 沒有，或是舊版寫的：從頭聊就好
            pass

    @staticmethod
    def _flow_path() -> Path:
        return get_config_dir() / "flow.json"

    def _keep_flow(self) -> None:
        if self.flow is None:
            self._flow_path().unlink(missing_ok=True)
        else:
            write_text(self._flow_path(), json.dumps(self.flow.to_json(), ensure_ascii=False))
            if self.flow.name:
                self._write_idea(self.flow)

    # ───────────── 把想法存起來 ─────────────
    def _ideas_dir(self) -> Path:
        home = Path(self.projects_dir)  # type: ignore[attr-defined]
        return next((home / x for x in ("想法", "Ideas") if (home / x).is_dir()), home / speak.tr("想法"))  # 換過語言還是同一個資料夾

    def _write_idea(self, flow: Flow) -> Path:
        """一份想法兩個檔：一個給程式接著做，一個給人看。"""
        home = self._ideas_dir()
        path = home / f"{flow.name}.idea.json"
        write_text(path, json.dumps(flow.to_json(), ensure_ascii=False, indent=1))
        write_text(home / f"{flow.name}.txt", speak.tr(flow.words()))
        return path

    def kept_ideas(self) -> list[str]:
        """存著的想法，最近改過的在前面。"""
        found = self._ideas_dir().glob("*.idea.json") if self._ideas_dir().is_dir() else []
        return [p.name[: -len(".idea.json")] for p in sorted(found, key=lambda p: -p.stat().st_mtime)]

    def _free_name(self, name: str) -> str:
        taken, n = {x.lower() for x in self.kept_ideas()}, 2
        out = name
        while out.lower() in taken:
            out, n = f"{name} {n}", n + 1
        return out

    def _song_keep(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song keep [名字]：把聊到現在的想法和旋律存起來。給新名字就另存一份。"""
        flow = self._the_flow()
        name = safe_name(" ".join(a)) if a else flow.name
        if name != flow.name or not name:
            flow.name = self._free_name(name or flow.title())
        self._write_idea(flow)
        self._keep_flow()
        return self._done(cmd, f"存好了「{flow.name}」。之後每一步都會跟著更新，從選單的「打開想法」可以接著做",  # type: ignore[attr-defined]
                          kept=flow.name, folder=str(self._ideas_dir()))

    def _song_kept(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        names = self.kept_ideas()
        return self._done(cmd, "存著的想法：" + "、".join(names) if names else "還沒有存過想法", ideas_kept=names)  # type: ignore[attr-defined]

    def _put_aside(self) -> None:
        """要開始別的想法了：手上這一份聊過東西、又還沒排成歌，先自動存起來。"""
        if self.flow is not None and self.flow.step != "plan" and self.flow.talk.log:
            self.flow.name = self.flow.name or self._free_name(self.flow.title())
            self._write_idea(self.flow)

    def _song_open(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song open <名字>：打開存著的想法，回到那時候的那一步。"""
        self._need(a, 1, None, "song open <名字>")  # type: ignore[attr-defined]
        name = " ".join(a)
        if name not in self.kept_ideas():
            raise self._exec_error(f"沒有存過「{name}」（有：{'、'.join(self.kept_ideas()) or '沒有'}）")  # type: ignore[attr-defined]
        try:
            flow = Flow.from_json(json.loads((self._ideas_dir() / f"{name}.idea.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise self._exec_error(f"「{name}」的檔案壞了，打不開：{exc}") from exc  # type: ignore[attr-defined]
        self._put_aside()
        flow.name, flow.home = name, ""  # 從存檔打開的會做成另一首
        if flow.step == "plan":  # 當初已經排成歌；從這裡打開是想再選一次旋律，做出另一首
            flow.chosen = 0
        self.flow = flow
        return self._song_resume(cmd, [])

    def write_song_notes(self, folder: Path) -> None:
        """存專案的時候，旁邊放一份人看得懂的：說過的話、旋律、每一段的安排。"""
        song = self.song  # type: ignore[attr-defined]
        if song is None:
            return
        state = self.recipe["ui"]["song"]  # type: ignore[attr-defined]
        text = Flow.from_json(state["flow"]).words() if state.get("flow") else f"# {song.title}\n\n{state.get('request') or ''}\n"
        rows = [f"{i}. {s.name}：第 {song.start_bar(i - 1) + 1}～{song.start_bar(i - 1) + s.bars} 小節，強度 {s.energy}，"
                f"{'、'.join(INSTRUMENTS[k].name for k in s.players)}，{INSTRUMENTS[s.lead].name}唱旋律"
                + (f"，留著 {len(state['versions'].get(str(i), []))} 個版本" if state["versions"].get(str(i)) else "，還沒寫")
                for i, s in enumerate(song.sections, 1)]
        head = f"每分鐘 {song.bpm:g} 拍，一小節 {song.beats} 拍，{song.root} {MODE_NAMES[song.mode]}"
        write_text(folder / speak.tr("這首歌的筆記.txt"), speak.tr("\n".join([text.rstrip(), "", "## 段落安排", "", head, "", *rows, ""])))

    def _the_flow(self) -> Flow:
        if self.flow is None:
            raise self._exec_error("還沒開始聊。用 `song start <想要的歌>` 說說你想要什麼")  # type: ignore[attr-defined]
        return self.flow

    def _flow_done(self, cmd: ParsedCommand, message: str, **data: Any) -> "CommandResult":
        self._keep_flow()
        self._tidy_tunes()
        return self._done(cmd, message, flow=self.flow.step if self.flow else "", **data)  # type: ignore[attr-defined]

    def _decider(self) -> Decider:
        return Decider(self.runtime.language(), self._the_flow().talk, self.wish, self._seed())  # type: ignore[attr-defined]

    # ───────────── 聊想法 ─────────────
    def _song_fresh(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song fresh：聊到一半的先存起來，接下來是一首全新的歌。"""
        self._need(a, 0, 0, "song fresh")  # type: ignore[attr-defined]
        self._put_aside()
        self.flow = None
        return self._done(cmd, "開始一首新的", want=True)  # type: ignore[attr-defined]

    def _song_auto(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song auto [想要的歌]：不再問了。沒決定的全部由 Eunomos 決定，直接建立專案，接著就可以寫音符。"""
        if self.flow is None or self.flow.chosen:
            self.flow = Flow()
        flow = self.flow
        self._steps = (0, 3)
        if a:
            self._song_says("正在聽你說的話")  # type: ignore[attr-defined]
            flow.talk.hear(self.runtime.language(), " ".join(a))  # type: ignore[attr-defined]
        flow.talk.over = True
        i = next((k for k, t in enumerate(flow.tunes) if t.own), None)  # 他自己的旋律最優先
        if i is None and self.flow_solo:
            said, self.flow = flow.talk.said() or "鋼琴獨奏", None
            self._keep_flow()
            return self._song_mine(cmd, [said])  # type: ignore[attr-defined]
        if i is None and (flow.changed or not flow.tunes):
            self._song_says("正在決定旋律的樣子")  # type: ignore[attr-defined]
            t = self._decider().tune([])
            self._steps = (1, 3)
            self._song_says(f"正在寫主旋律：{INSTRUMENTS[t.lead].name}，每分鐘 {t.bpm:g} 拍")  # type: ignore[attr-defined]
            tunes.write(self._composer(t.song()), t, [], MUSIC_SLOTS, self._seed(), self._check_cancel)  # type: ignore[attr-defined]
            flow.tunes, flow.changed = [t], False
        r = self._arrange(cmd, i or 0)
        r.data.pop("flow", None)  # 不停在段落表，後面接著寫
        return r

    def _song_start(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """從頭聊一首新歌。不動目前的專案。"""
        self._need(a, 1, None, "song start <想要的歌>")  # type: ignore[attr-defined]
        self._put_aside()
        self.flow = Flow()
        return self._song_talk(cmd, a)

    def _song_talk(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """他說的一句話。聽懂、記下原話，再問下一件事；聊完以後說的話也收進那一頁。"""
        self._need(a, 1, None, "song talk <你的話>")  # type: ignore[attr-defined]
        if self.flow is None:
            self.flow = Flow()
        flow, said = self.flow, " ".join(a)
        self._steps = (0, 0)  # 問問題的時候沒有「完成幾成」可以說
        lm = self.runtime.language()  # type: ignore[attr-defined]
        self._song_says("正在聽你說的話")  # type: ignore[attr-defined]
        talk = Talk(**json.loads(json.dumps(flow.talk.to_json())))  # 中途出錯，就像沒說過
        talk.hear(lm, said)
        self._song_says("正在想要問什麼")  # type: ignore[attr-defined]
        q = talk.ask(lm, self._seed(), self._known())  # type: ignore[attr-defined]
        flow.changed = flow.changed or bool(flow.tunes)
        flow.talk = talk
        return self._flow_done(cmd, q or "聊到這裡就夠了，這是你說過的話：\n" + talk.sheet(), ask=q)

    def _known(self) -> frozenset[str]:
        """「選項」裡已經決定的，就不用再問。"""
        w = self.wish  # type: ignore[attr-defined]
        return frozenset(k for k, on in (("速度", w.bpm or w.pace), ("聲音", w.players or w.lead or w.solo), ("起伏", w.curve)) if on)

    def _song_page(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song page：聊到這裡就好；song page <欄位> [內容]：自己改那一頁的一格，不寫內容就是清掉。"""
        flow = self._the_flow()
        if a:
            if a[0] not in SLOTS:
                raise self._exec_error(f"那一頁沒有「{a[0]}」（可用：{'、'.join(SLOTS)}）")  # type: ignore[attr-defined]
            flow.talk.write(a[0], " ".join(a[1:]))
            flow.changed = flow.changed or bool(flow.tunes)
        flow.talk.over = True
        return self._flow_done(cmd, flow.talk.sheet() or "那一頁是空的，全部交給 Eunomos", page=True)

    def _song_resume(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """接著上次做到一半的歌。"""
        flow = self._the_flow()
        if flow.step == "plan":
            raise self._exec_error("上一首已經排好段落，打開那個專案就能接著做")  # type: ignore[attr-defined]
        if flow.step == "ask":
            q = next((text for who, text in reversed(flow.talk.log) if who == "你"), "") or "想做什麼樣的歌？"
            return self._flow_done(cmd, q, ask=q)
        return self._refresh_tunes(cmd, "接著上次做到一半的歌", flow.step == "page")

    def _song_leave(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """放下還沒做完的新歌。說過的話還在，`song resume` 可以接回來。"""
        self._the_flow()
        return self._done(cmd, "先放著。想接著做的時候，再按「接著做」", flow="leave")  # type: ignore[attr-defined]

    # ───────────── 主旋律 ─────────────
    def _song_tunes(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song tunes：寫三條；song tunes <第幾條>：只重寫那一條。使用者自己哼的留著。"""
        self._need(a, 0, 1, "song tunes [第幾條]")  # type: ignore[attr-defined]
        flow = self._the_flow()
        only = self._tune_no(a[0]) if a else None
        if self.flow_solo:
            raise self._exec_error("鋼琴獨奏有自己的寫法，不用先挑旋律。用 `song mine <你的畫面>` 直接寫")  # type: ignore[attr-defined]
        flow.talk.over = True
        own = [t for t in flow.tunes if t.own]
        made = list(flow.tunes) if only is not None else []
        todo = [only] if only is not None else list(range(tunes.COUNT))
        steps = len(todo) + 1
        self._steps = (0, steps)
        self._song_says("正在決定旋律的樣子")  # type: ignore[attr-defined]
        d = self._decider()
        for i in todo:  # 先全部決定好再寫：兩個模型輪流用記憶體，換來換去很慢
            made[i:i + 1] = [d.tune([t for j, t in enumerate(made) if j != i])]
        composer = self._composer(made[todo[0]].song())  # type: ignore[attr-defined]
        for k, i in enumerate(todo, 1):
            t = made[i]
            self._steps = (k, steps)
            self._song_says(f"正在寫第 {i + 1} 條：{INSTRUMENTS[t.lead].name}，每分鐘 {t.bpm:g} 拍")  # type: ignore[attr-defined]
            self._check_cancel()  # type: ignore[attr-defined]
            tunes.write(composer, t, [x for x in made if x is not t], MUSIC_SLOTS, self._seed(), self._check_cancel)  # type: ignore[attr-defined]
            self._listen_to(t)
        flow.tunes = made if only is not None else made + own
        flow.chosen, flow.changed = 0, flow.changed and only is not None
        return self._flow_done(cmd, self._tune_list())

    @property
    def flow_solo(self) -> bool:
        """他要的是鋼琴獨奏：有自己的寫法，不挑旋律。"""
        flow = self._the_flow()
        return bool(self.wish.over(type(self.wish).heard(flow.talk.said())).solo)  # type: ignore[attr-defined]

    def _tune_list(self) -> str:
        rows = [f"{i}. {t.words()}。寫的是「{t.source}」" for i, t in enumerate(self._the_flow().tunes, 1)]
        return "用 `song tune 1` 選一條：\n" + "\n".join(rows)

    def _tune_no(self, text: str) -> int:
        flow = self._the_flow()
        if not text.isdigit() or not 1 <= int(text) <= len(flow.tunes):
            raise self._exec_error(f"現在有 {len(flow.tunes)} 條旋律，沒有第 {text} 條" if flow.tunes else "還沒有旋律，先用 `song tunes` 寫三條")  # type: ignore[attr-defined]
        return int(text) - 1

    def _tunes_dir(self) -> Path:
        return Path(self.workspace_dir) / "tunes"  # type: ignore[attr-defined]

    def _tidy_tunes(self) -> None:
        """清掉自己做的、已經沒有旋律在用的試聽檔。"""
        home = self._tunes_dir()
        used = {Path(t.audio) for t in (self.flow.tunes if self.flow else [])}
        for old in home.glob("t*") if home.is_dir() else []:
            if old.is_dir() and not any(old in p.parents for p in used):
                shutil.rmtree(old, ignore_errors=True)

    def _listen_to(self, t: Tune) -> None:
        """做出試聽檔，和整首歌走同一套演奏和混音。"""
        from .executor import ConsoleSession

        home = self._tunes_dir()
        n = next(k for k in range(1, 10_000) if not (home / f"t{k}").exists())
        small = ConsoleSession(home / f"t{n}", self.host_kind, projects_dir=home / f"t{n}" / "projects", ffmpeg=self.ffmpeg)  # type: ignore[attr-defined]
        song = t.song()
        cmd = ParsedCommand(0, "", "song", ())
        small._open_song(cmd, song)

        def put(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            small._put(m, rec, song, [t.played()], [0], set())
            return "", {}

        small._edit_apply(cmd, put)
        small._cmd_balance(cmd)
        r = small._cmd_run(cmd)
        t.audio = str(next(Path(r.data["version_dir"]).glob("*.wav")))

    def _song_tune(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song tune <第幾條>：就用這條，排出段落。song tune <第幾條> bpm|lead|back <值>：自己改這一條。"""
        self._need(a, 1, 3, "song tune <第幾條> [bpm|lead|back <值>]")  # type: ignore[attr-defined]
        flow, i = self._the_flow(), self._tune_no(a[0])
        if len(a) == 1:
            return self._arrange(cmd, i)
        t = replace(flow.tunes[i])
        what = a[1].lower()
        self._steps = (0, 1)
        self._song_says("正在改這條旋律")  # type: ignore[attr-defined]
        if what == "bpm" and len(a) == 3:
            t.bpm = float(min(200.0, max(40.0, self._f(a[2], "速度"))))  # type: ignore[attr-defined]
        elif what in ("lead", "back") and len(a) == 3 and (what == "lead" or t.back):
            self._recast(t, what, find_sound(a[2]).key)
        else:
            raise self._exec_error("可以改 bpm（速度）、lead（誰唱）、back（誰伴奏），例如 `song tune 1 bpm 90`")  # type: ignore[attr-defined]
        self._listen_to(t)
        flow.tunes[i] = t
        flow.chosen = 0
        return self._flow_done(cmd, f"第 {i + 1} 條改成：{t.words()}")

    def _recast(self, t: Tune, part: str, key: str) -> None:
        """換人唱或換人伴奏，音不變；唱不到的整條移八度。"""
        inst = INSTRUMENTS[key]
        other = t.back if part == "lead" else t.lead
        if key == other or key in ("drums", "timpani"):
            raise EditError(f"{inst.name}不能{'唱這條旋律' if part == 'lead' else '替它伴奏'}")
        old = INSTRUMENTS[getattr(t, part)].program
        mine = [n for n in t.played() if n.program == old]
        rest = [n for n in t.played() if n.program != old]
        by = min(range(-48, 49, 12), key=lambda x: (sum(not inst.low <= n.pitch + x <= inst.high for n in mine), abs(x)))

        def reach(p: int) -> int:  # 整條移了還是唱不到的幾個音，自己再移八度，不要丟掉
            while p < inst.low:
                p += 12
            while p > inst.high:
                p -= 12
            return p

        moved = [Note(n.start, n.dur, reach(n.pitch + by), inst.program) for n in mine]
        t.notes = [[n.start, n.dur, n.pitch, n.program] for n in sorted(rest + moved)]
        setattr(t, part, key)

    def _song_say(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """挑旋律的時候用說的：「第二條慢一點」「就第一條」「都不要，再熱鬧一點」。"""
        self._need(a, 1, None, "song say <你的話>")  # type: ignore[attr-defined]
        flow, said = self._the_flow(), " ".join(a)
        if flow.step != "tunes":
            return self._song_talk(cmd, a)
        self._steps = (0, 0)
        self._song_says("正在聽你說的話")  # type: ignore[attr-defined]
        lm = self.runtime.language()  # type: ignore[attr-defined]
        rows = "\n".join(f"第 {i} 條：{t.words()}" for i, t in enumerate(flow.tunes, 1))
        q = f"他正在聽幾條旋律，要挑一條：\n{rows}\n\n他說：「{said}」\n"
        does = self._plainly(said) or lm.ask(q + "他要做什麼？\n" + "\n".join(SAID), _obj(do={"type": "string", "enum": list(SAID)}), 1, 0.0, ASKER)["do"]
        what = SAID[does]
        if what == "page":
            talk = Talk(**json.loads(json.dumps(flow.talk.to_json())))
            talk.hear(lm, said)
            flow.talk, flow.changed = talk, True
            return self._flow_done(cmd, "記下來了。要照新的內容重寫，就再寫三條", page=True)
        if what == "all":
            more = "，".join(x for x in re.split("[，,。；;！!]", said) if x.strip() and not re.search("都不|全部|重寫|重來", x))
            if more:  # 「都不要，再熱鬧一點」：後半句收進那一頁
                flow.talk.now = ""
                flow.talk.hear(lm, more)
            return self._song_tunes(cmd, [])
        i = self._which(lm, q, said)
        t = flow.tunes[i]
        if what == "pick":
            return self._arrange(cmd, i)
        if what == "write":
            return self._song_tunes(cmd, [str(i + 1)])
        if what in ("faster", "slower"):
            said_bpm = re.search(r"(?<!\d)(\d{2,3})(?!\d)", said)
            bpm = float(said_bpm[1]) if said_bpm else round(t.bpm * (1.15 if what == "faster" else 0.87))
            return self._song_tune(cmd, [str(i + 1), "bpm", f"{bpm:g}"])
        found = [k for k in tunes.named(said) if k not in ("drums", "timpani")]
        part = "back" if t.back and re.search("伴奏", said) else "lead"
        names = {INSTRUMENTS[k].name: k for k in (tunes.BACK if part == "back" else tunes.SING) if k not in (t.lead, t.back)}
        key = found[-1] if found else names[lm.ask(q + "換成哪一件最合適？", _obj(sound={"type": "string", "enum": list(names)}), 1, 0.0, ASKER)["sound"]]
        return self._song_tune(cmd, [str(i + 1), part, key])

    @staticmethod
    def _plainly(said: str) -> str:
        """小模型常聽錯、但是看字就知道的幾種。"""
        want = {v: k for k, v in SAID.items()}
        if len(said) > 24:
            return ""
        if re.search("重寫|重來|都不要|都不喜歡|都不好", said):
            return want["all" if re.search("都|全部|三條", said) else "write"]
        if re.search("太快|慢一|慢點|再慢|放慢", said):
            return want["slower"]
        if re.search("太慢|快一|快點|再快|加快", said):
            return want["faster"]
        if re.search("換|改", said) and any(k not in ("drums", "timpani") for k in tunes.named(said)):
            return want["swap"]
        if re.search(r"^(我?(要|選|用|就|喜歡)+(用|選|是)?)?第?[1-9一二三四五](條|個|首)(吧|好了|就好)?[。！]?$", said):
            return want["pick"]
        return ""

    def _which(self, lm: Any, q: str, said: str) -> int:
        count = len(self._the_flow().tunes)
        m = re.search(r"([1-9一二兩三四五])\s*(?:條|個|首)|第\s*([1-9一二三四五])", said)
        if m:
            x = m[1] or m[2]
            i = int(x) if x.isdigit() else {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5}[x]
            if i <= count:
                return i - 1
        names = [f"第 {i} 條" for i in range(1, count + 1)]
        return names.index(lm.ask(q + "他說的是哪一條？", _obj(which={"type": "string", "enum": names}), 1, 0.0, ASKER)["which"])

    def _hum_tune(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """hum tune [想要的歌]：把哼的旋律放進流程，當成主旋律。"""
        m = self.hummed  # type: ignore[attr-defined]
        flow = self.flow
        if flow is None or flow.chosen:  # 沒有做到一半的歌，就從這條旋律開始聊
            flow = self.flow = Flow()
        lead = self.wish.lead or next((k for k in self.wish.players if k in tunes.SING), "piano")  # type: ignore[attr-defined]
        inst = INSTRUMENTS[lead]
        notes = [Note(n.start, n.dur, n.pitch, inst.program) for n in m.into_range(inst.low, inst.high).notes]
        t = Tune(HUMMED, MODE_NAMES[m.mode], "", "平常", lead, "", m.bpm, m.beats, m.root, m.mode, min(24, max(2, m.bars)),
                 [[n.start, n.dur, n.pitch, n.program] for n in notes], own=True, heads=list(m.heads))
        self._steps = (0, 1)
        self._song_says("正在放進你的旋律")  # type: ignore[attr-defined]
        self._listen_to(t)
        flow.tunes = [x for x in flow.tunes if not x.own] + [t]
        if a:
            self._song_says("正在聽你說的話")  # type: ignore[attr-defined]
            flow.talk.hear(self.runtime.language(), " ".join(a))  # type: ignore[attr-defined]
        flow.talk.over = True  # 有旋律就能寫了，不再追問
        return self._flow_done(cmd, "收到你的旋律了", page=flow.step == "page")

    # ───────────── 段落 ─────────────
    def _arrange(self, cmd: ParsedCommand, i: int) -> "CommandResult":
        """選好旋律：排出段落，建立專案。還沒有寫音符，使用者可以先改。"""
        flow = self._the_flow()
        t = flow.tunes[i]
        self._steps = (0, 2)
        self._song_says("正在取歌名")  # type: ignore[attr-defined]
        d = self._decider()
        title = d.title() if flow.talk.sheet() else "新歌"
        self._steps = (1, 2)
        self._song_says(f"「{title}」：正在排段落")  # type: ignore[attr-defined]
        song = form.arrange(d, t, title)
        sung, lines, theme = None, None, None
        if t.own:
            sung, lines = share(song, Melody(t.played(), t.bpm, t.beats, t.root, t.mode, 0.0, exact=True, heads=list(t.heads)))
        else:
            theme = Take(t.played(), INSTRUMENTS[t.lead].program, 0, bars=t.bars)
        flow.chosen = i + 1
        self._request = flow.talk.said() or t.source
        state = ((self.recipe or {}).get("ui") or {}).get("song") or {}  # type: ignore[attr-defined]
        if flow.home and flow.home == str(self.recipe_path) and state and not state["versions"]:  # type: ignore[attr-defined]
            self._replan(cmd, song, sung, lines, theme, flow)  # 上次排的還沒寫音符：換掉它，不要多一個空的專案
        else:
            self._open_song(cmd, song, sung, lines, theme=theme, flow=flow.to_json())  # type: ignore[attr-defined]
            flow.home = str(self.recipe_path)  # type: ignore[attr-defined]
            self.recipe["ui"]["song"]["flow"] = flow.to_json()  # type: ignore[attr-defined]
        return self._flow_done(cmd, f"「{song.title}」排好了：{self._describe(song)}", recipe_path=str(self.recipe_path), plan=song.to_json())  # type: ignore[attr-defined]

    def _replan(self, cmd: ParsedCommand, song: Any, sung: Any, lines: Any, theme: Take | None, flow: Flow) -> None:
        """同一個專案換一條主旋律，段落、速度和樂器都照新的。可以復原。"""
        from .song_commands import pack

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            for tr in rec["tracks"]:
                if tr["id"] in m.groups:
                    m.del_group(tr["id"])
            rec["tracks"] = []
            for key in song.palette:
                m.add_group(self._add_song_track(rec, INSTRUMENTS[key]))  # type: ignore[attr-defined]
            self._name_sections(rec, song)  # type: ignore[attr-defined]
            m.set_tempo(0, song.bpm)
            m.set_timesig(0, song.beats, 4)
            rec["midi"]["time_signature"] = f"{song.beats}/4"
            rec["ui"]["scale"] = {"root": NOTE_NAMES[ROOTS.index(song.root)], "mode": song.mode}
            s = {"plan": song.to_json(), "request": self._request, "theme": None, "versions": {}, "chosen": {}, "flow": flow.to_json()}
            if sung:
                s["hum"] = pack(sung)
            if lines:
                s["lines"] = {str(k + 1): pack(x) for k, x in lines.items()}
            if theme:
                s["theme"] = self._store_takes([theme], {})[0]  # type: ignore[attr-defined]
            rec["ui"]["song"] = s
            return "換好旋律了", {}

        self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _song_arrange(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """還沒寫音符以前，把段落重新排一次。旋律不變。"""
        self._need(a, 0, 0, "song arrange")  # type: ignore[attr-defined]
        old, state = self._song()  # type: ignore[attr-defined]
        if not state.get("flow"):
            raise self._exec_error("這首歌不是從旋律開始的，不能重排段落")  # type: ignore[attr-defined]
        if state["versions"]:
            raise self._exec_error("已經寫了音符，不能整首重排。可以用 `song back` 回去選旋律，會另外開一首")  # type: ignore[attr-defined]
        self.flow = Flow.from_json(state["flow"])
        t = self.flow.tunes[self.flow.chosen - 1]
        self._steps = (0, 1)
        self._song_says("正在重新排段落")  # type: ignore[attr-defined]
        song = form.arrange(self._decider(), t, old.title)
        lines: dict[int, list[Note]] = {}
        if t.own:
            _, lines = share(song, Melody(t.played(), t.bpm, t.beats, t.root, t.mode, 0.0, exact=True, heads=list(t.heads)))

        def run(m: EditModel, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            for tr in rec["tracks"]:
                if tr["id"] in m.groups:
                    m.del_group(tr["id"])
            rec["tracks"] = []
            for key in song.palette:
                m.add_group(self._add_song_track(rec, INSTRUMENTS[key]))  # type: ignore[attr-defined]
            self._name_sections(rec, song)  # type: ignore[attr-defined]
            rec["ui"]["song"]["plan"] = song.to_json()
            if lines:
                rec["ui"]["song"]["lines"] = {str(k + 1): [[n.start, n.dur, n.pitch, n.program] for n in x] for k, x in lines.items()}
            return f"重新排好了：{self._describe(song)}", {"flow": "plan"}  # type: ignore[attr-defined]

        r = self._edit_apply(cmd, run)  # type: ignore[attr-defined]
        self._keep_flow()
        return r

    def _song_back(self, cmd: ParsedCommand, a: list[str]) -> "CommandResult":
        """song back [page|tunes]：回到前面的步驟。已經寫了音符的歌不會變，重選旋律會另外開一首。"""
        self._need(a, 0, 1, "song back [page|tunes]")  # type: ignore[attr-defined]
        state = (((self.recipe or {}).get("ui") or {}).get("song") or {}).get("flow")  # type: ignore[attr-defined]
        if state:
            self.flow = Flow.from_json(state)
        flow = self._the_flow()
        flow.chosen = 0
        flow.talk.over = True
        page = bool(a) and a[0] == "page"
        return self._refresh_tunes(cmd, "回到你說過的話" if page else "回到三條旋律", page)

    def _refresh_tunes(self, cmd: ParsedCommand, message: str, page: bool) -> "CommandResult":
        """試聽檔可能已經清掉了，要聽之前補回來。"""
        flow = self._the_flow()
        for t in [] if page else flow.tunes:
            if not Path(t.audio).is_file():
                self._steps = (0, 1)
                self._song_says("正在把旋律拿回來")  # type: ignore[attr-defined]
                self._listen_to(t)
        return self._flow_done(cmd, message, page=page)
