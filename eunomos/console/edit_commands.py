"""U2 編輯指令（ConsoleSession 的 mixin）：音符／量化／和弦／段落／速度／拍號／循環／軌道／音階／存檔／自動存檔。

所有編輯都走「複製模型 → 修改 → 驗證 recipe → 推入 undo 堆疊 → 通知」這一條路。
原始 MIDI 永不修改；編輯後的內容在 run／remix／export／check／save 前才寫成 `arrangement_edit_<N>.mid`。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import threading
import time
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from eunomos.engine import bars, controls
from eunomos.engine.midi_edit import (
    NOTE_NAMES,
    SCALES,
    EditError,
    EditModel,
    EditSyntaxError,
    parse_grid_quarters,
    parse_length_quarters,
    parse_pitch,
    pitch_name,
    split_range,
)
from eunomos.engine.midi_io import open_midi
from eunomos.engine.synth import PRESET_NAMES, PRESETS
from eunomos.files import safe_name, write_text
from eunomos.recipe.validator import validate_recipe_v1

from .parser import CommandSyntaxError, ParsedCommand
from .tool_commands import NOTE_TOOLS
from .tracks import BUILT_IN_SOUNDS, find_sound, new_track

EDIT_VERBS = {"note", "quantize", "chord", "section", "tempo", "timesig", "loop", "track", "scale", "autosave", "metro", "countin",
              "fx", "bus", "send", "route", "mute", "solo", "solosafe", "auto", "audio", "clip", "sampler", "step", "rec", "take", "song", "hum", "ctrl", "bars", "synth", "midi", "tone", "balance", "rename"}
MODEL_CHANGING_VERBS = {"note", "quantize", "chord", "tempo", "timesig", "track", "sampler", "step", "song", "hum", "ctrl", "bars", "synth", "midi"}
AUTOSAVE_KEEP = 20
_EDIT_FILE_RE = re.compile(r"^arrangement_edit_(\d+)\.mid$")
_AUTOSAVE_TS_RE = re.compile(r"_(\d{8}_\d{6}_\d{6})$")


def scale_pitch_classes(root: str, mode: str) -> frozenset[int]:
    """音階內的音級集合（0..11）。"""
    pc = parse_pitch(f"{root}4") % 12
    return frozenset((pc + iv) % 12 for iv in SCALES[mode])


class EditCommandsMixin:
    # 這些屬性由 ConsoleSession.__init__ 設定
    recipe: dict[str, Any] | None
    midi_path: Path | None

    # ───────────── 狀態與公開 API ─────────────
    def _init_edit_state(self) -> None:
        self._edit_model: EditModel | None = None
        self._midi_file_hash: str | None = None
        self._hash_paths: dict[str, Path] = {}
        self._orig_midi_path: Path | None = None
        self._undo_models: list[EditModel | None] = []
        self._redo_stack: list[tuple[dict[str, Any], str, EditModel | None]] = []
        self.on_edit_changed: list[Callable[[str, str], None]] = []
        self.last_callback_error: BaseException | None = None
        self._held_events: list[tuple[str, str]] | None = None
        self._holder = 0  # 哪一個執行緒的通知要先存著
        self._note_rev = self._stem_rev = 0  # 音符改到第幾次、現在的聲音是第幾次的音符
        self._edits = self._saved_edits = self._kept_edits = 0  # 改了幾次、存檔時是第幾次、自動存檔時是第幾次

    @property
    def unsaved(self) -> bool:
        """上次存檔以後有沒有改過任何東西（音符、混音、效果、自動化都算）。"""
        return self._edits != self._saved_edits

    def _mark_saved(self) -> None:
        self._saved_edits = self._kept_edits = self._edits

    @property
    def needs_autosave(self) -> bool:
        return self.unsaved and self._edits != self._kept_edits

    def _reset_edit_state(self) -> None:
        self._edit_model = None
        self._midi_file_hash = None
        self._hash_paths = {}
        self._undo_models = []
        self._redo_stack = []

    @property
    def edit_model(self) -> EditModel | None:
        """目前編輯中的 MIDI 模型（唯讀使用；請勿直接修改，改用指令）。還沒有打開專案回傳 None。"""
        return self._ensure_model() if self.midi_path is not None and self.recipe is not None else None

    def notes(self, track: str):
        """某軌的音符（含穩定 id），依開始時間排序。"""
        m = self.edit_model
        if m is None:
            raise self._exec_error("還沒有打開任何專案，請先執行 `load <recipe.json 或專案目錄>`")
        return m.notes(track)

    @property
    def edit_dirty(self) -> bool:
        m = self._edit_model
        return m is not None and m.content_hash() != self._midi_file_hash

    @property
    def sections(self) -> list[dict[str, Any]]:
        return [dict(s) for s in ((self.recipe or {}).get("sections") or [])]

    @property
    def loop_range(self) -> tuple[int, int] | None:
        """(起始小節, 結束小節)（含），未設定回傳 None。"""
        lp = ((self.recipe or {}).get("ui") or {}).get("loop")
        return (int(lp["start_bar"]), int(lp["end_bar"])) if lp else None

    @property
    def scale(self) -> tuple[str, str] | None:
        sc = ((self.recipe or {}).get("ui") or {}).get("scale")
        return (str(sc["root"]), str(sc["mode"])) if sc else None

    def scale_pitch_classes(self) -> frozenset[int] | None:
        sc = self.scale
        return scale_pitch_classes(*sc) if sc else None

    def _exec_error(self, msg: str) -> Exception:
        from .executor import ConsoleExecutionError

        return ConsoleExecutionError(msg)

    def hold_edit_events(self) -> None:
        """背景執行緒做編輯時先把通知存著，介面只能在主執行緒更新。"""
        self._held_events, self._holder = [], threading.get_ident()

    def release_edit_events(self) -> None:
        held, self._held_events = self._held_events, None
        for kind, raw in held or []:
            self._fire_edit_changed(kind, raw)

    def _fire_edit_changed(self, kind: str, raw: str) -> None:
        if self._held_events is not None and threading.get_ident() == self._holder:  # 使用者在主執行緒改的照樣馬上顯示
            self._held_events.append((kind, raw))
            return
        for cb in list(self.on_edit_changed):
            try:
                cb(kind, raw)
            except Exception as exc:  # GUI 回呼出錯不應中斷指令；留給呼叫端檢查
                self.last_callback_error = exc

    # ───────────── 模型建立／undo 快照 ─────────────
    def _groups_from_recipe(self, recipe: dict[str, Any]) -> dict[str, list[str]]:
        return {t["id"]: list(t.get("source_tracks") or [t["id"]]) for t in recipe.get("tracks", [])}

    def _read_notes(self, midi: Path, recipe: dict[str, Any]) -> EditModel:
        m = EditModel.from_midi(midi, self._groups_from_recipe(recipe))
        m.put_own((recipe.get("ui") or {}).get("own") or {})
        return m

    def _ensure_model(self) -> EditModel:
        if self._edit_model is None:
            if self.midi_path is None or self.recipe is None:
                raise self._exec_error("還沒有打開任何專案，請先執行 `load <recipe.json 或專案目錄>`")
            m = self._read_notes(self.midi_path, self.recipe)
            self._edit_model = m
            self._midi_file_hash = m.content_hash()
            self._hash_paths[self._midi_file_hash] = Path(self.midi_path)
        return self._edit_model

    def _push_undo(self, prev_recipe: dict[str, Any], raw: str, prev_model: EditModel | None = None) -> None:
        if prev_model is None and self.midi_path is not None and self.recipe is not None:
            try:
                prev_model = self._ensure_model()
            except Exception:  # MIDI 讀不到時不阻擋一般指令
                prev_model = None
        self._undo_stack.append((copy.deepcopy(prev_recipe), raw))  # type: ignore[attr-defined]
        self._undo_models.append(prev_model)
        self._edits += 1
        self._redo_stack.clear()  # 任何新編輯都讓「重做」失效

    def _invalidate_stems(self) -> None:
        self._stem_state = None  # type: ignore[attr-defined]
        self._note_rev += 1
        self._stem_lufs_cache.clear()  # type: ignore[attr-defined]
        self._stem_balance_cache.clear()  # type: ignore[attr-defined]
        self._stem_eq_cache.clear()  # type: ignore[attr-defined]

    @property
    def stems_stale(self) -> bool:
        """聲音算好了，但算的途中音符又改過。"""
        return self._stem_state is not None and self._stem_rev != self._note_rev  # type: ignore[attr-defined]

    def _edit_apply(
        self,
        cmd: ParsedCommand,
        fn: Callable[[EditModel | None, dict[str, Any]], tuple[str, dict[str, Any]]],
        needs_model: bool = True,
    ):
        from .executor import CommandResult, ConsoleExecutionError

        recipe = self._require_loaded()  # type: ignore[attr-defined]
        base = self._ensure_model() if needs_model else self._edit_model
        model = None
        if needs_model:
            model = base.clone()  # type: ignore[union-attr]
            model.set_groups(self._groups_from_recipe(recipe))
        candidate = copy.deepcopy(recipe)
        try:
            msg, data = fn(model, candidate)
        except EditSyntaxError as exc:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, str(exc)) from exc
        except EditError as exc:
            raise ConsoleExecutionError(str(exc)) from exc
        if model is not None:
            own = model.own_places()
            if own or (candidate.get("ui") or {}).get("own"):
                candidate.setdefault("ui", {})["own"] = own
        validate_recipe_v1(candidate)
        self._push_undo(recipe, cmd.raw, base)
        self.recipe = candidate
        if model is not None:
            self._edit_model = model
        self._history.append(cmd.raw)  # type: ignore[attr-defined]
        if cmd.op in MODEL_CHANGING_VERBS:
            self._invalidate_stems()
        elif cmd.op in ("audio", "clip", "take"):
            self._sync_audio_stems()  # type: ignore[attr-defined]
        self._fire_edit_changed(cmd.op, cmd.raw)
        data = {"kind": cmd.op, **data}
        return CommandResult(op=cmd.op, raw=cmd.raw, ok=True, message=msg, data=data)

    # ───────────── 輸出檔 ─────────────
    def _project_dir(self) -> Path:
        rp = getattr(self, "recipe_path", None)
        if rp is not None and Path(rp).parent.is_dir():
            return Path(rp).parent
        if self.midi_path is not None and Path(self.midi_path).parent.is_dir():
            return Path(self.midi_path).parent
        return Path(self.workspace_dir)  # type: ignore[attr-defined]

    def _next_edit_path(self) -> Path:
        d = self._project_dir()
        used = [int(m.group(1)) for p in d.glob("arrangement_edit_*.mid") if (m := _EDIT_FILE_RE.match(p.name))]
        used += [int(m.group(1)) for p in self._hash_paths.values() if (m := _EDIT_FILE_RE.match(p.name))]
        return d / f"arrangement_edit_{(max(used) + 1) if used else 1}.mid"

    def _flush_edit_midi(self) -> Path | None:
        """若編輯內容與目前 MIDI 檔不同，寫成新的 arrangement_edit_<N>.mid 並讓 recipe 指向它。"""
        m = self._edit_model
        if m is None or self.recipe is None:
            return None
        h = m.content_hash()
        if h == self._midi_file_hash:
            return None
        path = self._hash_paths.get(h)
        if path is None or not Path(path).is_file():
            path = self._next_edit_path()
            m.to_midi(path)
            self._hash_paths[h] = path
        self.midi_path = Path(path)
        self._midi_file_hash = h
        self._sync_midi_ref()
        return Path(path)

    def _sync_midi_ref(self) -> None:
        if self.recipe is None or self.midi_path is None:
            return
        mp = Path(self.midi_path)
        init = (getattr(self, "initial_recipe", None) or {}).get("midi")
        if self._orig_midi_path is not None and mp == self._orig_midi_path and init:
            self.recipe["midi"].update(copy.deepcopy(init))
            return
        blk = self.recipe["midi"]
        blk["filename"] = mp.name
        blk["sha1"] = hashlib.sha1(mp.read_bytes()).hexdigest()
        try:
            blk["length_s"] = round(float(open_midi(mp).length), 3)
        except Exception:
            pass

    # ───────────── 參數解析小工具 ─────────────
    @staticmethod
    def _ids(tokens: list[str]) -> list[int]:
        out = []
        for t in tokens:
            if not re.fullmatch(r"\d+", t):
                raise EditSyntaxError(f"音符 id 必須是整數（收到 `{t}`）")
            out.append(int(t))
        if not out:
            raise EditSyntaxError("需要至少一個音符 id")
        return out

    @staticmethod
    def _int(tok: str, what: str) -> int:
        try:
            return int(tok)
        except ValueError as exc:
            raise EditSyntaxError(f"{what} 必須是整數（收到 `{tok}`）") from exc

    @staticmethod
    def _need(args: list[str], lo: int, hi: int | None, usage: str) -> None:
        if len(args) < lo or (hi is not None and len(args) > hi):
            raise EditSyntaxError(f"參數數量不對；用法：{usage}")

    def _rng(self, m: EditModel, tok: str) -> tuple[int, int]:
        a, b = split_range(tok, m.parse_position)
        if a >= b:
            raise EditSyntaxError(f"範圍 `{tok}` 的起點必須早於終點")
        return a, b

    # ───────────── note ─────────────
    def _cmd_note(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])
        if sub in NOTE_TOOLS:
            return self._note_tool(cmd)  # type: ignore[attr-defined]
        if sub in ("lock", "unlock"):
            return self._note_lock(cmd, sub == "lock")  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]):
            if sub == "add":
                self._need(a, 4, 5, "note add <軌> <位置> <音高> <長度> [力度=80]")
                tick = m.parse_position(a[1])
                pitch = parse_pitch(a[2])
                dur = m.quarters_to_ticks(parse_length_quarters(a[3]))
                vel = self._int(a[4], "力度") if len(a) > 4 else 80
                nid = m.add_note(a[0], tick, pitch, dur, vel)
                return f"已新增音符 id {nid}（{a[0]} {m.format_position(tick)} {pitch_name(pitch)}）", {"ids": [nid]}
            if sub == "del":
                self._need(a, 2, None, "note del <軌> <id…> 或 note del <軌> range <位置>-<位置> [音高下限-上限]")
                if a[1].lower() == "range":
                    self._need(a, 3, 4, "note del <軌> range <位置>-<位置> [音高下限-上限]")
                    t0, t1 = self._rng(m, a[2])
                    p0 = p1 = None
                    if len(a) == 4:
                        p0, p1 = split_range(a[3], parse_pitch)
                    ids = m.select_range(a[0], t0, t1, p0, p1)
                else:
                    ids = self._ids(a[1:])
                n = m.delete_notes(a[0], ids)
                return f"已刪除 {n} 個音符", {"ids": ids}
            if sub == "move":
                self._need(a, 3, None, "note move <軌> <id…> [+/-拍數] [+/-半音]")
                ids = [t for t in a[1:] if not t.startswith(("+", "-"))]
                deltas = [t for t in a[1:] if t.startswith(("+", "-"))]
                if not 1 <= len(deltas) <= 2:
                    raise EditSyntaxError("note move 需要 1～2 個帶正負號的位移（拍數、半音）")
                dq = parse_length_quarters(deltas[0])
                dsemi = self._int(deltas[1], "半音") if len(deltas) > 1 else 0
                m.move_notes(a[0], self._ids(ids), m.quarters_to_ticks(dq), dsemi)
                return f"已移動 {len(ids)} 個音符（{deltas[0]} 拍、{dsemi:+d} 半音）", {"ids": [int(i) for i in ids]}
            if sub == "len":
                self._need(a, 3, None, "note len <軌> <id…> <長度>")
                ids = self._ids(a[1:-1])
                dur = m.quarters_to_ticks(parse_length_quarters(a[-1]))
                m.set_length(a[0], ids, dur)
                return f"已設定 {len(ids)} 個音符長度為 {a[-1]}", {"ids": ids}
            if sub == "vel":
                self._need(a, 3, None, "note vel <軌> <id…> <力度>")
                ids = self._ids(a[1:-1])
                m.set_velocity(a[0], ids, self._int(a[-1], "力度"))
                return f"已設定 {len(ids)} 個音符力度為 {a[-1]}", {"ids": ids}
            if sub == "copy":
                low = [t.lower() for t in a]
                if "to" not in low[1:]:
                    raise EditSyntaxError("用法：note copy <軌> <id…> to <位置> [目標軌]")
                ti = low.index("to", 1)
                ids = self._ids(a[1:ti])
                rest = a[ti + 1 :]
                self._need(rest, 1, 2, "note copy <軌> <id…> to <位置> [目標軌]")
                tick = m.parse_position(rest[0])
                new = m.copy_notes(a[0], ids, tick, rest[1] if len(rest) > 1 else None)
                return f"已複製 {len(new)} 個音符到 {rest[0]}（新 id：{' '.join(map(str, new))}）", {"ids": new}
            if sub == "import":
                self._need(a, 2, 4, "note import <軌> <檔.mid> [at <位置>]")
                if len(a) == 3 or (len(a) == 4 and a[2].lower() != "at"):
                    raise EditSyntaxError("用法：note import <軌> <檔.mid> [at <位置>]")
                src = Path(a[1]) if Path(a[1]).is_absolute() else self._project_dir() / a[1]
                try:
                    other = EditModel.from_midi(src)
                except Exception as exc:
                    raise EditError(f"無法讀取 MIDI 檔 `{a[1]}`：{exc}") from exc
                off = m.parse_position(a[3]) if len(a) == 4 else 0
                k = m.tpb / other.tpb
                new = [m.add_note(a[0], off + int(round(n.start * k)), n.pitch, max(1, int(round(n.dur * k))), n.vel)
                       for key in other.keys() for n in other.notes(key)]
                if not new:
                    raise EditError(f"`{a[1]}` 裡沒有音符")
                for key in other.keys():  # 彎音、調變、表情也要跟著進來
                    for which in controls.used(other, key):
                        pts = [(off + int(round(t * k)), v) for t, v in controls.points(other, key, which)]
                        controls.clear(m, a[0], which, pts[0][0], pts[-1][0] + 1)
                        controls.put(m, a[0], which, pts)
                return f"已把 {len(new)} 個音符放進 {a[0]}", {"ids": new}
            raise EditSyntaxError(f"不支援的 note 子指令：`{sub}`（支援 add／del／move／len／vel／copy／import／{'／'.join(NOTE_TOOLS)}）")

        def mine(m: EditModel, rec: dict[str, Any]):
            msg, data = run(m, rec)
            if sub in ("add", "move", "len", "vel", "copy", "import"):
                low = [t.lower() for t in a]
                rest = a[low.index("to", 1) + 1:] if sub == "copy" else []
                self._touched(m, rest[1] if len(rest) > 1 else a[0], data["ids"])
            return msg, data

        return self._edit_apply(cmd, mine)

    def _touched(self, m: EditModel, key: str, ids: list[int]) -> None:
        """使用者親手改過的音記下來，AI 重寫時會留著。AI 自己改的不算。"""
        if not getattr(self, "_ai_hands", False):
            m.own(key, ids)

    def _cmd_quantize(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(m: EditModel, rec: dict[str, Any]):
            track, grid = a[0], parse_grid_quarters(a[1])
            rest = a[2:]
            strength = Fraction(100)
            rng = None
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok.lower() == "range":
                    if i + 1 >= len(rest):
                        raise EditSyntaxError("range 後需要 <位置>-<位置>")
                    rng = self._rng(m, rest[i + 1])
                    i += 2
                elif re.fullmatch(r"\d+(\.\d+)?%?", tok):
                    strength = Fraction(tok.rstrip("%"))
                    i += 1
                else:
                    raise EditSyntaxError(f"無法解析量化參數 `{tok}`；用法：quantize <軌> <格> [強度%] [range 位置-位置]")
            n = m.quantize(track, grid, strength, rng)
            return f"已量化 {n} 個音符（格 {a[1]}、強度 {strength}%）", {"count": n}

        return self._edit_apply(cmd, run)

    def _cmd_chord(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, 5, 6, "chord <軌> <位置> <根音> <型態> <長度> [力度]")
            tick = m.parse_position(a[1])
            root = parse_pitch(a[2], default_octave=4)
            dur = m.quarters_to_ticks(parse_length_quarters(a[4]))
            vel = self._int(a[5], "力度") if len(a) > 5 else 80
            ids = m.add_chord(a[0], tick, root, a[3].lower(), dur, vel)
            self._touched(m, a[0], ids)
            return f"已放上和弦 {pitch_name(root)}{a[3]}（{len(ids)} 音，id {' '.join(map(str, ids))}）", {"ids": ids}

        return self._edit_apply(cmd, run)

    # ───────────── section ─────────────
    def _find_section(self, rec: dict[str, Any], name: str) -> dict[str, Any]:
        secs = rec.get("sections") or []
        for s in secs:
            if s["name"] == name:
                return s
        pref = [s for s in secs if s["name"].lower().startswith(name.lower())]
        if len(pref) == 1:
            return pref[0]
        raise EditError(f"找不到段落 `{name}`（目前段落：{', '.join(s['name'] for s in secs) or '無'}）")

    def _cmd_section(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])

        def run(_m, rec: dict[str, Any]):
            secs: list[dict[str, Any]] = rec.setdefault("sections", [])
            if sub == "add":
                self._need(a, 2, 2, "section add <名稱> <小節>")
                name, bar = a[0], self._int(a[1], "小節")
                if bar < 1:
                    raise EditSyntaxError("小節必須 >= 1")
                if any(s["name"] == name for s in secs):
                    raise EditError(f"段落 `{name}` 已存在")
                if any(int(s["bar_start"]) == bar for s in secs):
                    raise EditError(f"第 {bar} 小節已經是某段落的起點")
                inside = next((s for s in secs if int(s["bar_start"]) < bar <= int(s["bar_end"])), None)
                nxt = min((int(s["bar_start"]) for s in secs if int(s["bar_start"]) > bar), default=None)
                if inside is not None:
                    new_end = int(inside["bar_end"])
                    inside["bar_end"] = bar - 1
                elif nxt is not None:
                    new_end = nxt - 1
                else:
                    new_end = max([bar] + [int(s["bar_end"]) for s in secs])
                secs.append({"name": name, "bar_start": bar, "bar_end": new_end})
                secs.sort(key=lambda s: int(s["bar_start"]))
                return f"已新增段落 `{name}`（第 {bar}～{new_end} 小節）", {"name": name}
            if sub == "move":
                self._need(a, 2, 2, "section move <名稱> <小節>")
                s = self._find_section(rec, a[0])
                bar = self._int(a[1], "小節")
                if bar < 1:
                    raise EditSyntaxError("小節必須 >= 1")
                delta = bar - int(s["bar_start"])
                s["bar_start"], s["bar_end"] = bar, int(s["bar_end"]) + delta
                secs.sort(key=lambda x: int(x["bar_start"]))
                return f"已移動段落 `{s['name']}` 到第 {bar}～{s['bar_end']} 小節", {"name": s["name"]}
            if sub == "rename":
                self._need(a, 2, 2, "section rename <舊名> <新名>")
                s = self._find_section(rec, a[0])
                if any(x["name"] == a[1] for x in secs):
                    raise EditError(f"段落 `{a[1]}` 已存在")
                old, s["name"] = s["name"], a[1]
                return f"已將段落 `{old}` 改名為 `{a[1]}`", {"name": a[1]}
            if sub == "del":
                self._need(a, 1, 1, "section del <名稱>")
                s = self._find_section(rec, a[0])
                secs.remove(s)
                return f"已刪除段落 `{s['name']}`", {"name": s["name"]}
            raise EditSyntaxError(f"不支援的 section 子指令：`{sub}`（支援 add／move／rename／del）")

        return self._edit_apply(cmd, run, needs_model=False)

    # ───────────── tempo / timesig / loop / scale ─────────────
    def _cmd_tempo(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])

        def run(m: EditModel, rec: dict[str, Any]):
            marks = bars.ticks_of(m, rec)
            done = change(m, rec)
            bars.put_back(m, marks)
            return done

        def change(m: EditModel, rec: dict[str, Any]):
            if sub == "set":
                self._need(a, 2, 2, "tempo set <小節.拍> <BPM>")
                tick = m.parse_position(a[0])
                try:
                    bpm = float(a[1])
                except ValueError as exc:
                    raise EditSyntaxError(f"BPM 必須是數字（收到 `{a[1]}`）") from exc
                state = (rec.get("ui") or {}).get("song")
                curve = [round(b, 1) for _, b in m.tempo_events()]
                if tick == 0 and state and len(curve) > 1 and curve == state.get("tempo"):  # 會呼吸的速度：整首一起變快或變慢
                    was = float(state["plan"]["bpm"])
                    for t, b in m.tempo_events():
                        m.set_tempo(t, round(b * bpm / was, 1))
                    state.update(tempo=[round(b, 1) for _, b in m.tempo_events()], was_bpm=max(was, state.get("was_bpm") or 0))
                    state["plan"]["bpm"] = min(200.0, max(40.0, bpm))
                    if not 40 <= bpm <= 200:  # 超出寫歌的範圍，就當作是使用者自己的速度，不再重畫
                        state["tempo"] = None
                    return f"整首歌的速度改成 {bpm:g} BPM，樂句收尾的快慢照樣留著", {"tick": 0}
                m.set_tempo(tick, bpm)
                return f"已在 {m.format_position(tick)} 設定速度 {bpm:g} BPM（其他速度事件不變）", {"tick": tick}
            if sub == "ramp":
                self._need(a, 4, 4, "tempo ramp <起點> <BPM> <終點> <BPM>")
                t0, t1 = m.parse_position(a[0]), m.parse_position(a[2])
                try:
                    b0, b1 = float(a[1]), float(a[3])
                except ValueError as exc:
                    raise EditSyntaxError("BPM 必須是數字") from exc
                if t1 <= t0:
                    raise EditSyntaxError("終點要在起點後面")
                m.tempo = [e for e in m.tempo if not t0 < e[0] < t1]
                steps = max(1, (t1 - t0) // (m.tpb // 2))  # 每半拍換一次速度
                for i in range(steps + 1):
                    m.set_tempo(t0 + (t1 - t0) * i // steps, round(b0 + (b1 - b0) * i / steps, 3))
                return f"速度從 {a[1]} 慢慢走到 {a[3]}（{a[0]} 到 {a[2]}）", {"tick": t0}
            if sub == "del":
                self._need(a, 1, 1, "tempo del <小節.拍>")
                tick = m.parse_position(a[0])
                m.del_tempo(tick)
                return f"已刪除 {m.format_position(tick)} 的速度事件", {"tick": tick}
            raise EditSyntaxError(f"不支援的 tempo 子指令：`{sub}`（支援 set／ramp／del）")

        return self._edit_apply(cmd, run)

    def _cmd_timesig(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(m: EditModel, rec: dict[str, Any]):
            if a[0].lower() != "set":
                raise EditSyntaxError("用法：timesig set <小節> <n/d>")
            self._need(a, 3, 3, "timesig set <小節> <n/d>")
            mt = re.fullmatch(r"(\d+)/(\d+)", a[2])
            if not mt:
                raise EditSyntaxError(f"拍號格式錯誤 `{a[2]}`（例：3/4、6/8）")
            bar = self._int(a[1], "小節")
            tick = m.bar_to_tick(bar)
            m.set_timesig(tick, int(mt.group(1)), int(mt.group(2)))
            if tick == 0:
                rec["midi"]["time_signature"] = a[2]
            return f"已從第 {bar} 小節起改為 {a[2]} 拍", {"tick": tick}

        return self._edit_apply(cmd, run)

    def _cmd_loop(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(_m, rec: dict[str, Any]):
            ui = rec.setdefault("ui", {})
            if a[0].lower() == "off":
                ui["loop"] = None
                return "已關閉循環區段", {"loop": None}
            mt = re.fullmatch(r"(\d+)-(\d+)", a[0])
            if not mt or int(mt.group(1)) < 1 or int(mt.group(2)) < int(mt.group(1)):
                raise EditSyntaxError("用法：loop <起始小節>-<結束小節>（含結束小節）或 loop off")
            ui["loop"] = {"start_bar": int(mt.group(1)), "end_bar": int(mt.group(2))}
            return f"已設定循環區段：第 {mt.group(1)}～{mt.group(2)} 小節", {"loop": (int(mt.group(1)), int(mt.group(2)))}

        return self._edit_apply(cmd, run, needs_model=False)

    def _cmd_scale(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(_m, rec: dict[str, Any]):
            ui = rec.setdefault("ui", {})
            if a[0].lower() == "off":
                ui["scale"] = None
                return "已關閉音階提示", {"scale": None}
            self._need(a, 2, 2, "scale <根音> <major|minor|dorian|…|off>")
            mode = a[1].lower()
            if mode == "off":
                ui["scale"] = None
                return "已關閉音階提示", {"scale": None}
            if mode not in SCALES:
                raise EditSyntaxError(f"未知音階 `{a[1]}`（支援：{' '.join(SCALES)}、off）")
            root = NOTE_NAMES[parse_pitch(f"{a[0]}4") % 12]
            ui["scale"] = {"root": root, "mode": mode}
            return f"已設定音階提示：{root} {mode}", {"scale": (root, mode)}

        return self._edit_apply(cmd, run, needs_model=False)

    # ───────────── track ─────────────
    def _cmd_track(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])
        if sub in ("dup", "up", "down", "color"):
            return self._track_tool(cmd)  # type: ignore[attr-defined]
        if sub == "bounce":
            return self._track_bounce(cmd)  # type: ignore[attr-defined]

        def run(m: EditModel, rec: dict[str, Any]):
            tracks = rec["tracks"]

            def find(tid: str) -> dict[str, Any]:
                for t in tracks:
                    if t["id"] == tid:
                        return t
                raise EditError(f"找不到軌道 `{tid}`（目前軌道：{', '.join(t['id'] for t in tracks)}）")

            if sub == "add":
                self._need(a, 3, None, "track add <id> <群組> <樂器代號|vst3 <插件> [狀態檔]> [license=<ref>]")
                tid, group = a[0], a[1]
                if any(t["id"] == tid for t in tracks):
                    raise EditError(f"軌道 `{tid}` 已存在")
                rest = [t for t in a[2:] if not t.lower().startswith("license=")]
                lic = next((t.split("=", 1)[1] for t in a[2:] if t.lower().startswith("license=")), None)
                if rest[0].lower() == "vst3":
                    self._need(rest, 2, 3, "track add <id> <群組> vst3 <插件> [狀態檔]")
                    v: dict[str, Any] = {"plugin": rest[1], "params": {}, "transpose": 0}
                    if len(rest) > 2:
                        v["state_file"] = rest[2]
                    tr = new_track(tid, group, "vst3", lic or rest[1], vst3=v)
                    what = rest[1]
                elif rest[0].lower() == "synth":
                    self._need(rest, 1, 2, "track add <id> <群組> synth [音色]")
                    preset = rest[1] if len(rest) > 1 else "warm_keys"
                    if preset not in PRESETS:
                        raise EditError(f"沒有音色 `{preset}`（可用：{'、'.join(PRESETS)}）")
                    tr = new_track(tid, group, "synth", BUILT_IN_SOUNDS, synth=dict(PRESETS[preset]))
                    tr["mix"]["wet"] = 0.2
                    what = f"合成器 {PRESET_NAMES[preset]}"
                else:
                    self._need(rest, 1, 1, "track add <id> <群組> <樂器代號>")
                    inst = find_sound(rest[0])
                    tr = new_track(tid, group, "sound", BUILT_IN_SOUNDS, sound=inst.key)
                    tr["mix"].update(wet=0.2, pan=inst.pan)
                    what = inst.name
                tracks.append(tr)
                rec["mix"]["group_gains_db"].setdefault(group, 0.0)
                m.add_group(tid)
                return f"已新增軌道 `{tid}`（{what}，群組 {group}）", {"track": tid}
            if sub == "sound":
                self._need(a, 2, 3, "track sound <id> <樂器代號|vst3 <插件>>")
                tr = find(a[0])
                if tr["instrument_type"] not in ("sound", "vst3", "synth"):
                    raise EditError(f"軌道 `{tr['id']}` 不是樂器軌，不能換樂器")
                if a[1].lower() == "vst3":
                    self._need(a, 3, 3, "track sound <id> vst3 <插件>")
                    tr.pop("sound", None)
                    tr.pop("synth", None)
                    tr.update(instrument_type="vst3", license_ref=a[2], vst3={"plugin": a[2], "params": {}, "transpose": 0})
                    return f"軌道 `{tr['id']}` 改用插件 {a[2]}", {"track": tr["id"]}
                self._need(a, 2, 2, "track sound <id> <樂器代號>")
                inst = find_sound(a[1])
                tr.pop("vst3", None)
                tr.pop("synth", None)
                tr.update(instrument_type="sound", license_ref=BUILT_IN_SOUNDS, sound=inst.key)
                return f"軌道 `{tr['id']}` 改用{inst.name}", {"track": tr["id"]}
            if sub == "state":
                self._need(a, 2, 2, "track state <id> <狀態檔>")
                tr = find(a[0])
                if tr["instrument_type"] != "vst3":
                    raise EditError(f"軌道 `{tr['id']}` 不是插件樂器")
                tr["vst3"]["state_file"] = a[1]
                return f"已記住 `{tr['id']}` 在插件裡選的音色", {"track": tr["id"]}
            if sub == "del":
                self._need(a, 1, 1, "track del <id>")
                tr = find(a[0])
                tracks.remove(tr)
                for blk in rec.get("automation") or []:
                    (blk.get("gain_db") or {}).pop(tr["id"], None)
                    (blk.get("low_shelf") or {}).pop(tr["id"], None)
                for s in [s for o in tracks + (rec.get("buses") or []) for s in o.get("fx") or []]:
                    if s.get("key") == tr["id"]:
                        s.pop("key")  # 側鏈失去觸發軌＝不動作
                if tr["id"] in m.groups:
                    m.del_group(tr["id"])
                return f"已刪除軌道 `{tr['id']}`", {"track": tr["id"]}
            if sub == "rename":
                self._need(a, 2, 2, "track rename <舊> <新>")
                tr = find(a[0])
                new = a[1]
                if any(t["id"] == new for t in tracks):
                    raise EditError(f"軌道 `{new}` 已存在")
                old = tr["id"]
                tr["id"] = new
                own_src = tr.get("source_tracks") == [old]
                if own_src:
                    tr["source_tracks"] = [new]
                for blk in rec.get("automation") or []:
                    for fld in ("gain_db", "low_shelf"):
                        d = blk.get(fld) or {}
                        if old in d:
                            d[new] = d.pop(old)
                for s in [s for o in tracks + (rec.get("buses") or []) for s in o.get("fx") or []]:
                    if s.get("key") == old:
                        s["key"] = new
                rs = (rec.get("ui") or {}).get("rec") or {}
                if rs.get("arm") == old:
                    rs["arm"] = new
                m.rename_group(old, new, own_src)
                return f"已將軌道 `{old}` 改名為 `{new}`", {"track": new}
            if sub == "group":
                self._need(a, 2, 2, "track group <id> <群組>")
                tr = find(a[0])
                tr["group"] = a[1]
                rec["mix"]["group_gains_db"].setdefault(a[1], 0.0)
                return f"已將軌道 `{tr['id']}` 移到群組 `{a[1]}`", {"track": tr["id"]}
            raise EditSyntaxError(f"不支援的 track 子指令：`{sub}`（支援 add／del／rename／group／sound／dup／up／down／color／bounce）")

        return self._edit_apply(cmd, run)

    # ───────────── metro / countin ─────────────
    def _cmd_metro(self, cmd: ParsedCommand):
        v = cmd.args[0].lower()
        if len(cmd.args) != 1 or v not in ("on", "off"):
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：metro on|off")

        def run(_m, rec: dict[str, Any]):
            rec.setdefault("ui", {})["metronome"] = v == "on"
            return f"節拍器：{v}", {}

        return self._edit_apply(cmd, run, needs_model=False)

    def _cmd_countin(self, cmd: ParsedCommand):
        v = cmd.args[0]
        if len(cmd.args) != 1 or v not in ("0", "1", "2"):
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：countin 0|1|2")

        def run(_m, rec: dict[str, Any]):
            rec.setdefault("ui", {})["countin"] = int(v)
            return f"預備拍：{v} 小節", {}

        return self._edit_apply(cmd, run, needs_model=False)

    # ───────────── save ─────────────
    def _cmd_save(self, cmd: ParsedCommand):
        from .executor import CommandResult

        self._require_loaded()  # type: ignore[attr-defined]
        if cmd.args:
            if cmd.args[0].lower() != "as" or len(cmd.args) < 2:
                raise EditSyntaxError("用法：save 或 save as <新名字>")
            return self._save_as(cmd, " ".join(cmd.args[1:]))
        self._ensure_model()
        path = self._flush_edit_midi()
        mp = Path(self.midi_path)  # type: ignore[arg-type]
        mt = _EDIT_FILE_RE.match(mp.name)
        rpath = mp.parent / f"recipe_edit_{mt.group(1) if mt else 0}.json"  # 0＝音符沒動過，只存混音等設定
        rec = copy.deepcopy(self.recipe)
        rec.setdefault("ui", {})["saved_at"] = round(time.time(), 3)  # type: ignore[union-attr]  # 複製資料夾會打亂檔案時間，所以寫在裡面
        write_text(rpath, json.dumps(rec, ensure_ascii=False, indent=2))
        self.write_song_notes(rpath.parent)  # type: ignore[attr-defined]
        self._mark_saved()
        msg = f"已存檔 `{mp.name}` 與 `{rpath.name}`" if path else f"編輯內容已在 `{mp.name}`，並更新 `{rpath.name}`"
        return CommandResult(op="save", raw=cmd.raw, ok=True, message=msg, data={"midi_path": str(mp), "recipe_path": str(rpath)})

    def _save_as(self, cmd: ParsedCommand, name: str):
        """整個專案資料夾複製一份，改用新名字，接著就在新的那一份上工作。原本的停在上次存檔的樣子。"""
        old = self._project_dir()
        folder = self.projects_dir / safe_name(name)  # type: ignore[attr-defined]
        if folder.exists():
            raise EditError(f"已經有一首歌叫「{name}」，換一個名字")
        try:
            shutil.copytree(old, folder)
        except (OSError, shutil.Error) as exc:
            shutil.rmtree(folder, ignore_errors=True)  # 剛剛才建的，只複製了一半
            raise self._exec_error(f"複製專案失敗：{exc}") from exc
        for key in ("midi_path", "recipe_path"):
            p = Path(getattr(self, key))
            if p.is_relative_to(old):
                setattr(self, key, folder / p.relative_to(old))
        self.recipe["project"]["name"] = name  # type: ignore[index]
        res = self._cmd_save(replace(cmd, args=()))
        res.message = f"已另存成「{name}」，現在打開的是新的這一份：{folder}"
        res.data["saved_as"] = str(folder)
        return res

    def _cmd_rename(self, cmd: ParsedCommand):
        name = " ".join(cmd.args).strip()

        def run(_m, rec: dict[str, Any]):
            old, rec["project"]["name"] = rec["project"]["name"], name
            return f"「{old}」改名成「{name}」（資料夾的名字不變）", {"name": name}

        return self._edit_apply(cmd, run, needs_model=False)

    # ───────────── autosave ─────────────
    @property
    def autosave_dir(self) -> Path:
        return Path(self.workspace_dir) / "autosave"  # type: ignore[attr-defined]

    def list_autosaves(self) -> list[Path]:
        root = self.autosave_dir
        if not root.is_dir():
            return []
        items = [p for p in root.iterdir() if p.is_dir() and _AUTOSAVE_TS_RE.search(p.name)]
        items.sort(key=lambda p: _AUTOSAVE_TS_RE.search(p.name).group(1))  # type: ignore[union-attr]
        return items

    def autosave(self, reason: str = "manual") -> Path | None:
        """寫一份自動存檔（recipe＋編輯中 MIDI）到 `<工作區>/autosave/<專案>_<時間>/`，只留最近 20 份。"""
        if self.recipe is None or self.midi_path is None:
            return None
        root = self.autosave_dir
        root.mkdir(parents=True, exist_ok=True)
        pname = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(self.recipe["project"]["name"])) or "project"
        while True:
            d = root / f"{pname}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            if not d.exists():
                break
        d.mkdir()
        rec = copy.deepcopy(self.recipe)
        m = self._edit_model
        if m is not None and m.content_hash() != self._midi_file_hash:
            midi_name = "arrangement_edit.mid"
            m.to_midi(d / midi_name)
        else:
            midi_name = Path(self.midi_path).name
            shutil.copy2(self.midi_path, d / midi_name)
        rec["midi"]["filename"] = midi_name
        (d / "recipe.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        meta = {
            "project": self.recipe["project"]["name"],
            "reason": reason,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "recipe_path": str(self.recipe_path) if getattr(self, "recipe_path", None) else None,  # type: ignore[attr-defined]
            "midi_path": str(self.midi_path),
            "history": list(self._history),  # type: ignore[attr-defined]
            "unsaved": self.unsaved,
        }
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._kept_edits = self._edits
        for old in self.list_autosaves()[:-AUTOSAVE_KEEP]:
            shutil.rmtree(old, ignore_errors=True)
        return d

    def restore_autosave(self, name: str = "latest", raw: str | None = None) -> Path:
        items = self.list_autosaves()
        if name == "latest":
            if not items:
                raise self._exec_error("沒有任何自動存檔可還原")
            d = items[-1]
        else:
            d = self.autosave_dir / name
            if not d.is_dir():
                cand = [p for p in items if p.name.startswith(name)]
                if len(cand) != 1:
                    raise self._exec_error(f"找不到自動存檔 `{name}`（可用 `autosave list` 查看）")
                d = cand[0]
        rec = json.loads((d / "recipe.json").read_text(encoding="utf-8"))
        validate_recipe_v1(rec)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").is_file() else {}
        midi = d / rec["midi"]["filename"]
        model = self._read_notes(midi, rec)
        raw = raw or f"autosave restore {d.name}"
        if self.recipe is not None:
            self._push_undo(self.recipe, raw, self._edit_model)
            self._history.append(raw)  # type: ignore[attr-defined]
        else:
            self.initial_recipe = copy.deepcopy(rec)  # type: ignore[attr-defined]
            rp = meta.get("recipe_path")
            if rp:
                self.recipe_path = Path(rp)  # type: ignore[attr-defined]
        self.recipe = rec
        self.midi_path = midi
        self._edit_model = model
        self._midi_file_hash = None  # 下次 run／save 時寫成專案資料夾裡的新編輯檔
        self._invalidate_stems()
        self._fire_edit_changed("autosave", raw)
        return d

    def _cmd_autosave(self, cmd: ParsedCommand):
        from .executor import CommandResult

        sub = cmd.args[0].lower() if cmd.args else ""
        if sub == "":
            d = self.autosave("manual")
            if d is None:
                raise self._exec_error("還沒有打開任何專案，請先執行 `load <recipe.json 或專案目錄>`")
            return CommandResult(op="autosave", raw=cmd.raw, ok=True, message=f"已建立自動存檔 `{d.name}`", data={"path": str(d)})
        if sub == "list":
            names = [p.name for p in self.list_autosaves()]
            return CommandResult(
                op="autosave", raw=cmd.raw, ok=True, message="\n".join(names) if names else "（沒有自動存檔）", data={"names": names}
            )
        if sub == "restore":
            if len(cmd.args) != 2:
                raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：autosave restore <名稱|latest>")
            d = self.restore_autosave(cmd.args[1], raw=cmd.raw)
            return CommandResult(op="autosave", raw=cmd.raw, ok=True, message=f"已從自動存檔 `{d.name}` 還原", data={"path": str(d)})
        raise CommandSyntaxError(cmd.line_no, cmd.raw, f"不支援的 autosave 子指令：`{sub}`（支援 list／restore）")
