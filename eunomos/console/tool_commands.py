"""音符工具、控制器、整段小節、軌道工具、合成器、MIDI 檔、自選格式輸出（ConsoleSession 的 mixin）。"""

from __future__ import annotations

import copy
import json
import re
import subprocess
from dataclasses import replace
from fractions import Fraction
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eunomos.engine import audio_clips as ac
from eunomos.ai.instruments import DRUMS, INSTRUMENTS
from eunomos.ai.perform import SWELL
from eunomos.assets.config import get_config_dir, load_assets_config, save_assets_config
from eunomos.engine import auto_mix, bars, controls, note_tools, plugin_scan, song_file, synth, tone
from eunomos.engine.dsp import compute_auto_center_pan
from eunomos.engine.fxchain import lane_values
from eunomos.engine.midi_edit import EditError, EditModel, EditSyntaxError, parse_grid_quarters
from eunomos.files import NO_WINDOW, safe_name, write_text

from .parser import CommandSyntaxError, ParsedCommand
from .tracks import BUILT_IN_SOUNDS, new_track

# 子指令：（選取之後的用法, 最少, 最多幾個參數）
NOTE_TOOLS: dict[str, tuple[str, int, int]] = {
    "legato": ("[重疊拍數]", 0, 1), "swing": ("<格> <50～80>", 2, 2), "ramp": ("<起始力度> <結束力度>", 2, 2),
    "humanize": ("[時間 ms=12] [力度=8]", 0, 2), "strum": ("[毫秒=25，負的從高到低]", 0, 1),
    "arp": ("<格> [up|down|updown|played]", 1, 2), "reverse": ("", 0, 0), "invert": ("", 0, 0), "stretch": ("<倍率>", 1, 1),
    "snap": ("[根音 音階]", 0, 2), "accent": ("[-5～5]", 0, 1), "breathe": ("[拍數=0.5]", 0, 1), "gate": ("<百分比>", 1, 1), "split": ("<位置>", 1, 1), "join": ("", 0, 0), "push": ("<加減多少力度>", 1, 1),
}
EXPORT_FORMATS = ("wav", "mp3", "flac")
BITS = {"16": "PCM_16", "24": "PCM_24", "32": "FLOAT"}
RATES = (44100, 48000, 88200, 96000)


def _number(tok: str, what: str) -> float:
    try:
        return float(tok)
    except ValueError as exc:
        raise EditSyntaxError(f"{what} 必須是數字（收到 `{tok}`）") from exc


def _bar_range(tok: str) -> tuple[int, int]:
    mt = re.fullmatch(r"(\d+)(?:-(\d+))?", tok)
    if not mt:
        raise EditSyntaxError(f"小節要寫成 5 或 5-8（收到 `{tok}`）")
    a, b = int(mt.group(1)), int(mt.group(2) or mt.group(1))
    if a < 1 or b < a:
        raise EditSyntaxError(f"小節範圍不對：`{tok}`")
    return a, b


class ToolCommandsMixin:
    recipe: dict[str, Any] | None

    # ───────────── 音符工具 ─────────────
    def _selection(self, m: EditModel, key: str, a: list[str]) -> tuple[list[int], list[str]]:
        """`all`、`range 起-訖` 或一串 id；後面剩下的就是工具自己的參數。"""
        if a and a[0].lower() == "all":
            ids, rest = [n.id for n in m.notes(key)], a[1:]
        elif a and a[0].lower() == "range" and len(a) > 1:
            t0, t1 = self._rng(m, a[1])  # type: ignore[attr-defined]
            ids, rest = m.select_range(key, t0, t1), a[2:]
        elif a and a[0].lower() == "ids" and len(a) > 1:
            ids, rest = self._ids(a[1].split(",")), a[2:]  # type: ignore[attr-defined]
        else:
            raise EditSyntaxError("要先說是哪些音：all、range 1.1-5.1 或 ids 3,4,7")
        if not ids:
            raise EditError("選到的範圍裡沒有音符")
        return ids, rest

    def _note_tool(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        usage, low, high = NOTE_TOOLS[sub]
        usage = f"note {sub} <軌> <all|range 起-訖|ids 1,2,3> {usage}".strip()

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, 2, None, usage)  # type: ignore[attr-defined]
            key = m.resolve_key(a[0])
            ids, p = self._selection(m, key, a[1:])
            self._need(p, low, high, usage)  # type: ignore[attr-defined]
            ms = m.tpb / 1000 * self._bpm_at(m, min(m.get(key, i).start for i in ids)) / 60  # 一毫秒幾個 tick
            n: int | list[int] = len(ids)
            if sub == "legato":
                note_tools.legato(m, key, ids, m.quarters_to_ticks(Fraction(p[0])) if p else 0)
            elif sub == "swing":
                note_tools.swing(m, key, ids, m.quarters_to_ticks(parse_grid_quarters(p[0])), _number(p[1].rstrip("%"), "搖擺"))
            elif sub == "ramp":
                note_tools.ramp(m, key, ids, int(_number(p[0], "力度")), int(_number(p[1], "力度")))
            elif sub == "humanize":
                note_tools.humanize(m, key, ids, round((_number(p[0], "時間") if p else 12) * ms), int(_number(p[1], "力度")) if len(p) > 1 else 8)
            elif sub == "strum":
                note_tools.strum(m, key, ids, round((_number(p[0], "毫秒") if p else 25) * ms))
            elif sub == "arp":
                n = note_tools.arpeggiate(m, key, ids, m.quarters_to_ticks(parse_grid_quarters(p[0])), p[1].lower() if len(p) > 1 else "up")
            elif sub == "reverse":
                note_tools.reverse(m, key, ids)
            elif sub == "invert":
                note_tools.invert(m, key, ids)
            elif sub == "accent":
                note_tools.accent(m, key, ids, _number(p[0], "輕重") if p else 2)
            elif sub == "breathe":
                k = note_tools.breathe(m, key, ids, m.quarters_to_ticks(Fraction(p[0]) if p else Fraction(1, 2)))
                return f"`{key}` 加了 {k} 個換氣" if k else f"`{key}` 本來就有換氣的地方", {"ids": ids, "count": k}
            elif sub == "push":
                note_tools.push(m, key, ids, int(_number(p[0], "力度")))
            elif sub == "gate":
                note_tools.gate(m, key, ids, _number(p[0].rstrip("%"), "長度"))
            elif sub == "stretch":
                note_tools.stretch(m, key, ids, _number(p[0], "倍率"))
            elif sub == "snap":
                from .edit_commands import scale_pitch_classes

                where = p if len(p) == 2 else [((rec.get("ui") or {}).get("scale") or {}).get(k) for k in ("root", "mode")]
                if None in where:
                    raise EditError("還沒有設定音階：先 `scale C minor`，或在後面寫根音和音階")
                try:
                    n = note_tools.to_scale(m, key, ids, scale_pitch_classes(*where))
                except KeyError as exc:
                    raise EditError(f"沒有這個音階：{where[1]}") from exc
                return f"移動了 {n} 個音階外的音", {"ids": ids, "count": n}
            elif sub == "split":
                n = note_tools.split(m, key, ids, m.parse_position(p[0]))
            else:
                n = note_tools.join(m, key, ids)
            out = n if isinstance(n, list) else [i for i in ids if any(x.id == i for x in m.notes(key))]
            if a[1].lower() == "ids":  # 整軌、整段一起處理的不算親手改的
                self._touched(m, key, out)  # type: ignore[attr-defined]
            return f"{NOTE_TOOL_NAMES[sub]}：{len(ids)} 個音符", {"ids": out}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def _note_lock(self, cmd: ParsedCommand, on: bool):
        """note lock|unlock <軌> <all|range|ids>：鎖住的音，AI 重寫時不動。"""
        a = list(cmd.args[1:])

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, 2, 3, f"note {cmd.args[0]} <軌> <all|range 起-訖|ids 1,2,3>")  # type: ignore[attr-defined]
            key = m.resolve_key(a[0])
            ids, _ = self._selection(m, key, a[1:])
            m.own(key, ids, on)
            return f"{'鎖住' if on else '解開'} {len(ids)} 個音符" + ("，AI 重寫時會留著" if on else ""), {"ids": ids}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    @staticmethod
    def _bpm_at(m: EditModel, tick: int) -> float:
        return [b for t, b in m.tempo_events() if t <= tick][-1]

    # ───────────── 控制器 ─────────────
    def _cmd_ctrl(self, cmd: ParsedCommand):
        """ctrl set|line|clear <軌> <控制器> …"""
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        usage = {"set": "ctrl set <軌> <控制器> <位置> <值>", "line": "ctrl line <軌> <控制器> <起點> <值> <終點> <值>",
                 "clear": "ctrl clear <軌> <控制器> [起-訖]"}
        if sub not in usage:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：" + " | ".join(usage.values()))

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, *{"set": (4, 4), "line": (6, 6), "clear": (2, 3)}[sub], usage[sub])  # type: ignore[attr-defined]
            key, which = m.resolve_key(a[0]), controls.find(a[1])
            if sub == "set":
                controls.put(m, key, which, [(m.parse_position(a[2]), self._int(a[3], "值"))])  # type: ignore[attr-defined]
                return f"`{key}` 的 {a[1]} 在 {a[2]} 是 {a[3]}", {"track": key, "which": which}
            if sub == "line":
                t0, t1 = m.parse_position(a[2]), m.parse_position(a[4])
                if t1 <= t0:
                    raise EditSyntaxError("終點要在起點後面")
                n = controls.line(m, key, which, t0, t1, self._int(a[3], "值"), self._int(a[5], "值"))  # type: ignore[attr-defined]
                return f"`{key}` 的 {a[1]} 從 {a[3]} 走到 {a[5]}（{n} 個點）", {"track": key, "which": which}
            t0, t1 = self._rng(m, a[2]) if len(a) > 2 else (0, None)  # type: ignore[attr-defined]
            n = controls.clear(m, key, which, t0, t1)
            return f"已清掉 `{key}` 的 {a[1]}（{n} 個點）", {"track": key, "which": which}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    def control_points(self, track: str, name: str) -> list[tuple[int, int]]:
        """給介面畫的 (tick, 值)。"""
        m = self.edit_model  # type: ignore[attr-defined]
        return controls.points(m, track, controls.find(name)) if m is not None else []

    # ───────────── 整段小節 ─────────────
    def _cmd_bars(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        usage = {"insert": "bars insert <小節> [幾小節=1]", "del": "bars del <起-訖>", "copy": "bars copy <起-訖> to <小節> [over]",
                 "repeat": "bars repeat <起-訖> [幾次=1]"}
        if sub not in usage:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：" + " | ".join(usage.values()))

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, *{"insert": (1, 2), "del": (1, 1), "copy": (3, 4), "repeat": (1, 2)}[sub], usage[sub])  # type: ignore[attr-defined]
            first, last = _bar_range(a[0])
            if sub == "insert":
                n = self._int(a[1], "小節數") if len(a) > 1 else 1  # type: ignore[attr-defined]
                bars.insert(m, rec, first, n)
                return f"在第 {first} 小節前面插入 {n} 個空白小節", {}
            if sub == "del":
                bars.delete(m, rec, first, last)
                return f"拿掉第 {first}～{last} 小節，後面往前補上", {}
            if sub == "copy":
                if a[1].lower() != "to" or (len(a) == 4 and a[3].lower() != "over"):
                    raise EditSyntaxError("用法：" + usage[sub])
                to = self._int(a[2], "小節")  # type: ignore[attr-defined]
                bars.paste(m, rec, first, last, to, make_room=len(a) == 3)
                return f"第 {first}～{last} 小節複製到第 {to} 小節", {}
            times = self._int(a[1], "次數") if len(a) > 1 else 1  # type: ignore[attr-defined]
            if not 1 <= times <= 64:
                raise EditError("重複次數要在 1～64 之間")
            for _ in range(times):
                bars.paste(m, rec, first, last, last + 1, make_room=True)
            return f"第 {first}～{last} 小節往後重複 {times} 次", {}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── 軌道工具 ─────────────
    def _track_tool(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, 1, 2, f"track {sub} <軌> …")  # type: ignore[attr-defined]
            tracks = rec["tracks"]
            tr = self._resolve_track(rec, a[0])  # type: ignore[attr-defined]
            i = tracks.index(tr)
            if sub in ("up", "down"):
                j = i + (-1 if sub == "up" else 1)
                if not 0 <= j < len(tracks):
                    raise EditError(f"`{tr['id']}` 已經在最{'上' if sub == 'up' else '下'}面")
                tracks.insert(j, tracks.pop(i))
                return f"`{tr['id']}` 移到第 {j + 1} 軌", {"track": tr["id"]}
            if sub == "color":
                self._need(a, 2, 2, "track color <軌> <#rrggbb|off>")  # type: ignore[attr-defined]
                if a[1].lower() == "off":
                    tr.pop("color", None)
                else:
                    tr["color"] = "#" + a[1].lstrip("#").lower()
                    if not re.fullmatch(r"#[0-9a-f]{6}", tr["color"]):
                        raise EditSyntaxError("顏色要寫成六位數，例如 7a9e8c")
                return f"換了 `{tr['id']}` 的顏色", {"track": tr["id"]}
            new = a[1] if len(a) > 1 else self._free_id(rec, tr["id"])
            if any(t["id"] == new for t in tracks):
                raise EditError(f"軌道 `{new}` 已存在")
            twin = copy.deepcopy(tr)
            twin["id"] = new
            twin["source_tracks"] = [new]
            twin["mix"].pop("solo", None)
            tracks.insert(i + 1, twin)
            if tr["id"] in m.groups and tr["instrument_type"] != "audio":
                m.add_group(new)
                td = m.tracks[new]
                td.notes = [replace(n, id=k, src=new) for k, n in enumerate(m.notes(tr["id"]), 1)]
                m.next_ids[new] = len(td.notes) + 1
                srcs = [m.tracks[s] for s in m.groups[tr["id"]] if s in m.tracks]
                td.other = sorted(((t, x.copy()) for s in srcs for t, x in s.other), key=lambda x: x[0])
                td.end_tick = max([s.end_tick for s in srcs], default=0)
            return f"複製 `{tr['id']}` 成 `{new}`", {"track": new}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    @staticmethod
    def _free_id(rec: dict[str, Any], base: str) -> str:
        have, i = {t["id"] for t in rec["tracks"]}, 2
        while f"{base}_{i}" in have:
            i += 1
        return f"{base}_{i}"

    def _track_bounce(self, cmd: ParsedCommand):
        """把樂器軌做成聲音檔放進新的音訊軌，原本的軌靜音。效果與推桿搬到新軌，聽起來一樣。"""
        a = list(cmd.args[1:])
        self._need(a, 1, 2, "track bounce <軌> [新軌名]")  # type: ignore[attr-defined]
        recipe = self._require_loaded()  # type: ignore[attr-defined]
        tid = self._resolve_track(recipe, a[0])["id"]  # type: ignore[attr-defined]
        if self._resolve_track(recipe, tid)["instrument_type"] == "audio":  # type: ignore[attr-defined]
            raise EditError(f"`{tid}` 已經是聲音了")
        state = self._stem_state if self._stem_state is not None else self._ensure_stems()  # type: ignore[attr-defined]
        if tid not in state["stems"]:
            raise EditError(f"`{tid}` 沒有音符，做不出聲音")
        sr, y = int(state["sample_rate"]), state["stems"][tid]
        loud = np.nonzero(np.abs(y).max(axis=0) > 1e-5)[0]
        y = y[:, : loud[-1] + 1] if loud.size else y[:, :sr]
        folder = self._project_dir() / ac.AUDIO_DIR  # type: ignore[attr-defined]
        folder.mkdir(parents=True, exist_ok=True)
        safe = "".join("_" if c in '\\/:*?"<>|' else c for c in tid)
        path, i = folder / f"{safe}.wav", 2
        while path.exists():
            path, i = folder / f"{safe}_{i}.wav", i + 1
        sf.write(str(path), y.T, sr, subtype="FLOAT")

        def run(_m, rec: dict[str, Any]):
            tr = self._resolve_track(rec, tid)  # type: ignore[attr-defined]
            new = a[1] if len(a) > 1 else self._free_id(rec, f"{tid}_audio")
            if any(t["id"] == new for t in rec["tracks"]):
                raise EditError(f"軌道 `{new}` 已存在")
            fresh = new_track(new, tr["group"], "audio", tr["license_ref"], kind="audio", clips=[])
            for k in ("mix", "fx", "sends", "lanes", "out", "color"):
                if k in tr:
                    fresh[k] = copy.deepcopy(tr[k])
            ac.new_clip(fresh["clips"], f"{ac.AUDIO_DIR}/{path.name}", 0.0, y.shape[1] / sr)
            rec["tracks"].insert(rec["tracks"].index(tr) + 1, fresh)
            tr["mix"]["mute"] = True
            return f"`{tid}` 已經做成聲音，放在 `{new}`；原本的軌先靜音", {"track": new}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── 音色與整首混音 ─────────────
    def _cmd_tone(self, cmd: ParsedCommand):
        """tone <軌|all> <詞|off> [1-5]"""
        a = list(cmd.args)

        def run(m: EditModel, rec: dict[str, Any]):
            self._need(a, 2, 3, "tone <軌|all> <詞|off> [1-5]")  # type: ignore[attr-defined]
            tracks = rec["tracks"] if a[0].lower() in ("all", "全部") else [self._fx_owner(rec, a[0])]  # type: ignore[attr-defined]
            who = "全部的軌" if a[0].lower() in ("all", "全部") else f"`{tracks[0]['id']}`"
            if a[1].lower() in tone.OFF:
                n = sum(tone.clear(t) for t in tracks)
                return f"{who} 回到原來的聲音" if n else f"{who} 本來就沒有調過音色", {"track": tracks[0]["id"]}
            key, amount = tone.find(a[1]), _number(a[2], "幾分") if len(a) > 2 else 2
            if not 1 <= amount <= 5:
                raise EditError("幾分要在 1～5 之間")
            for t in tracks:
                tone.apply(t, key, amount, self.main_bpm())
            return f"{who} {tone.TONES[key]}一點（{amount:g} 分）", {"track": tracks[0]["id"], "tone": key}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── 電腦上的插件 ─────────────
    def _cmd_plugins(self, cmd: ParsedCommand):
        """plugins：列出找得到的插件；plugins scan：把這台電腦的插件一個一個打開檢查。"""
        from .executor import CommandResult

        a = list(cmd.args)
        kinds = {"樂器": plugin_scan.INSTRUMENT, "instrument": plugin_scan.INSTRUMENT, "效果": plugin_scan.EFFECT, "effect": plugin_scan.EFFECT}
        if a and a[0].lower() == "scan":
            if len(a) > 2:
                raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：plugins scan [資料夾]")
            cfg = load_assets_config()
            if len(a) == 2:
                if not Path(a[1]).is_dir():
                    raise self._exec_error(f"找不到資料夾：{a[1]}")  # type: ignore[attr-defined]
                if a[1] not in cfg["vst3_extra_dirs"]:
                    cfg["vst3_extra_dirs"].append(a[1])
            else:
                cfg["scan_system_vst3"] = True
            save_assets_config(cfg)
            says = getattr(self, "stage_progress_cb", None)
            stop = getattr(self, "cancel_event", None)
            found = plugin_scan.scan(says=(lambda i, n, m: says("plugins", i, n, m)) if says else None,
                                     stop=stop.is_set if stop is not None else lambda: False, again=True)
        elif not a or (len(a) == 1 and a[0].lower() in kinds):
            found = plugin_scan.known(kinds[a[0].lower()] if a else None)
        else:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：plugins [樂器|效果] | plugins scan [資料夾]")
        lines = [f"{label}：" + "、".join(p.name + (f"（{p.note}）" if p.note else "") for p in found if p.kind == kind)
                 for kind, label in plugin_scan.KIND_NAMES.items() if any(p.kind == kind for p in found)]
        return CommandResult(op="plugins", raw=cmd.raw, ok=True, message=f"{len(found)} 個插件。" + ("\n" + "\n".join(lines) if lines else ""),
                             data={"plugins": [{"name": p.name, "kind": p.kind} for p in found]})

    @staticmethod
    def _placed(t: dict[str, Any], x: np.ndarray, sr: int) -> float | np.ndarray | None:
        """使用者自己放的左右：畫了線的、按過的。"""
        mx = t["mix"]
        if pts := (t.get("lanes") or {}).get("pan"):
            return np.clip(lane_values(pts, np.arange(x.shape[1]) / sr), -1.0, 1.0)
        if not mx.get("pan_set"):
            return None
        return compute_auto_center_pan(x, float(mx.get("pan_after_center", 0.0)))[0] if mx["pan"] == "center" else float(mx["pan"])

    def _cmd_balance(self, cmd: ParsedCommand):
        """量過每一軌，一次決定整首的音量、左右、等化、壓縮和殘響。"""
        recipe = self._require_loaded()  # type: ignore[attr-defined]
        m = self._ensure_model()  # type: ignore[attr-defined]
        state = self._stem_state if self._stem_state is not None else self._ensure_stems()  # type: ignore[attr-defined]
        song = getattr(self, "song", None)
        length = sum(s.bars for s in song.sections) if song else 0
        parts = []
        for t in recipe["tracks"]:
            if t["id"] not in state["stems"]:
                continue
            inst = INSTRUMENTS.get(str(t.get("sound") or ""))
            notes = [] if t["instrument_type"] == "audio" else [
                (m.tick_to_seconds(n.start), m.tick_to_seconds(n.start + n.dur) - m.tick_to_seconds(n.start), n.pitch, n.vel) for n in m.notes(t["id"])]
            parts.append(auto_mix.Part(
                t["id"], state["stems"][t["id"]], notes, drums=t["instrument_type"] == "sampler" or bool(inst and inst.program == DRUMS),
                voice=t["instrument_type"] in ("audio", "audio_wav"), seat=inst.pan if inst else 0.0, blown=bool(inst and inst.key in SWELL), reedy=bool(inst and inst.key in ("harmonica", "accordion")),
                placed=self._placed(t, state["stems"][t["id"]], int(state["sample_rate"])),
                lead_share=sum(s.bars for s in song.sections if inst and s.lead == inst.key) / length if length else None))
        spans = []
        for i, sec in enumerate(song.sections if song else []):
            at = song.start_bar(i)
            spans.append((sec.name, *(m.tick_to_seconds(bar * song.beats * 480) for bar in (at, at + sec.bars))))
        plan, did = auto_mix.decide(parts, int(state["sample_rate"]), spans)
        if not plan:
            raise EditError("還沒有聲音可以混音")

        def run(_m, rec: dict[str, Any]):
            for t in rec["tracks"]:
                if t["id"] in plan:
                    auto_mix.write(t, plan[t["id"]])
            rec["mix"]["group_gains_db"] = {k: 0.0 for k in rec["mix"].get("group_gains_db") or {}}
            if "target_lufs" not in rec["master"]:
                rec["master"].update(mode="tp_limiter", target_lufs=-16.0)
            return "整首混音調好了。" + "。".join(did), {"plan": plan, "did": did}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── 合成器 ─────────────
    def _cmd_synth(self, cmd: ParsedCommand):
        """synth <軌> <預設 | 參數=值 …>；不是合成器的樂器軌會改成合成器。"""
        a = list(cmd.args)

        def run(m: EditModel, rec: dict[str, Any]):
            tr = self._resolve_track(rec, a[0])  # type: ignore[attr-defined]
            if tr["instrument_type"] == "audio":
                raise EditError(f"`{tr['id']}` 是音訊軌，不能用合成器")
            if tr["instrument_type"] != "synth":
                for k in ("sound", "vst3", "sampler"):
                    tr.pop(k, None)
                tr.update(instrument_type="synth", license_ref=BUILT_IN_SOUNDS, synth={})
            cfg = tr.setdefault("synth", {})
            for tok in a[1:]:
                if "=" not in tok:
                    name = next((k for k, v in synth.PRESET_NAMES.items() if tok in (k, v)), None)
                    if name is None:
                        raise EditError(f"沒有音色 `{tok}`（可用：{'、'.join(synth.PRESETS)}）")
                    cfg.clear()
                    cfg.update(synth.PRESETS[name])
                    continue
                k, v = tok.split("=", 1)
                if k in synth.CHOICES:
                    if v not in synth.CHOICES[k]:
                        raise EditError(f"{k} 只能是 {'、'.join(synth.CHOICES[k])}")
                    cfg[k] = v
                elif k in synth.PARAMS:
                    _, lo, hi = synth.PARAMS[k]
                    x = _number(v, k)
                    if not lo <= x <= hi:
                        raise EditError(f"{k} 要在 {lo:g}～{hi:g} 之間")
                    cfg[k] = x
                else:
                    raise EditError(f"合成器沒有 `{k}`（可用：{' '.join([*synth.CHOICES, *synth.PARAMS])}）")
            return f"`{tr['id']}` 的合成器：{' '.join(a[1:])}", {"track": tr["id"]}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── MIDI 檔 ─────────────
    def _cmd_midi(self, cmd: ParsedCommand):
        """midi open <檔> [名稱]：開成新專案；midi add <檔> [at <位置>]：每一軌加進目前的專案。"""
        from .executor import CommandResult

        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        if sub not in ("open", "add") or not a or len(a) > (2 if sub == "open" else 3):
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：midi open <檔> [名稱] 或 midi add <檔> [at <位置>]")
        path = Path(a[0])
        if not path.is_file():
            raise EditError(f"找不到 MIDI 檔：{path}")
        src, parts = song_file.read(path)

        def track(tid: str, p: song_file.Part) -> dict[str, Any]:
            tr = new_track(tid, "other", "sound", BUILT_IN_SOUNDS, sound=p.sound.key)
            tr["mix"].update(wet=0.2, pan=p.sound.pan)
            return tr

        if sub == "open":
            name = "".join("_" if c in '\\/:*?"<>|' else c for c in (a[1] if len(a) > 1 else path.stem)).strip(" .") or "MIDI"
            folder, i = self.projects_dir / name, 2  # type: ignore[attr-defined]
            while folder.exists():
                folder, i = self.projects_dir / f"{name}_{i}", i + 1  # type: ignore[attr-defined]
            rec = self._empty_recipe(folder.name)  # type: ignore[attr-defined]
            m = EditModel(src.tpb)
            head = "tempo"
            m.add_src(head)
            m.tempo = [(t, v, head) for t, v, _ in src.tempo] or [(0, 500000, head)]
            m.timesig = [(t, n, d, head) for t, n, d, _ in src.timesig] or [(0, 4, 4, head)]
            for p in parts:
                rec["tracks"].append(track(p.name, p))
                m.add_group(p.name)
                song_file.place(m, p.name, p, src.tpb)
            rec["mix"]["group_gains_db"].setdefault("other", 0.0)
            self._create_project(folder, rec, m, cmd)  # type: ignore[attr-defined]
            return CommandResult(op="midi", raw=cmd.raw, ok=True, message=f"已把 `{path.name}` 開成專案 `{folder.name}`（{len(parts)} 軌）",
                                 data={"recipe_path": str(folder / "recipe.json"), "opened": True})

        def run(m: EditModel, rec: dict[str, Any]):
            if len(a) == 2 or (len(a) == 3 and a[1].lower() != "at"):
                raise EditSyntaxError("用法：midi add <檔> [at <位置>]")
            off = m.parse_position(a[2]) if len(a) == 3 else 0
            ids = []
            for p in parts:
                tid = p.name if all(t["id"] != p.name for t in rec["tracks"]) and p.name not in m.tracks else self._free_id(rec, p.name)
                rec["tracks"].append(track(tid, p))
                m.add_group(tid)
                song_file.place(m, tid, p, src.tpb, off)
                ids.append(tid)
            rec["mix"]["group_gains_db"].setdefault("other", 0.0)
            return f"加進 {len(ids)} 軌：{'、'.join(ids)}（速度沿用目前的專案）", {"tracks": ids}

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── 自選格式輸出 ─────────────
    def _export_format(self, cmd: ParsedCommand, state: dict[str, Any]):
        """export wav|mp3|flac [起-訖小節] [16|24|32] [取樣率] [位元率k]"""
        from .executor import CommandResult

        kind, span, bits, rate, kbps = cmd.args[0].lower(), None, "24", None, "320k"
        for tok in (t.lower() for t in cmd.args[1:]):
            if tok in BITS:
                bits = tok
            elif tok.isdigit() and int(tok) in RATES:
                rate = int(tok)
            elif re.fullmatch(r"(96|128|160|192|224|256|320)k", tok):
                kbps = tok
            elif re.fullmatch(r"\d+-\d+", tok):
                span = _bar_range(tok)
            else:
                raise EditSyntaxError(f"看不懂 `{tok}`；用法：export {kind} [起-訖小節] [16|24|32] [44100|48000|88200|96000] [128k～320k]")
        if kind == "flac" and bits == "32":
            raise EditSyntaxError("FLAC 只有 16 或 24 位元")
        recipe = self._require_loaded()  # type: ignore[attr-defined]
        note = self.registry.enforce_master_export(recipe)  # type: ignore[attr-defined]
        res = self._run_mix_into_new_version(state, mode_tag=f"export_{kind}", write_wav=False, keep_audio=True)  # type: ignore[attr-defined]
        y, sr = res.pop("audio"), int(recipe["project"]["sample_rate"])
        name = safe_name(recipe["project"]["name"])
        if span:
            m = self._ensure_model()  # type: ignore[attr-defined]
            t0, t1 = (m.tick_to_seconds(m.bar_to_tick(b)) for b in (span[0], span[1] + 1))
            y = y[:, int(t0 * sr): int(t1 * sr)].copy()
            if y.shape[1] == 0:
                raise EditError("這幾小節沒有聲音可以輸出")
            edge = min(int(0.005 * sr), y.shape[1] // 2)  # 從中間切開的地方收 5 毫秒，才不會有爆音
            curve = np.linspace(0, 1, edge, dtype=y.dtype)
            if edge:
                y[:, :edge] *= curve if t0 > 0 else 1
                y[:, -edge:] *= curve[::-1]
            name += f"_{span[0]}-{span[1]}小節"
        if rate and rate != sr:
            from scipy.signal import resample_poly

            g = gcd(rate, sr)
            y, sr = resample_poly(y, rate // g, sr // g, axis=1), rate
            y *= min(1.0, 0.999 / max(1e-9, float(np.abs(y).max())))
        path = Path(res["version_dir"]) / f"{name}.{kind}"
        if kind == "mp3":
            tmp = path.with_suffix(".tmp.wav")
            sf.write(str(tmp), y.T, sr, subtype="PCM_24")
            try:
                subprocess.run([str(self.ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp), "-c:a", "libmp3lame",  # type: ignore[attr-defined]
                                "-b:a", kbps, *(["-ar", "48000"] if sr > 48000 else []), str(path)], check=True, **NO_WINDOW)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            if bits == "16":  # 降到 16 位元前加一點點雜訊，安靜的地方才不會有顆粒感
                rng = np.random.default_rng(0)
                y = y + (rng.random(y.shape) - rng.random(y.shape)) / 32768
            sf.write(str(path), np.clip(y, -1, 1).T, sr, subtype=BITS[bits])
        what = kbps if kind == "mp3" else f"{bits} 位元"
        return CommandResult(op="export", raw=cmd.raw, ok=True, message=f"輸出好了：{path}（{what}、{sr} Hz、{y.shape[1] / sr:.1f} 秒）{note}",
                             data={"version_dir": str(res["version_dir"]), f"{kind}_path": str(path)})

    # ───────────── 自己的效果鏈 ─────────────
    @property
    def _chains_path(self) -> Path:
        return get_config_dir() / "fx_chains.json"

    def own_chains(self) -> dict[str, list[dict[str, Any]]]:
        return json.loads(self._chains_path.read_text(encoding="utf-8")) if self._chains_path.is_file() else {}

    def _fx_store(self, cmd: ParsedCommand):
        """fx store <軌> <名稱>；fx forget <名稱>"""
        from .executor import CommandResult

        chains = self.own_chains()
        if cmd.args[0].lower() == "forget":
            if len(cmd.args) != 2 or cmd.args[1] not in chains:
                raise EditError(f"沒有存過這條效果鏈（目前有：{'、'.join(chains) or '無'}）")
            chains.pop(cmd.args[1])
            msg = f"已刪除效果鏈 `{cmd.args[1]}`"
        else:
            self._need(list(cmd.args), 3, 3, "fx store <軌|bus:名> <名稱>")  # type: ignore[attr-defined]
            slots = self._fx_owner(self._require_loaded(), cmd.args[1]).get("fx") or []  # type: ignore[attr-defined]
            keep = [{k: v for k, v in copy.deepcopy(s).items() if k not in ("id", "key")} for s in slots if s["kind"] != "duck"]
            if not keep:
                raise EditError("這一軌沒有可以存的效果")
            chains[cmd.args[2]] = keep
            msg = f"存成效果鏈 `{cmd.args[2]}`（{len(keep)} 個效果），以後用 `fx chain <軌> {cmd.args[2]}`"
        write_text(self._chains_path, json.dumps(chains, ensure_ascii=False, indent=1))
        return CommandResult(op="fx", raw=cmd.raw, ok=True, message=msg, data={"kind": "fx"})


NOTE_TOOL_NAMES = {"legato": "連奏", "swing": "搖擺", "ramp": "力度漸變", "humanize": "擬人", "strum": "刷弦", "arp": "琶音",
                   "reverse": "倒著彈", "invert": "上下顛倒", "stretch": "伸縮", "snap": "對齊音階", "split": "切開", "join": "接起來", "accent": "輕重", "breathe": "換氣", "gate": "長短", "push": "力度"}
