"""U7 節奏指令（ConsoleSession 的 mixin）：`sampler add|pad|unpad|melodic`、`step set|fill|clear`。

MIDI 是唯一真相：`step` 只是把某小節的音符用格子讀寫，不另存 pattern。語法見 docs/u7_rhythm.md。
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import soundfile as sf

from eunomos.engine import drumkit
from eunomos.engine.midi_edit import EditError, EditModel, EditSyntaxError, parse_pitch, pitch_name

from .parser import ParsedCommand
from .tracks import USER_AUDIO, new_track

STEP_VEL = 90
ACCENT_ADD = 25
SOFT_SUB = 30
_OPT_RE = re.compile(r"^(name|gain|pan|pitch|choke|oneshot|root|attack|release|swing|vel)=(.*)$", re.IGNORECASE)


def step_velocity(ch: str, base: int = STEP_VEL) -> int:
    return max(1, min(127, base + {"x": 0, "X": ACCENT_ADD, "o": -SOFT_SUB}[ch]))


def step_ticks(t0: int, length: int, n: int, swing: float = 50.0) -> list[tuple[int, int]]:
    """小節切 n 格的 (起點 tick, 長度)。每兩格的第二格延到該對的 swing% 處（50＝平均）。"""
    cell = Fraction(length, n)
    edges = [cell * i for i in range(n + 1)]
    for i in range(1, n, 2):
        edges[i] = cell * (i - 1) + 2 * cell * Fraction(swing).limit_denominator(1000) / 100
    ticks = [t0 + int(e + Fraction(1, 2)) for e in edges]
    return [(a, b - a) for a, b in zip(ticks, ticks[1:])]


def _split_opts(tokens: list[str], allowed: tuple[str, ...]) -> tuple[list[str], dict[str, str]]:
    plain, opts = [], {}
    for t in tokens:
        m = _OPT_RE.match(t)
        if not m:
            plain.append(t)
            continue
        key = m.group(1).lower()
        if key not in allowed:
            raise EditSyntaxError(f"不支援的參數 `{t}`（可用：{'、'.join(allowed)}）")
        opts[key] = m.group(2).strip("\"'")
    return plain, opts


def _num(text: str, what: str, lo: float, hi: float) -> float:
    try:
        v = float(text)
    except ValueError as exc:
        raise EditSyntaxError(f"{what} 必須是數字（收到 `{text}`）") from exc
    if not lo <= v <= hi:
        raise EditError(f"{what} 範圍是 {lo:g}～{hi:g}（收到 {v:g}）")
    return v


class PatternCommandsMixin:
    recipe: dict[str, Any] | None

    def _sampler_track(self, rec: dict[str, Any], ref: str) -> dict[str, Any]:
        tr = self._resolve_track(rec, ref)  # type: ignore[attr-defined]
        if tr.get("instrument_type") != "sampler":
            raise EditError(f"`{tr['id']}` 不是取樣器軌（先 `sampler add <軌>`）")
        return tr

    def _import_sample(self, text: str) -> str:
        """回傳相對專案資料夾的路徑；專案外的檔案複製到 audio/。"""
        pdir = Path(self._project_dir()).resolve()  # type: ignore[attr-defined]
        src = Path(text)
        if not src.is_absolute() and (pdir / src).is_file():
            src = pdir / src
        src = src.resolve()
        if not src.is_file():
            raise EditError(f"找不到取樣檔：{text}")
        try:
            sf.info(str(src))
        except Exception as exc:
            raise EditError(f"無法讀取音訊檔 `{src.name}`：{exc}") from exc
        if src.is_relative_to(pdir):
            return src.relative_to(pdir).as_posix()
        return self._copy_into_project(src)  # type: ignore[attr-defined]

    # ───────────── sampler ─────────────
    def _cmd_sampler(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])

        def run(m: EditModel, rec: dict[str, Any]):
            if sub == "add":
                self._need(a, 1, 2, "sampler add <軌> [kit|empty]")  # type: ignore[attr-defined]
                tid, kind = a[0], (a[1].lower() if len(a) > 1 else "kit")
                if kind not in ("kit", "empty"):
                    raise EditSyntaxError("用法：sampler add <軌> [kit|empty]")
                if any(t["id"] == tid for t in rec["tracks"]):
                    raise EditError(f"軌道 `{tid}` 已存在")
                if kind == "kit":
                    drumkit.write_kit(self._project_dir(), int(rec["project"]["sample_rate"]))  # type: ignore[attr-defined]
                rec["tracks"].append(new_track(tid, "other", "sampler", USER_AUDIO,
                                               sampler={"pads": drumkit.kit_pads() if kind == "kit" else {}}))
                rec["mix"]["group_gains_db"].setdefault("other", 0.0)
                m.add_group(tid)
                return f"已新增取樣器軌 `{tid}`（{'內建鼓組' if kind == 'kit' else '空白'}）", {"track": tid}
            if sub == "pad":
                plain, opts = _split_opts(a, ("name", "gain", "pan", "pitch", "choke", "oneshot"))
                usage = "sampler pad <軌> <音高> [檔案] [name=] [gain=] [pan=] [pitch=] [choke=] [oneshot=on|off]"
                self._need(plain, 2, 3, usage)  # type: ignore[attr-defined]
                tr = self._sampler_track(rec, plain[0])
                pitch = str(parse_pitch(plain[1]))
                cfg = tr.setdefault("sampler", {})
                pads = cfg.get("pads") or {}
                pad = dict(pads.get(pitch) or {})
                if len(plain) > 2:
                    pad["file"] = self._import_sample(plain[2])
                    if "name" not in pad or "name" not in opts:
                        pad["name"] = Path(plain[2]).stem
                if "file" not in pad:
                    raise EditError(f"墊 {pitch} 還沒有取樣檔；用法：{usage}")
                if "name" in opts:
                    pad["name"] = opts["name"]
                for key, field, lo, hi in (("gain", "gain_db", -96, 24), ("pan", "pan", -1, 1), ("pitch", "pitch", -24, 24)):
                    if key in opts:
                        pad[field] = _num(opts[key], key, lo, hi)
                if "choke" in opts:
                    pad["choke"] = int(_num(opts["choke"], "choke", 0, 127))
                if "oneshot" in opts:
                    pad["oneshot"] = opts["oneshot"].lower() in ("on", "true", "1")
                pads[pitch] = pad
                cfg.pop("melodic", None)
                cfg["pads"] = pads
                return f"已設定 `{tr['id']}` 的墊 {pitch}（{pad.get('name', '')}）", {"track": tr["id"]}
            if sub == "unpad":
                self._need(a, 2, 2, "sampler unpad <軌> <音高>")  # type: ignore[attr-defined]
                tr = self._sampler_track(rec, a[0])
                pitch = str(parse_pitch(a[1]))
                if (tr.get("sampler") or {}).get("pads", {}).pop(pitch, None) is None:
                    raise EditError(f"`{tr['id']}` 沒有墊 {pitch}")
                return f"已移除 `{tr['id']}` 的墊 {pitch}", {"track": tr["id"]}
            if sub == "melodic":
                plain, opts = _split_opts(a, ("root", "attack", "release"))
                usage = "sampler melodic <軌> <檔案> root=<音高> [attack=秒] [release=秒]"
                self._need(plain, 2, 2, usage)  # type: ignore[attr-defined]
                if "root" not in opts:
                    raise EditSyntaxError(f"缺少 root=；用法：{usage}")
                tr = self._sampler_track(rec, plain[0])
                root = parse_pitch(opts["root"])
                tr["sampler"] = {"melodic": {
                    "file": self._import_sample(plain[1]), "root": root,
                    "attack_s": _num(opts.get("attack", "0.005"), "attack", 0, 10),
                    "release_s": _num(opts.get("release", "0.1"), "release", 0, 10),
                }}
                return f"已將 `{tr['id']}` 設為旋律取樣器（根音 {pitch_name(root)}）", {"track": tr["id"]}
            raise EditSyntaxError(f"不支援的 sampler 子指令：`{sub}`（支援 add／pad／unpad／melodic）")

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]

    # ───────────── step ─────────────
    def _cmd_step(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])

        def bar_span(m: EditModel, bar: int) -> tuple[int, int]:
            return m.bar_to_tick(bar), m.bar_length_ticks(bar)

        def bars(tok: str) -> list[int]:
            mm = re.fullmatch(r"(\d+)(?:-(\d+))?", tok)
            if not mm:
                raise EditSyntaxError(f"小節範圍格式是 起-迄（收到 `{tok}`）")
            lo, hi = int(mm.group(1)), int(mm.group(2) or mm.group(1))
            if lo < 1 or hi < lo or hi - lo >= 2000:
                raise EditError(f"小節範圍不合理：{tok}")
            return list(range(lo, hi + 1))

        def clear(m: EditModel, key: str, bar: int, pitch: int | None = None) -> int:
            t0, length = bar_span(m, bar)
            return m.delete_notes(key, m.select_range(key, t0, t0 + length, pitch, pitch))

        def run(m: EditModel, rec: dict[str, Any]):
            if sub == "set":
                plain, opts = _split_opts(a, ("swing", "vel"))
                usage = "step set <軌> <小節> <音高> <樣式> [swing=50-75] [vel=1-127]"
                self._need(plain, 4, 4, usage)  # type: ignore[attr-defined]
                key, bar, pitch, pat = m.resolve_key(plain[0]), self._int(plain[1], "小節"), parse_pitch(plain[2]), plain[3]  # type: ignore[attr-defined]
                if not re.fullmatch(r"[xXo.\-]{1,64}", pat):
                    raise EditSyntaxError("樣式只能用 x（一般）、X（重音）、o（輕音）、- 或 .（休止），最多 64 格")
                swing = _num(opts.get("swing", "50"), "swing", 50, 75)
                vel = int(_num(opts.get("vel", str(STEP_VEL)), "vel", 1, 127))
                clear(m, key, bar, pitch)
                t0, length = bar_span(m, bar)
                count, ids = 0, []
                for ch, (start, dur) in zip(pat, step_ticks(t0, length, len(pat), swing)):
                    if ch in "xXo":
                        ids.append(m.add_note(key, start, pitch, max(1, dur), step_velocity(ch, vel)))
                        count += 1
                self._touched(m, key, ids)  # type: ignore[attr-defined]
                return f"{key} 第 {bar} 小節 {pitch_name(pitch)}：{count} 下", {"track": key}
            if sub == "fill":
                usage = "step fill <軌> <來源小節> to <起>-<迄>"
                self._need(a, 4, 4, usage)  # type: ignore[attr-defined]
                if a[2].lower() != "to":
                    raise EditSyntaxError(f"用法：{usage}")
                key, src = m.resolve_key(a[0]), self._int(a[1], "小節")  # type: ignore[attr-defined]
                s0, slen = bar_span(m, src)
                source = [n for n in m.notes(key) if s0 <= n.start < s0 + slen]
                targets = [b for b in bars(a[3]) if b != src]
                for b in targets:
                    clear(m, key, b)
                    t0, length = bar_span(m, b)
                    for n in source:
                        if n.start - s0 < length:
                            m.add_note(key, t0 + n.start - s0, n.pitch, n.dur, n.vel, n.ch)
                return f"已把第 {src} 小節填到 {len(targets)} 個小節", {"track": key}
            if sub == "clear":
                self._need(a, 2, 2, "step clear <軌> <小節|起-迄>")  # type: ignore[attr-defined]
                key = m.resolve_key(a[0])
                n = sum(clear(m, key, b) for b in bars(a[1]))
                return f"已清除 {n} 個音符", {"track": key}
            raise EditSyntaxError(f"不支援的 step 子指令：`{sub}`（支援 set／fill／clear）")

        return self._edit_apply(cmd, run)  # type: ignore[attr-defined]
