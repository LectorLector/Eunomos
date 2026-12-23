"""U6 錄音指令（ConsoleSession 的 mixin）：`rec`、`take`，以及把錄好的內容換成可重播指令的收尾。

錄音本身由介面的走帶鈕啟動；停止後寫檔並產生 `take add …`（音訊）或 `note import …`（MIDI），之後都能 undo、重播。
裝置類設定（輸入、聲道、監聽、微調）存在這台電腦的介面設定，不寫進專案。語法見 docs/u6_recording.md。
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.assets.ui_settings import load_ui_settings, save_ui_setting
from eunomos.engine import audio_clips as ac
from eunomos.engine.midi_edit import EditError, EditModel, EditSyntaxError
from eunomos.engine.midi_in import input_names as midi_input_names
from eunomos.engine.recorder import Recorder, input_device_names, output_device_names, pick_channels

from .parser import ParsedCommand

CHANNEL_MODES = ("stereo", "left", "right", "mono")
BANK_LO, BANK_HI, BANK_STEP, BANK_NOTE_S, BANK_SLOT_S = 36, 96, 3, 2.5, 3.5


def rec_settings() -> dict[str, Any]:
    s = load_ui_settings().get("rec")
    return {"input": None, "output": None, "midi": None, "channels": "stereo", "monitor": False, "offset_ms": 0.0, **(s if isinstance(s, dict) else {})}


class RecordCommandsMixin:
    recipe: dict[str, Any] | None

    @property
    def rec_state(self) -> dict[str, Any]:
        """{"arm": 軌 id 或 None, "punch": [起秒, 迄秒] 或 None}。"""
        r = ((self.recipe or {}).get("ui") or {}).get("rec") or {}
        return {"arm": r.get("arm"), "punch": r.get("punch")}

    def takes(self, track: str) -> list[dict[str, Any]]:
        return copy.deepcopy(self._audio_track(self._require_loaded(), track).get("takes") or [])  # type: ignore[attr-defined]

    # ───────────── rec ─────────────
    def _cmd_rec(self, cmd: ParsedCommand):
        from .executor import CommandResult

        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        if sub in ("input", "output", "midi", "channels", "monitor", "offset"):  # 這台電腦的設定，不進專案、不能 undo
            self._need(a, 1, None if sub in ("input", "output", "midi") else 1, f"rec {sub} <值>")  # type: ignore[attr-defined]
            cur = rec_settings()
            v = " ".join(a)
            if sub in ("input", "output", "midi"):
                names = {"input": input_device_names, "output": output_device_names, "midi": midi_input_names}[sub]()
                if v.lower() == "default":
                    cur[sub] = None
                else:
                    hit = [n for n in names if n == v] or [n for n in names if v.lower() in n.lower()]
                    if len(hit) != 1:
                        raise CommandSyntax(cmd, f"找不到（或不只一個）裝置 `{v}`；可用：{'、'.join(names) or '無'}")
                    cur[sub] = hit[0]
            elif sub == "channels":
                if v.lower() not in CHANNEL_MODES:
                    raise CommandSyntax(cmd, f"聲道請寫 {'／'.join(CHANNEL_MODES)}")
                cur["channels"] = v.lower()
            elif sub == "monitor":
                if v.lower() not in ("on", "off"):
                    raise CommandSyntax(cmd, "用法：rec monitor on|off")
                cur["monitor"] = v.lower() == "on"
            else:
                cur["offset_ms"] = self._f(v, "毫秒")  # type: ignore[attr-defined]
            save_ui_setting("rec", cur)
            return CommandResult(op="rec", raw=cmd.raw, ok=True, message=f"錄音設定：{sub} = {v}", data={"kind": "rec", **cur})

        def run(_m, rec: dict[str, Any]):
            st = rec.setdefault("ui", {}).setdefault("rec", {})
            if sub == "arm":
                self._need(a, 1, 1, "rec arm <軌|off>")  # type: ignore[attr-defined]
                if a[0].lower() == "off":
                    st.pop("arm", None)
                    return "已取消備錄", {}
                st["arm"] = self._resolve_track(rec, a[0])["id"]  # type: ignore[attr-defined]
                return f"`{st['arm']}` 備錄", {"track": st["arm"]}
            if sub == "punch":
                self._need(a, 1, 2, "rec punch <起> <迄>|off")  # type: ignore[attr-defined]
                if a[0].lower() == "off":
                    st.pop("punch", None)
                    return "已關閉插入錄音範圍", {}
                self._need(a, 2, 2, "rec punch <起> <迄>|off")  # type: ignore[attr-defined]
                p = [self._pos_s(a[0]), self._pos_s(a[1])]  # type: ignore[attr-defined]
                if p[1] <= p[0]:
                    raise EditError("插入錄音的終點必須晚於起點")
                st["punch"] = p
                return f"只錄 {p[0]:.2f}–{p[1]:.2f} 秒", {}
            raise EditSyntaxError(f"不支援的 rec 子指令：`{sub}`（支援 arm／punch／input／output／midi／channels／monitor／offset）")

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── take ─────────────
    def _cmd_take(self, cmd: ParsedCommand):
        from .executor import CommandResult

        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        usage = {"add": "take add <軌> <檔案> <起> <迄> [from <檔內秒>]", "use": "take use <軌> <錄音> [<起> <迄>]",
                 "del": "take del <軌> <錄音>", "list": "take list <軌>"}
        if sub not in usage:
            raise EditSyntaxError(f"不支援的 take 子指令：`{sub}`（支援 {'／'.join(usage)}）")
        if sub == "list":
            self._need(a, 1, 1, usage[sub])  # type: ignore[attr-defined]
            ts = self.takes(a[0])
            rows = [f"{t['id']}  {t['start']:.2f}–{t['start'] + t['length_s']:.2f}s  {t['file']}" for t in ts]
            return CommandResult(op="take", raw=cmd.raw, ok=True, message=f"{len(ts)} 次錄音\n" + "\n".join(rows), data={"kind": "take", "takes": ts})

        def find(tr: dict[str, Any], ref: str) -> dict[str, Any]:
            key = f"t{ref}" if ref.isdigit() else ref
            t = next((t for t in tr.get("takes") or [] if t["id"] == key), None)
            if t is None:
                raise EditError(f"`{tr['id']}` 沒有錄音 `{ref}`（共 {len(tr.get('takes') or [])} 次）")
            return t

        def run(_m, rec: dict[str, Any]):
            tr_need = {"add": (4, 6), "use": (2, 4), "del": (2, 2)}[sub]
            self._need(a, *tr_need, usage[sub])  # type: ignore[attr-defined]
            tr = self._audio_track(rec, a[0])  # type: ignore[attr-defined]
            takes, clips = tr.setdefault("takes", []), tr.setdefault("clips", [])
            if sub == "add":
                if len(a) not in (4, 6) or (len(a) == 6 and a[4].lower() != "from"):
                    raise EditSyntaxError(usage[sub])
                pdir = self._project_dir()  # type: ignore[attr-defined]
                src = Path(a[1])
                if src.is_absolute():
                    rel = self._copy_into_project(src) if src.is_file() else None  # type: ignore[attr-defined]
                else:
                    rel = a[1] if (pdir / src).is_file() else None
                if rel is None:
                    raise EditError(f"找不到音訊檔：{a[1]}")
                s, e = self._pos_s(a[2]), self._pos_s(a[3])  # type: ignore[attr-defined]
                off = self._f(a[5].lower().rstrip("s"), "檔內秒") if len(a) == 6 else 0.0  # type: ignore[attr-defined]
                length = min(e - s, ac.source_duration_s(pdir / rel) - off)
                if length <= 0.01 or off < 0:
                    raise EditError("錄音範圍是空的")
                n = max([int(t["id"][1:]) for t in takes] + [0]) + 1
                t = {"id": f"t{n}", "file": rel, "start": s, "length_s": length, "src_offset_s": off}
                takes.append(t)
                ac.comp_take(clips, t, s, s + length)
                return f"`{tr['id']}` 新增第 {n} 次錄音（{s:.2f}–{s + length:.2f} 秒），已放上主軌", {"track": tr["id"], "take": t["id"]}
            t = find(tr, a[1])
            if sub == "del":
                takes.remove(t)
                if not takes:
                    tr.pop("takes")
                return f"已從 `{tr['id']}` 移除錄音 {t['id']}（主軌上已用的部分保留，檔案不刪）", {"track": tr["id"]}
            if len(a) == 3:
                raise EditSyntaxError(usage[sub])
            s0, e0 = float(t["start"]), float(t["start"]) + float(t["length_s"])
            s, e = (self._pos_s(a[2]), self._pos_s(a[3])) if len(a) == 4 else (s0, e0)  # type: ignore[attr-defined]
            s, e = max(s, s0), min(e, e0)
            if e - s <= 0.01:
                raise EditError(f"範圍與錄音 {t['id']}（{s0:.2f}–{e0:.2f} 秒）沒有重疊")
            ac.comp_take(clips, t, s, e)
            return f"`{tr['id']}` 在 {s:.2f}–{e:.2f} 秒改用錄音 {t['id']}", {"track": tr["id"], "take": t["id"]}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── 收尾：寫檔並產生指令 ─────────────
    def _next_file(self, stem: str, suffix: str) -> Path:
        d = self._project_dir() / ac.AUDIO_DIR  # type: ignore[attr-defined]
        d.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w\-]+", "_", stem)
        used = [int(m.group(1)) for p in d.glob(f"rec_*{suffix}") if (m := re.fullmatch(rf"rec_{re.escape(safe)}_(\d+)", p.stem))]
        return d / f"rec_{safe}_{max(used, default=0) + 1}{suffix}"

    def finish_audio_recording(self, r: Recorder, track: str, channels: str = "stereo") -> list[str]:
        """寫成一個 WAV，回傳要執行的 `take add` 指令（循環錄音每輪一條）。"""
        x, first = r.audio()
        x = pick_channels(x, channels)
        if first < 0:  # 時間軸 0 之前的預備拍不留
            x, first = x[:, int(round(-first)):], 0.0
        end = min(r.end_u, first + x.shape[1])
        punch = self.rec_state["punch"]
        cmds = []
        rows = []
        for u0, u1, place in r.passes(end):
            u0, place = (u0, place) if u0 >= first else (first, place + first - u0)
            s, e = place / r.sr, (place + u1 - u0) / r.sr
            if punch:
                ns, ne = max(s, punch[0]), min(e, punch[1])
                u0 += (ns - s) * r.sr
                s, e = ns, ne
            if e - s > 0.02:
                rows.append((s, e, (u0 - first) / r.sr))
        if not rows:
            raise EditError("沒有錄到指定範圍內的聲音")
        path = self._next_file(track, ".wav")
        sf.write(str(path), x.T, r.sr, subtype="PCM_24")
        rel = f"{ac.AUDIO_DIR}/{path.name}"
        for s, e, off in rows:
            cmds.append(f'take add "{track}" "{rel}" {s:.6f}s {e:.6f}s from {off:.6f}')
        return cmds

    def save_raw_recording(self, r: Recorder, track: str) -> Path | None:
        """備援：不對齊，直接把收到的聲音存檔。"""
        if not r.blocks:
            return None
        path = self._next_file(f"{track}_raw", ".wav")
        sf.write(str(path), np.concatenate([b for _, b in r.blocks], axis=1).T, r.sr, subtype="PCM_24")
        return path

    def finish_midi_recording(self, r: Recorder, track: str) -> list[str]:
        notes = r.midi_notes()
        punch = self.rec_state["punch"]
        if punch:
            notes = [n for n in notes if punch[0] <= n[0] < punch[1]]
        if not notes:
            raise EditError("沒有收到音符")
        m: EditModel = self._ensure_model()  # type: ignore[attr-defined]
        ev = []
        for t, which, v in r.midi_controls():
            if not punch or punch[0] <= t < punch[1]:
                ev.append((m.seconds_to_tick(t), 0, mido.Message("pitchwheel", pitch=v) if which == "bend"
                           else mido.Message("control_change", control=which, value=v)))
        for t, d, p, v in notes:
            a = m.seconds_to_tick(t)
            ev += [(a, 2, mido.Message("note_on", note=p, velocity=v)), (max(a + 1, m.seconds_to_tick(t + d)), 1, mido.Message("note_off", note=p))]
        mid = mido.MidiFile(type=0, ticks_per_beat=m.tpb)
        trk = mido.MidiTrack()
        now = 0
        for tick, _order, msg in sorted(ev, key=lambda x: x[:2]):
            trk.append(msg.copy(time=tick - now))
            now = tick
        mid.tracks.append(trk)
        path = self._next_file(track, ".mid")
        mid.save(str(path))
        return [f'note import "{track}" "{ac.AUDIO_DIR}/{path.name}"']

    # ───────────── 試彈用單音 ─────────────
    def live_bank(self, track: str) -> tuple[dict[int, np.ndarray], bool]:
        """用該軌樂器渲染一排單音（每 3 個半音一個，其餘重新取樣），回傳 (音高→聲音, 是否單發)。結果走分軌快取，第二次很快。"""
        from eunomos.engine.pipeline import render_stems_cached

        rec = copy.deepcopy(self._require_loaded())  # type: ignore[attr-defined]
        tr = self._resolve_track(rec, track)  # type: ignore[attr-defined]
        if tr.get("kind") == "audio":
            raise EditError("音訊軌不能用 MIDI 鍵盤彈")
        pads = (tr.get("sampler") or {}).get("pads")
        inst = INSTRUMENTS.get(str(tr.get("sound") or ""))
        lo, hi = (inst.low, inst.high) if inst else (BANK_LO, BANK_HI)
        pitches = sorted(int(p) for p in pads) if pads is not None else list(range(lo, hi + 1, BANK_STEP))
        if not pitches:
            return {}, True
        src = tr["id"]
        tr.update(source_tracks=[src], use_cc1=False)
        for k in ("fx", "sends", "lanes", "out"):
            tr.pop(k, None)
        rec["tracks"], rec["buses"], rec["automation"] = [tr], [], []
        m = EditModel(480)
        m.add_group(src)
        sec = lambda s: int(round(s * 960))  # noqa: E731  120 BPM
        for i, p in enumerate(pitches):
            m.add_note(src, sec(i * BANK_SLOT_S), p, sec(BANK_NOTE_S), 100)
        d = Path(self.work_dir) / "live"  # type: ignore[attr-defined]
        d.mkdir(parents=True, exist_ok=True)
        st = render_stems_cached(
            recipe=rec, midi_path=m.to_midi(d / f"bank_{re.sub(r'[^A-Za-z0-9]+', '_', src)}.mid"), cache_dir=self.cache_dir, work_dir=d,  # type: ignore[attr-defined]
            presets_dir=self.presets_dir, host_kind=self.host_kind,  # type: ignore[attr-defined]
            max_retries=2, vst3_instruments=self.vst3_instruments,  # type: ignore[attr-defined]
            project_dir=self._project_dir(), verify_stems=False,  # type: ignore[attr-defined]
        )
        bad = [w for w in st.get("worker_results", []) if not w.ok]
        if bad:
            raise EditError(f"試彈音色準備失敗：{bad[0].error}")
        sr, x = int(st["sample_rate"]), st["stems"][src]
        slot = int(BANK_SLOT_S * sr)
        base = {p: np.ascontiguousarray(x[:, i * slot : (i + 1) * slot], dtype=np.float32) for i, p in enumerate(pitches)}
        if pads is not None:
            return base, True
        bank: dict[int, np.ndarray] = {}
        for q in range(max(0, lo - 1), min(127, hi + 1) + 1):
            p = min(pitches, key=lambda z: abs(z - q))
            if p == q:
                bank[q] = base[p]
                continue
            r = 2.0 ** ((q - p) / 12.0)
            pos = np.arange(int(slot / r)) * r
            bank[q] = np.stack([np.interp(pos, np.arange(slot), c) for c in base[p]]).astype(np.float32)
        return bank, False


def CommandSyntax(cmd: ParsedCommand, msg: str) -> Exception:  # noqa: N802
    from .parser import CommandSyntaxError

    return CommandSyntaxError(cmd.line_no, cmd.raw, msg)
