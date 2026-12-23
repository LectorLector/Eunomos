"""U4 音訊軌指令（ConsoleSession 的 mixin）：`audio add`、`clip import|move|trim|split|gain|fade|del`。

全部走 `_edit_apply`（可 undo、可重播、觸發 `on_edit_changed`）。語法見 docs/u4_audio.md。
片段時間一律存成秒；位置可寫 `12.5s`（秒）或 `小節.拍`（以指令當下的速度地圖換算成秒）。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eunomos.engine import audio_clips as ac
from eunomos.engine.fxchain import key_dependents
from eunomos.engine.midi_edit import EditError, EditSyntaxError
from eunomos.engine.tune import is_skipped, scale_pcs

from .parser import ParsedCommand
from .tracks import USER_AUDIO, new_track


class AudioCommandsMixin:
    recipe: dict[str, Any] | None

    # ───────────── 唯讀 API（GUI 用，回傳複本） ─────────────
    @property
    def audio_tracks(self) -> list[str]:
        return [t["id"] for t in (self.recipe or {}).get("tracks", []) if t.get("kind") == "audio"]

    def audio_clips(self, track: str) -> list[dict[str, Any]]:
        import copy

        rec = self._require_loaded()  # type: ignore[attr-defined]
        return copy.deepcopy(self._audio_track(rec, track).get("clips") or [])

    def audio_stem(self, track: str) -> np.ndarray | None:
        """該音訊軌目前的乾聲分軌 (2, n)；尚未渲染分軌時回傳 None。供即時層 `update_track_stem` 使用。"""
        st = self._stem_state  # type: ignore[attr-defined]
        return None if st is None else st["stems"].get(self._audio_track(self._require_loaded(), track)["id"])  # type: ignore[attr-defined]

    # ───────────── 內部 ─────────────
    def _audio_track(self, rec: dict[str, Any], ref: str) -> dict[str, Any]:
        tr = self._resolve_track(rec, ref)  # type: ignore[attr-defined]
        if tr.get("kind") != "audio":
            raise EditError(f"`{tr['id']}` 不是音訊軌（先 `audio add <軌>`）")
        return tr

    def _sync_audio_stems(self) -> None:
        """把音訊軌的片段重新擺成分軌，寫進目前分軌狀態（內容沒變就略過）；undo、渲染分軌後都會呼叫。"""
        st = self._stem_state  # type: ignore[attr-defined]
        rec = self.recipe
        if st is None or rec is None:
            return
        sr = int(st["sample_rate"])
        clip_end = max((float(c["start"]) + float(c["length_s"]) for t in rec["tracks"] for c in t.get("clips") or []), default=0.0)
        dur = float(np.ceil(clip_end + float(rec["project"]["tail_s"])))
        if dur > float(st.get("dur_s", 0.0)):  # 片段超出目前長度：全部分軌補零到新長度（只增不減）
            n_new = int(dur * sr)
            for k, v in st["stems"].items():
                st["stems"][k] = np.pad(v, ((0, 0), (0, n_new - v.shape[1])))
            st["dur_s"], st["n_samples"] = dur, n_new
        n = int(st["n_samples"])
        sigs = st.setdefault("audio_sig", {})
        pdir = self._project_dir()  # type: ignore[attr-defined]
        live = set()
        for tr in rec["tracks"]:
            if tr.get("kind") != "audio":
                continue
            tid = tr["id"]
            live.add(tid)
            sig = repr(tr.get("clips") or [])
            if sigs.get(tid) == sig and tid in st["stems"]:
                continue
            st["stems"][tid] = ac.render_audio_track(tr, pdir, sr, n)
            sigs[tid] = sig
            for cache in (self._stem_lufs_cache, self._stem_balance_cache, self._stem_eq_cache):  # type: ignore[attr-defined]
                for k in {tid} | key_dependents(rec, {tid}):
                    cache.pop(k, None)
        for tid in [k for k in sigs if k not in live]:
            sigs.pop(tid)
            st["stems"].pop(tid, None)

    def _pos_s(self, tok: str) -> float:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)s", tok.lower())
        if m:
            return float(m.group(1))
        model = self._ensure_model()  # type: ignore[attr-defined]
        return float(model.tick_to_seconds(model.parse_position(tok)))

    @staticmethod
    def _f(tok: str, what: str) -> float:
        try:
            return float(tok)
        except ValueError as exc:
            raise EditSyntaxError(f"{what} 必須是數字（收到 `{tok}`）") from exc

    def _copy_into_project(self, src: Path) -> str:
        """把音訊檔複製到 <專案>/audio/（同名同內容就重用，同名不同內容加序號），回傳相對路徑。"""
        d = self._project_dir() / ac.AUDIO_DIR  # type: ignore[attr-defined]
        d.mkdir(parents=True, exist_ok=True)
        dst, i = d / src.name, 2
        while dst.exists() and dst.read_bytes() != src.read_bytes():
            dst = d / f"{src.stem}_{i}{src.suffix}"
            i += 1
        if not dst.exists():
            shutil.copy2(src, dst)
        return f"{ac.AUDIO_DIR}/{dst.name}"

    # ───────────── audio add ─────────────
    def _cmd_audio(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        if sub != "add":
            raise EditSyntaxError("用法：audio add <軌道id> [群組]")

        def run(_m, rec: dict[str, Any]):
            self._need(a, 1, 2, "audio add <軌道id> [群組=other]")  # type: ignore[attr-defined]
            tid, group = a[0], (a[1] if len(a) > 1 else "other")
            if any(t["id"] == tid for t in rec["tracks"]):
                raise EditError(f"軌道 `{tid}` 已存在")
            rec["tracks"].append(new_track(tid, group, "audio", USER_AUDIO, kind="audio", clips=[]))
            rec["mix"]["group_gains_db"].setdefault(group, 0.0)
            return f"已新增音訊軌 `{tid}`（群組 {group}）", {"track": tid}

        res = self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]
        return res

    # ───────────── clip ─────────────
    def _cmd_clip(self, cmd: ParsedCommand):
        sub, a = cmd.args[0].lower(), list(cmd.args[1:])
        usage = {
            "import": "clip import <軌> <檔案> [at <位置>]", "move": "clip move <軌> <片段> <位置> [to <目標軌>]",
            "trim": "clip trim <軌> <片段> start|end <位置>", "split": "clip split <軌> <片段> <位置>",
            "tune": "clip tune <軌> <片段> <強度 0-100|off> [音階，例 A:minor；預設半音階]",
            "tuneskip": "clip tuneskip <軌> <片段> <音序號> [on|off]", "notes": "clip notes <軌> <片段>",
            "pitch": "clip pitch <軌> <片段> <半音>", "stretch": "clip stretch <軌> <片段> <倍率|to <長度秒>s>",
            "gain": "clip gain <軌> <片段> <dB>", "fade": "clip fade <軌> <片段> in|out <秒>", "del": "clip del <軌> <片段>",
            "dup": "clip dup <軌> <片段> [位置]", "loop": "clip loop <軌> <片段> <次數>", "reverse": "clip reverse <軌> <片段>",
            "normalize": "clip normalize <軌> <片段> [峰值dB=-1]", "xfade": "clip xfade <軌> <片段> [秒=0.05]",
        }
        if sub not in usage:
            raise EditSyntaxError(f"不支援的 clip 子指令：`{sub}`（支援 {'／'.join(usage)}）")

        if sub == "notes":  # 只查詢，不改專案
            from eunomos.engine.midi_edit import pitch_name

            from .executor import CommandResult

            self._need(a, 2, 2, usage[sub])  # type: ignore[attr-defined]
            rec = self._require_loaded()  # type: ignore[attr-defined]
            c = ac.find_clip(self._audio_track(rec, a[0]).get("clips") or [], a[1])
            notes = ac.clip_notes(c, self._project_dir(), int(rec["project"]["sample_rate"]))  # type: ignore[attr-defined]
            rows = [f"{q['n']:>4}  {q['t0']:7.2f}–{q['t1']:.2f}s  {pitch_name(int(round(q['pitch'])))} {(q['pitch'] - round(q['pitch'])) * 100:+.0f} 音分"
                    + ("（不修）" if q["skip"] else "") for q in notes]
            return CommandResult(op="clip", raw=cmd.raw, ok=True, message=f"片段 {c['id']} 偵測到 {len(notes)} 個音（時間為原檔秒數）\n" + "\n".join(rows),
                                 data={"kind": "clip", "notes": notes})

        def run(_m, rec: dict[str, Any]):
            lo, hi = {"dup": (2, 3), "loop": (3, 3), "reverse": (2, 2), "normalize": (2, 3), "xfade": (2, 3), "tune": (3, 4), "tuneskip": (3, 4), "pitch": (3, 3), "stretch": (3, 4), "import": (2, 4), "move": (3, 5), "trim": (4, 4), "split": (3, 3), "gain": (3, 3), "fade": (4, 4), "del": (2, 2)}[sub]
            self._need(a, lo, hi, usage[sub])  # type: ignore[attr-defined]
            tr = self._audio_track(rec, a[0])
            clips = tr.setdefault("clips", [])
            pdir = self._project_dir()  # type: ignore[attr-defined]
            if sub == "import":
                if len(a) == 4 and a[2].lower() != "at":
                    raise EditSyntaxError(usage[sub])
                src = Path(a[1])
                if not src.is_file():
                    raise EditError(f"找不到音訊檔：{src}")
                try:
                    length = ac.source_duration_s(src)
                except Exception as exc:
                    raise EditError(f"無法讀取音訊檔 {src.name}：{exc}") from exc
                start = self._pos_s(a[3]) if len(a) == 4 else 0.0
                rel = self._copy_into_project(src)
                c = ac.new_clip(clips, rel, start, length)
                return f"已匯入 `{rel}` 到 `{tr['id']}` 為片段 {c['id']}（{length:.3f} 秒，起點 {start:.3f} 秒）", {"track": tr["id"], "clip": c["id"]}
            c = ac.find_clip(clips, a[1])
            if sub == "move":
                if len(a) != 3 and not (len(a) == 5 and a[3].lower() == "to"):
                    raise EditSyntaxError(usage[sub])
                ac.move_clip(c, self._pos_s(a[2]))
                if len(a) == 5:
                    dst = self._audio_track(rec, a[4])
                    if dst is not tr:
                        others = dst.setdefault("clips", [])
                        if any(o["id"] == c["id"] for o in others):  # id 撞號：取目標軌下一號
                            c["id"] = f"c{max(int(o['id'][1:]) for o in others if o['id'][1:].isdigit()) + 1}"
                        clips.remove(c)
                        others.append(c)
                        return f"已把片段移到 `{dst['id']}`（片段 {c['id']}）", {"track": dst["id"], "clip": c["id"], "from": tr["id"]}
            elif sub == "trim":
                where = a[2].lower()
                if where == "start":
                    ac.trim_clip_start(c, self._pos_s(a[3]))
                elif where == "end":
                    ac.trim_clip_end(c, self._pos_s(a[3]), ac.source_duration_s(pdir / c["file"]))
                else:
                    raise EditSyntaxError(usage[sub])
            elif sub == "split":
                right = ac.split_clip(clips, c, self._pos_s(a[2]))
                return f"已在 {a[2]} 切割片段 {c['id']}（新片段 {right['id']}）", {"track": tr["id"], "clip": c["id"], "new_clip": right["id"]}
            elif sub in ("dup", "loop"):
                times = int(self._f(a[2], "次數")) if sub == "loop" else 1
                if not 1 <= times <= 200:
                    raise EditError("次數要在 1～200 之間")
                at = self._pos_s(a[2]) if sub == "dup" and len(a) == 3 else ac.clip_end(c)
                made = [ac.copy_clip(clips, c, at + i * float(c["length_s"])) for i in range(times)]
                return f"複製片段 {c['id']}（新片段 {'、'.join(x['id'] for x in made)}）", {"track": tr["id"], "clip": made[-1]["id"]}
            elif sub == "reverse":
                ac.reverse_clip(c, pdir)
            elif sub == "normalize":
                ac.normalize_clip(c, pdir, int(rec["project"]["sample_rate"]), self._f(a[2], "峰值") if len(a) == 3 else -1.0)
            elif sub == "xfade":
                ac.crossfade(clips, c, self._f(a[2], "秒") if len(a) == 3 else 0.05)
            elif sub == "tune":
                if a[2].lower() == "off":
                    c.pop("tune", None)
                else:
                    pct = self._f(a[2], "強度")
                    if not 0 < pct <= 100:
                        raise EditError("修音強度必須在 0..100（關閉請寫 off）")
                    cur = c.get("tune") or {}
                    scale = a[3] if len(a) == 4 else cur.get("scale")
                    scale_pcs(scale)
                    c["tune"] = {"strength": pct, **({"scale": scale} if scale else {}), **({"skip": cur["skip"]} if cur.get("skip") else {})}
            elif sub == "tuneskip":
                if not c.get("tune"):
                    raise EditError("這個片段沒有開修音（先 `clip tune`）")
                notes = {q["n"]: q for q in ac.clip_notes(c, pdir, int(rec["project"]["sample_rate"]))}
                q = notes.get(int(self._f(a[2], "音序號")))
                if q is None:
                    raise EditError(f"沒有第 {a[2]} 個音（先 `clip notes {tr['id']} {c['id']}` 查看）")
                keep = [s for s in c["tune"].get("skip") or [] if not is_skipped(q, [s])]
                want = a[3].lower() == "on" if len(a) == 4 else not q["skip"]
                c["tune"]["skip"] = keep + ([[round(q["t0"], 3), round(q["t1"], 3)]] if want else [])
                if not c["tune"]["skip"]:
                    c["tune"].pop("skip")
            elif sub == "pitch":
                ac.set_clip_pitch(c, self._f(a[2], "半音"))
            elif sub == "stretch":
                if a[2].lower() == "to" and len(a) == 4:
                    ac.set_clip_stretch(c, float(c.get("stretch", 1.0)) * self._f(a[3].lower().rstrip("s"), "長度") / float(c["length_s"]))
                elif len(a) == 3:
                    ac.set_clip_stretch(c, self._f(a[2], "倍率"))
                else:
                    raise EditSyntaxError(usage[sub])
            elif sub == "gain":
                ac.set_clip_gain(c, self._f(a[2], "dB"))
            elif sub == "fade":
                ac.set_clip_fade(c, a[2].lower(), self._f(a[3], "秒"))
            else:  # del
                clips.remove(c)
            return f"clip {sub}：`{tr['id']}` 片段 {c['id']}", {"track": tr["id"], "clip": c["id"]}

        res = self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]
        return res
