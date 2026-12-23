"""Eunomos 指令臺執行器（單一真相來源：recipe.json）。

每個 set / auto 指令皆會先驗證並原子寫入記憶體中的 recipe，並記錄於 history；
undo 會還原前一個快照並移除對應歷史，確保從初始 recipe 重播 history 可 100% 重現目前 recipe。
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eunomos import speak
from eunomos.ai.idea import LanguageModelError
from eunomos.ai.runtime import ModelError
from eunomos.assets.licenses import LicenseRegistry
from .audio_commands import AudioCommandsMixin
from .flow_commands import FlowCommandsMixin
from .mix_commands import MixCommandsMixin
from .pattern_commands import PatternCommandsMixin
from .project_commands import ProjectCommandsMixin
from .record_commands import RecordCommandsMixin
from .retouch_commands import RetouchCommandsMixin
from .song_commands import SongCommandsMixin
from .tool_commands import ToolCommandsMixin
from eunomos.engine import audio_clips as ac
from eunomos.engine.midi_edit import EditError
from eunomos.engine.master import apply_linear_gain_master
from eunomos.engine.measure import check_dropouts, ebur128, measure_sections
from eunomos.engine.midi_io import load_midi
from eunomos.engine.mixer import mix_stems, track_loudness
from eunomos.engine.pipeline import out_of_range, read_audio, render_stems_cached
from eunomos.engine.plugin_host import FakePluginHost, PedalboardPluginHost, PluginHost
from eunomos.engine.sound_check import sound_problems
from eunomos.files import NO_WINDOW, safe_name
from eunomos.recipe.validator import validate_recipe_v1

from .edit_commands import EDIT_VERBS, EditCommandsMixin
from .parser import CommandSyntaxError, ParsedCommand, parse_script, quote
from .tracks import USER_AUDIO, new_track
from .versioning import allocate_next_version_dir, latest_save, network_path


class ConsoleExecutionError(RuntimeError):
    """指令執行階段錯誤（缺檔、找不到軌道、音域超出、還沒有打開專案等）。"""


@dataclass
class CommandResult:
    op: str
    raw: str
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


class ConsoleSession(EditCommandsMixin, MixCommandsMixin, AudioCommandsMixin, ProjectCommandsMixin, PatternCommandsMixin,
                     RecordCommandsMixin, FlowCommandsMixin, SongCommandsMixin, RetouchCommandsMixin, ToolCommandsMixin):
    """維護單一專案工作階段（recipe、歷史、分軌快取與版本資料夾）。"""

    def __init__(
        self,
        workspace_dir: str | Path,
        host_kind: str = "fake",
        licenses_path: str | Path | None = None,
        presets_dir: str | Path | None = None,
        projects_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        ffmpeg: str = "ffmpeg",
        vst3_instruments: dict[str, str] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.workspace_dir / "stems_cache"
        self.work_dir = self.workspace_dir / "work"
        self.projects_dir = Path(projects_dir) if projects_dir else self.workspace_dir / "projects"
        self._output_dir = Path(output_dir) if output_dir else None
        self.renders_dir = self._output_dir or self.workspace_dir / "renders"

        self.host_kind = host_kind
        self.registry = LicenseRegistry.from_file(licenses_path)
        self.presets_dir = Path(presets_dir) if presets_dir else None
        self.ffmpeg = ffmpeg
        self.vst3_instruments: dict[str, str] = dict(vst3_instruments or {})

        self.recipe: dict[str, Any] | None = None
        self.initial_recipe: dict[str, Any] | None = None
        self.recipe_path: Path | None = None
        self.midi_path: Path | None = None

        self._undo_stack: list[tuple[dict[str, Any], str]] = []
        self._init_edit_state()
        self._init_song_state()
        self._init_flow()
        self._history: list[str] = []
        self._stem_state: dict[str, Any] | None = None
        self._stem_lufs_cache: dict[str, tuple[str, float, float]] = {}
        self._stem_balance_cache: dict[str, tuple[str, float, float | None]] = {}
        self._stem_eq_cache: dict[str, tuple[str, np.ndarray]] = {}
        self._last_version_dir: Path | None = None
        self._last_mix_result: dict[str, Any] | None = None
        self.progress_cb: Any | None = None
        self.stage_progress_cb: Any | None = None
        self.cancel_event: Any | None = None
        self._silent_preset_names: list[str] = []
        self._silent_once_preset_names: list[str] = []
        self._reverb_host: PluginHost = (
            FakePluginHost()
            if host_kind == "fake"
            else PedalboardPluginHost()
        )

    def set_folders(self, projects_dir: str | Path | None, output_dir: str | Path | None) -> None:
        """換掉專案與輸出資料夾，馬上生效。"""
        if projects_dir:
            self.projects_dir = Path(projects_dir)
        if output_dir:
            self._output_dir = self.renders_dir = Path(output_dir)

    def set_workspace_dir(self, new_workspace_dir: str | Path) -> Path:
        """切換工作區目錄並同步更新快取／工作／渲染路徑（立即生效，不需重啟）。"""
        new_ws = Path(new_workspace_dir)
        new_ws.mkdir(parents=True, exist_ok=True)
        changed = new_ws.resolve() != self.workspace_dir.resolve()
        self.workspace_dir = new_ws
        self.cache_dir = self.workspace_dir / "stems_cache"
        self.work_dir = self.workspace_dir / "work"
        self.renders_dir = self._output_dir or self.workspace_dir / "renders"
        if changed:
            self._stem_state = None
            self._stem_lufs_cache.clear()
            self._stem_balance_cache.clear()
            self._stem_eq_cache.clear()
            self._last_mix_result = None
        return self.workspace_dir

    def _cmd_theme(self, cmd: ParsedCommand) -> CommandResult:
        sub = cmd.args[0].lower()
        data: dict[str, Any] = {"action": sub}
        if sub in ("light", "dark", "system"):
            from eunomos.assets.ui_settings import save_theme_mode

            data["mode"] = save_theme_mode(sub)
            message = f"介面主題已切換為 {sub}（已記住選擇）"
        else:
            message = f"已觸發介面主題重載（theme {sub}）"
        return CommandResult(op="theme", raw=cmd.raw, ok=True, message=message, data=data)

    @property
    def undo_entries(self) -> list[str]:
        """復原堆疊中每一步的指令原文（由舊到新）。"""
        return [raw for _recipe, raw in self._undo_stack]

    @property
    def has_stems(self) -> bool:
        """目前的分軌還有效，可以直接播放。"""
        return self._stem_state is not None

    @property
    def redo_entries(self) -> list[str]:
        """可重做的指令原文（第一個＝下一個 `redo` 會套用的）。"""
        return [raw for _r, raw, _m in reversed(self._redo_stack)]

    @property
    def history(self) -> list[str]:
        return list(self._history)

    def _require_loaded(self) -> dict[str, Any]:
        if self.recipe is None:
            raise ConsoleExecutionError("還沒有打開任何專案，請先執行 `load <recipe.json 或專案目錄>`")
        return self.recipe

    def _find_track(self, recipe: dict[str, Any], track_id: str) -> dict[str, Any]:
        for tr in recipe["tracks"]:
            if tr["id"] == track_id:
                return tr
        known = ", ".join(t["id"] for t in recipe["tracks"])
        raise ConsoleExecutionError(f"找不到軌道 `{track_id}`（目前軌道：{known}）")

    def execute_script(self, script: str) -> list[CommandResult]:
        """解析並依序執行多行指令。"""
        cmds = parse_script(script)
        results: list[CommandResult] = []
        for cmd in cmds:
            r = self.execute_command(cmd)
            results += [*r.data.pop("then", []), r]
        return results

    def execute_command(self, cmd: ParsedCommand) -> CommandResult:
        handler = getattr(self, f"_cmd_{cmd.op}", None)
        if handler is None:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, f"未實作指令 `{cmd.op}`")
        if not speak.english():
            return handler(cmd)
        result = handler(self._heard(cmd))
        self._explained(result)
        return result

    # ---------- 用英文 ----------
    def _heard(self, cmd: ParsedCommand) -> ParsedCommand:
        """使用者用英文說的話，先變成中文，後面每一步照原本的方式聽。"""
        a = list(cmd.args)
        verb = a[0].lower() if a else ""
        at = -1
        if cmd.op == "ai":
            at = 0
        elif cmd.op == "song" and verb in ("start", "talk", "say", "mine", "new"):
            at = 1
        elif cmd.op == "song" and verb == "page" and len(a) > 1:
            a[1], at = speak.back(a[1]), 2
        elif cmd.op == "song" and verb == "ask":
            at = 4 if len(a) > 2 and a[2].lower() == "ids" else 3
        elif cmd.op == "hum" and verb in ("tune", "song", "mine"):
            at = 1
        elif cmd.op == "tone" and len(a) > 1:
            a[1] = speak.back(a[1])
        said = " ".join(a[at:]) if 0 <= at < len(a) else ""
        if re.search(r"[A-Za-z]{2}", said):
            a[at:] = [speak.hear(self.runtime.language(), said)]
        return replace(cmd, args=tuple(a))

    def _explained(self, r: CommandResult) -> None:
        """模型用中文想出來的字：問題、歌名、段落名，也要有英文。"""
        if r.op not in ("song", "ai", "hum"):
            return
        d = r.data or {}
        plan = self.song
        texts = [r.message, str(d.get("ask") or ""), str(d.get("say") or ""), *([plan.title, *(s.name for s in plan.sections)] if plan else [])]
        for x in d.get("ideas") or []:
            texts += [str(v) for v in x.values() if isinstance(v, str)] if isinstance(x, dict) else []
        self._in_english(texts)

    def _in_english(self, texts: list[str]) -> None:
        if speak.english() and any(speak.unknown(t) for t in texts):
            try:
                speak.explain(self.runtime.language(), texts)
            except (ModelError, LanguageModelError):  # 翻不出來就先看中文，歌還是做好了
                pass

    # ---------- load ----------
    def _cmd_load(self, cmd: ParsedCommand) -> CommandResult:
        target = Path(cmd.args[0])
        kept = ""
        if self.recipe is not None and self.unsaved and target.exists():  # 換專案之前先把手上這個存好
            kept = str(self.recipe["project"]["name"])
            self._cmd_save(ParsedCommand(cmd.line_no, "save", "save", ()))
        if target.is_dir():
            # 開資料夾＝接著上次存的地方；最初的 recipe.json 一直保留，要回到最初可以直接指定它
            rpath = latest_save(target)
            mpath = target / "arrangement.mid"
        else:
            rpath = target
            mpath = Path(cmd.args[1]) if len(cmd.args) >= 2 else target.parent / "arrangement.mid"

        if not rpath.is_file():
            raise ConsoleExecutionError(f"找不到配方檔：{rpath}")
        raw_recipe = json.loads(rpath.read_text(encoding="utf-8"))
        validate_recipe_v1(raw_recipe)
        if net := network_path(raw_recipe):
            raise ConsoleExecutionError(f"這個專案指向網路上的檔案（{net}），為了安全沒有打開")

        # 若 recipe 指向編輯後的 MIDI（arrangement_edit_N.mid）且未明確指定 MIDI，優先用它
        if len(cmd.args) < 2:
            edit_cand = rpath.parent / str(raw_recipe["midi"]["filename"])
            if re.fullmatch(r"arrangement_edit_\d+\.mid", edit_cand.name) and edit_cand.is_file():
                mpath = edit_cand

        # 若未直接給 MIDI，嘗試依 recipe.midi.filename 尋找同目錄
        if not mpath.is_file():
            cand = rpath.parent / raw_recipe["midi"]["filename"]
            if cand.is_file():
                mpath = cand
            elif len(cmd.args) >= 2:
                raise ConsoleExecutionError(f"找不到 MIDI 檔：{cmd.args[1]}")
            else:
                raise ConsoleExecutionError(
                    f"找不到 MIDI 檔（已檢查 {mpath} 與 {cand}）；請提供 MIDI 路徑或放置於同目錄"
                )

        self.recipe = copy.deepcopy(raw_recipe)
        self.initial_recipe = copy.deepcopy(raw_recipe)
        self.recipe_path = rpath
        self.midi_path = mpath
        self._undo_stack.clear()
        self._history.clear()
        self._reset_edit_state()
        self._mark_saved()
        self._orig_midi_path = mpath
        self._stem_state = None
        self._stem_lufs_cache.clear()
        self._stem_balance_cache.clear()
        self._stem_eq_cache.clear()
        self._last_mix_result = None

        return CommandResult(
            op="load",
            raw=cmd.raw,
            ok=True,
            message=f"已打開專案 `{self.recipe['project']['name']}`（{len(self.recipe['tracks'])} 軌，MIDI：{mpath.name}）" + (f"。「{kept}」已經先存好" if kept else ""),
            data={"recipe_path": str(rpath), "midi_path": str(mpath)},
        )

    # ---------- set ----------
    def _cmd_set(self, cmd: ParsedCommand) -> CommandResult:
        recipe = self._require_loaded()
        candidate = copy.deepcopy(recipe)
        kind = cmd.args[0].lower()

        try:
            if kind in ("extra_db", "gain"):
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, f"set {kind} 需要 <track_id> <dB>")
                tr = self._find_track(candidate, cmd.args[1])
                tr["mix"]["extra_db"] = float(cmd.args[2])
            elif kind == "group":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set group 需要 <group_name> <dB>")
                candidate["mix"]["group_gains_db"][cmd.args[1]] = float(cmd.args[2])
            elif kind == "wet":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set wet 需要 <track_id> <0.0..1.0>")
                tr = self._find_track(candidate, cmd.args[1])
                val = float(cmd.args[2])
                tr["mix"]["wet"] = val
            elif kind == "pan":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set pan 需要 <track_id> <-1..1、center 或 auto>")
                tr = self._find_track(candidate, cmd.args[1])
                if cmd.args[2].lower() == "auto":  # 還給自動混音決定
                    tr["mix"].pop("pan_set", None)
                else:
                    tr["mix"]["pan"] = "center" if cmd.args[2].lower() == "center" else float(cmd.args[2])
                    tr["mix"]["pan_set"] = True
            elif kind == "pan_after_center":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set pan_after_center 需要 <track_id> <-1..1>")
                tr = self._find_track(candidate, cmd.args[1])
                tr["mix"]["pan_after_center"] = float(cmd.args[2])
            elif kind == "eq":
                tr = self._find_track(candidate, cmd.args[1])
                if len(cmd.args) == 3 and cmd.args[2].lower() == "clear":
                    tr["mix"]["eq"] = []
                elif len(cmd.args) == 6:
                    tr["mix"]["eq"] = [
                        {
                            "type": cmd.args[2].lower(),
                            "freq_hz": float(cmd.args[3]),
                            "gain_db": float(cmd.args[4]),
                            "q": float(cmd.args[5]),
                        }
                    ]
                else:
                    raise CommandSyntaxError(
                        cmd.line_no,
                        cmd.raw,
                        "set eq 格式：`set eq <track> clear` 或 `set eq <track> <peak|low_shelf|high_shelf> <freq> <gain_db> <q>`",
                    )
            elif kind == "master":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set master 需要 <mode|tp_target|tp_ceiling|target_lufs> <value>")
                sub = cmd.args[1].lower()
                if sub == "mode":
                    candidate["master"]["mode"] = cmd.args[2].lower()
                elif sub == "tp_target":
                    candidate["master"]["tp_target_dbtp"] = float(cmd.args[2])
                elif sub == "tp_ceiling":
                    candidate["master"]["tp_ceiling_dbtp"] = float(cmd.args[2])
                elif sub == "target_lufs":
                    if cmd.args[2].lower() in ("off", "none"):
                        candidate["master"].pop("target_lufs", None)
                    else:
                        candidate["master"]["target_lufs"] = float(cmd.args[2])
                else:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, f"不支援的 master 欄位：`{sub}`")
            elif kind == "reverb":
                if len(cmd.args) != 3:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, "set reverb 需要 <rt60|predelay|lowcut|highcut> <value>")
                sub = cmd.args[1].lower()
                mapping = {
                    "rt60": "rt60_s",
                    "predelay": "predelay_ms",
                    "lowcut": "lowcut_hz",
                    "highcut": "highcut_hz",
                }
                if sub not in mapping:
                    raise CommandSyntaxError(cmd.line_no, cmd.raw, f"不支援的 reverb 欄位：`{sub}`")
                candidate["reverb"][mapping[sub]] = float(cmd.args[2])
            else:
                raise CommandSyntaxError(cmd.line_no, cmd.raw, f"不支援的 set 項目：`{kind}`")
        except ValueError as exc:
            if isinstance(exc, CommandSyntaxError):
                raise
            raise CommandSyntaxError(cmd.line_no, cmd.raw, f"數值格式錯誤：{exc}") from exc

        validate_recipe_v1(candidate)
        self._push_undo(recipe, cmd.raw)
        self.recipe = candidate
        self._history.append(cmd.raw)
        return CommandResult(op="set", raw=cmd.raw, ok=True, message=f"已套用 `{cmd.raw}`")

    # ---------- auto ----------
    def _cmd_auto(self, cmd: ParsedCommand) -> CommandResult:
        recipe = self._require_loaded()
        candidate = copy.deepcopy(recipe)
        sub = cmd.args[0].lower()
        if sub in ("pt", "ptdel", "lane"):  # U3 車道
            return self._cmd_auto_lane(cmd)

        if sub == "clear":
            candidate["automation"] = []
        elif sub == "remove":
            if len(cmd.args) != 2:
                raise CommandSyntaxError(cmd.line_no, cmd.raw, "auto remove 需要 <auto_id>")
            aid = cmd.args[1]
            before = len(candidate["automation"])
            candidate["automation"] = [b for b in candidate["automation"] if b.get("id") != aid]
            if len(candidate["automation"]) == before:
                raise ConsoleExecutionError(f"找不到自動化區塊：`{aid}`")
        elif sub == "add":
            if len(cmd.args) < 9:
                raise CommandSyntaxError(
                    cmd.line_no,
                    cmd.raw,
                    "auto add 格式：`auto add <id> <a0> <a1> <b0> <b1> gain <track> <db> [shelf <track> <freq> <db> [q]]`",
                )
            try:
                aid = cmd.args[1]
                win = [float(cmd.args[2]), float(cmd.args[3]), float(cmd.args[4]), float(cmd.args[5])]
                idx = 6
                gain_db: dict[str, float] = {}
                low_shelf: dict[str, dict[str, float]] = {}
                while idx < len(cmd.args):
                    kw = cmd.args[idx].lower()
                    if kw == "gain":
                        gain_db[cmd.args[idx + 1]] = float(cmd.args[idx + 2])
                        idx += 3
                    elif kw == "shelf":
                        tr_name = cmd.args[idx + 1]
                        freq = float(cmd.args[idx + 2])
                        gdb = float(cmd.args[idx + 3])
                        q = 0.707
                        idx += 4
                        if idx < len(cmd.args) and cmd.args[idx].lower() not in ("gain", "shelf"):
                            q = float(cmd.args[idx])
                            idx += 1
                        low_shelf[tr_name] = {"freq_hz": freq, "gain_db": gdb, "q": q}
                    else:
                        raise CommandSyntaxError(cmd.line_no, cmd.raw, f"auto add 無法識別的關鍵字：`{kw}`")
            except (IndexError, ValueError) as exc:
                if isinstance(exc, CommandSyntaxError):
                    raise
                raise CommandSyntaxError(cmd.line_no, cmd.raw, f"auto add 參數錯誤：{exc}") from exc

            candidate["automation"] = [b for b in candidate["automation"] if b.get("id") != aid]
            candidate["automation"].append(
                {
                    "id": aid,
                    "window_s": win,
                    "curve": "raised_cosine",
                    "gain_db": gain_db,
                    "low_shelf": low_shelf,
                }
            )
        else:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, f"不支援的 auto 子指令：`{sub}`（支援 add / remove / clear）")

        validate_recipe_v1(candidate)
        self._push_undo(recipe, cmd.raw)
        self.recipe = candidate
        self._history.append(cmd.raw)
        return CommandResult(op="auto", raw=cmd.raw, ok=True, message=f"已套用 `{cmd.raw}`")

    # ---------- undo / history / status ----------
    def _cmd_undo(self, cmd: ParsedCommand) -> CommandResult:
        self._require_loaded()
        if not self._undo_stack:
            raise ConsoleExecutionError("沒有可復原的指令歷史")
        prev_recipe, undone_raw = self._undo_stack.pop()
        prev_model = self._undo_models.pop() if self._undo_models else None
        self._edits += 1
        self._redo_stack.append((self.recipe, undone_raw, self._edit_model))
        self.recipe = prev_recipe
        if self._history:
            self._history.pop()
        is_edit = (undone_raw.split(None, 1) or [""])[0].lower() in EDIT_VERBS
        if prev_model is not None and prev_model is not self._edit_model:
            self._edit_model = prev_model
            self._invalidate_stems()
        self._sync_audio_stems()
        if is_edit:
            self._fire_edit_changed("undo", undone_raw)
        return CommandResult(op="undo", raw=cmd.raw, ok=True, message=f"已復原 `{undone_raw}`")

    def _cmd_redo(self, cmd: ParsedCommand) -> CommandResult:
        self._require_loaded()
        if not self._redo_stack:
            raise ConsoleExecutionError("沒有可重做的指令")
        recipe, raw, model = self._redo_stack.pop()
        self._undo_stack.append((copy.deepcopy(self.recipe), raw))
        self._undo_models.append(self._edit_model)
        self._edits += 1
        self.recipe = recipe
        self._history.append(raw)
        if model is not None and model is not self._edit_model:
            self._edit_model = model
            self._invalidate_stems()
        self._sync_audio_stems()
        if (raw.split(None, 1) or [""])[0].lower() in EDIT_VERBS:
            self._fire_edit_changed("redo", raw)
        return CommandResult(op="redo", raw=cmd.raw, ok=True, message=f"已重做 `{raw}`")

    def _cmd_history(self, cmd: ParsedCommand) -> CommandResult:
        self._require_loaded()
        return CommandResult(
            op="history",
            raw=cmd.raw,
            ok=True,
            message="\n".join(self._history) if self._history else "（無指令歷史）",
            data={"history": list(self._history)},
        )

    def _cmd_status(self, cmd: ParsedCommand) -> CommandResult:
        if self.recipe is None:
            return CommandResult(op="status", raw=cmd.raw, ok=True, message="還沒有打開專案", data={"loaded": False})
        lic_violations = self.registry.check_recipe(self.recipe)
        info = {
            "loaded": True,
            "project": self.recipe["project"]["name"],
            "tracks": len(self.recipe["tracks"]),
            "history_len": len(self._history),
            "edit_dirty": self.edit_dirty,
            "stems_ready": self._stem_state is not None,
            "last_version_dir": str(self._last_version_dir) if self._last_version_dir else None,
            "license_ok_for_master": len(lic_violations) == 0,
            "license_warnings": [v.format() for v in lic_violations],
        }
        return CommandResult(
            op="status",
            raw=cmd.raw,
            ok=True,
            message=json.dumps(info, ensure_ascii=False),
            data=info,
        )

    # ---------- check ----------
    def _cmd_check(self, cmd: ParsedCommand) -> CommandResult:
        recipe = self._require_loaded()
        self._flush_edit_midi()
        assert self.midi_path is not None
        lic_violations = self.registry.check_recipe(recipe)

        midi_tracks, _, _ = load_midi(self.midi_path)
        range_warnings = out_of_range(recipe, midi_tracks)

        dropout_report = None
        if self._stem_state is not None:
            dropout_report = check_dropouts(
                self._stem_state["substem_notes"],
                self._stem_state["substem_paths"],
                sr=self._stem_state["sample_rate"],
            )

        missing_instruments: list[str] = []
        if self.host_kind != "fake":
            from eunomos.assets.config import resolve_vst3_plugin

            for tr in recipe["tracks"]:
                if tr.get("instrument_type") == "vst3":
                    ref = str((tr.get("vst3") or {}).get("plugin") or "")
                    if resolve_vst3_plugin(ref, self.vst3_instruments) is None:
                        missing_instruments.append(f"{tr['id']}：找不到 VST3 樂器「{ref}」")

        ok = len(lic_violations) == 0 and len(range_warnings) == 0 and not missing_instruments and (
            dropout_report is None or dropout_report["dropout_count"] == 0
        )
        data = {
            "missing_instruments": missing_instruments,
            "license_violations": [v.format() for v in lic_violations],
            "range_warnings": range_warnings,
            "dropout_report": dropout_report,
        }
        return CommandResult(
            op="check",
            raw=cmd.raw,
            ok=ok,
            message=(
                f"檢查完成：授權違規 {len(lic_violations)} 筆、音域警告 {len(range_warnings)} 筆"
                + (f"、缺少樂器 {len(missing_instruments)} 個" if missing_instruments else "")
                + (
                    f"、掉音 {dropout_report['dropout_count']} 個"
                    if dropout_report is not None
                    else "（尚未渲染分軌，略過掉音掃描）"
                )
            ),
            data=data,
        )

    # ---------- run / remix / export ----------
    def _report_stage_progress(self, stage: str, cur: int, total: int, message: str) -> None:
        if self.stage_progress_cb is not None:
            self.stage_progress_cb(stage, int(cur), int(total), message)
        elif stage == "stems" and self.progress_cb is not None:
            self.progress_cb(int(cur), int(total), message)

    def _ensure_stems(self) -> dict[str, Any]:
        recipe = self._require_loaded()
        rev = self._note_rev  # 演奏的途中使用者可能還在改音符
        self._flush_edit_midi()  # 編輯過的 MIDI 先寫成 arrangement_edit_<N>.mid
        recipe = self._require_loaded()
        assert self.midi_path is not None

        def _stem_cb(cur: int, total: int, message: str) -> None:
            self._report_stage_progress("stems", cur, total, message)

        state = render_stems_cached(
            recipe=recipe,
            midi_path=self.midi_path,
            cache_dir=self.cache_dir,
            work_dir=self.work_dir,
            presets_dir=self.presets_dir,
            host_kind=self.host_kind,
            max_retries=2 if self.host_kind == "fake" else 4,
            verify_stems=True,
            verify_retries=2,
            silent_preset_names=self._silent_preset_names or None,
            silent_once_preset_names=self._silent_once_preset_names or None,
            progress_cb=_stem_cb if (self.stage_progress_cb is not None or self.progress_cb is not None) else None,
            cancel_event=self.cancel_event,
            vst3_instruments=self.vst3_instruments,
            project_dir=self._project_dir(),
        )
        failed = [r for r in state.get("worker_results", []) if not r.ok]
        if failed:
            self._stem_state = None
            details = "\n".join(f"  - {r.stem_name}：{r.error or '渲染失敗'}" for r in failed)
            raise ConsoleExecutionError(f"分軌渲染或靜音／掉音驗證失敗（已自動重試仍未通過），已中止本次混音：\n{details}")
        self._stem_state, self._stem_rev = state, rev
        self._sync_audio_stems()  # U4：音訊軌不經 MIDI 渲染，片段直接擺進分軌
        return self._stem_state

    def _run_mix_into_new_version(
        self,
        stems_state: dict[str, Any],
        mode_tag: str,
        write_wav: bool = True,
        mp3_bitrate: str | None = None,
        run_ffmpeg_ebur128: bool = False,
        write_flac: bool = False,
        keep_audio: bool = False,
    ) -> dict[str, Any]:
        recipe = self._require_loaded()
        t0 = time.perf_counter()
        vdir = self._next_version_dir()

        sr = int(recipe["project"]["sample_rate"])
        stems = stems_state["stems"]
        n_samples = stems_state["n_samples"]

        self._report_stage_progress("mix", 1, 4, "正在混合分軌並套用殘響與自動化…")
        mix, mix_log = mix_stems(
            stems,
            recipe,
            self._reverb_host,
            sr,
            n_samples,
            stem_lufs_cache=self._stem_lufs_cache,
            stem_balance_cache=self._stem_balance_cache,
            stem_eq_cache=self._stem_eq_cache,
            fx_ctx=self._fx_context(),
        )
        self._report_stage_progress("mix", 2, 4, "正在進行母帶處理與輸出檔案…")
        mcfg = recipe["master"]
        mmode = mcfg.get("mode", "linear_gain")
        if mmode == "linear_gain":
            mastered, master_info = apply_linear_gain_master(
                mix,
                sr=sr,
                tp_target_dbtp=float(mcfg["tp_target_dbtp"]),
                tp_ceiling_dbtp=float(mcfg["tp_ceiling_dbtp"]),
                tail_trim_threshold_db=float(mcfg["tail_trim_threshold_db"]),
                tail_pad_s=float(mcfg["tail_pad_s"]),
                tail_fade_out_s=float(mcfg["tail_fade_out_s"]),
            )
        else:
            from eunomos.engine.tp_limiter import apply_tp_ceiling_mode

            mastered, master_info = apply_tp_ceiling_mode(
                mix,
                sr=sr,
                ceiling_dbtp=float(mcfg["tp_ceiling_dbtp"]),
                tail_trim_threshold_db=float(mcfg["tail_trim_threshold_db"]),
                tail_pad_s=float(mcfg["tail_pad_s"]),
                tail_fade_out_s=float(mcfg["tail_fade_out_s"]),
                target_lufs=mcfg.get("target_lufs"),
            )

        name = safe_name(recipe["project"]["name"])
        wav_path: Path | None = None
        mp3_path: Path | None = None
        if write_wav:
            wav_path = vdir / f"{name}_{speak.tr('母帶')}.wav"
            sf.write(str(wav_path), mastered.T, sr, subtype=mcfg["exports"].get("wav_subtype", "PCM_24"))
            if run_ffmpeg_ebur128 and shutil.which(str(self.ffmpeg)):  # 只是再量一次，沒有 FFmpeg 也能輸出 WAV
                master_info["wav_ebur128"] = ebur128(wav_path, ffmpeg=self.ffmpeg)

        flac_path: Path | None = None
        if write_flac:
            flac_path = vdir / f"{name}_{speak.tr('母帶')}.flac"
            sf.write(str(flac_path), mastered.T, sr, subtype="PCM_24")

        if mp3_bitrate is not None:
            src_wav = wav_path
            tmp_wav = None
            if src_wav is None:
                tmp_wav = vdir / "_tmp_review.wav"
                sf.write(str(tmp_wav), mastered.T, sr, subtype="PCM_24")
                src_wav = tmp_wav
            suffix = speak.tr("試聽" if mp3_bitrate == "160k" else "母帶試聽")
            mp3_path = vdir / f"{name}_{suffix}.mp3"
            subprocess.run(
                [
                    str(self.ffmpeg),
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src_wav),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    mp3_bitrate,
                    "-ar",
                    str(sr),
                    str(mp3_path),
                ],
                check=True,
                **NO_WINDOW,
            )
            if tmp_wav is not None:
                tmp_wav.unlink(missing_ok=True)
            if run_ffmpeg_ebur128:
                master_info["mp3_ebur128"] = ebur128(mp3_path, ffmpeg=self.ffmpeg)

        self._report_stage_progress("mix", 3, 4, "正在量測段落響度與產生報告…")
        sec_report = None
        tmap = stems_state.get("tempo_map")
        if tmap is not None and recipe.get("sections"):
            max_bar = max(int(s["bar_end"]) for s in recipe["sections"])
            bt = tmap.bar_times(max_bar)
            sec_report = measure_sections(mastered, sr, bt, recipe["sections"])

        # 量測和當時的設定放在「細節」裡，外面只留聲音檔
        notes = vdir / speak.tr("細節")
        notes.mkdir(exist_ok=True)
        (notes / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
        render_log = {
            "mode_tag": mode_tag,
            "midi": self.midi_path.name if self.midi_path else None,
            "midi_sha1": stems_state.get("midi_sha1"),
            "mix": mix_log,
            "master": master_info,
        }
        (notes / "render_log.json").write_text(json.dumps(render_log, ensure_ascii=False, indent=2), encoding="utf-8")
        measure_summary = {
            "dur_s": master_info["dur_s"],
            "master": master_info,
            "tracks": track_loudness(mix_log["stems"]),
            "sections_summary": sec_report,
        }
        (notes / "measure_summary.json").write_text(
            json.dumps(measure_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        elapsed = time.perf_counter() - t0
        self._last_version_dir = vdir
        self._last_mix_result = {
            "version_dir": vdir,
            "wav_path": wav_path,
            "mp3_path": mp3_path,
            "flac_path": flac_path,
            "elapsed_s": round(elapsed, 3),
            "master_info": master_info,
            "sections_report": sec_report,
            "tracks": measure_summary["tracks"],
        }
        self._report_stage_progress("mix", 4, 4, "混音與母帶完成")
        return {**self._last_mix_result, "audio": mastered} if keep_audio else self._last_mix_result

    def _cmd_run(self, cmd: ParsedCommand) -> CommandResult:
        try:
            self.autosave("before_run")
        except OSError:
            pass  # 自動存檔失敗不應擋住渲染
        stems_state = self._ensure_stems()
        res = self._run_mix_into_new_version(
            stems_state,
            mode_tag="run",
            write_wav=True,
            mp3_bitrate=None,
            run_ffmpeg_ebur128=False,
        )
        problems = [f"「{r.stem_name}」沒有聲音（{r.error[-120:]}）" for r in stems_state["failed_stems"]] + [
            f"「{t['id']}」的錄音檔不見了：{t['audio_path']}" for t in self._require_loaded()["tracks"]
            if t.get("audio_path") and not Path(t["audio_path"]).is_file()
        ] + sound_problems(res["master_info"], res["sections_report"], res["tracks"])
        return CommandResult(
            op="run",
            raw=cmd.raw,
            ok=True,
            message=f"做好了，存成 `{res['version_dir'].name}`。" + ("聲音要注意：" + "；".join(problems) if problems else "聲音量過了，沒有問題"),
            data={
                "version_dir": str(res["version_dir"]),
                "sound_problems": problems,
                "elapsed_s": res["elapsed_s"],
                "rendered_count": stems_state["rendered_count"],
                "cache_hits": stems_state["cache_hits"],
            },
        )

    def _cmd_render(self, cmd: ParsedCommand) -> CommandResult:
        """只把改過的軌重新演奏一遍給播放用，不混音、不存檔。"""
        self._require_loaded()
        state = self._ensure_stems()
        return CommandResult(op="render", raw=cmd.raw, ok=True, message=f"重新演奏了 {state['rendered_count']} 軌，可以播放",
                             data={"rendered_count": state["rendered_count"]})

    def _cmd_remix(self, cmd: ParsedCommand) -> CommandResult:
        self._require_loaded()
        stems_state = self._stem_state if self._stem_state is not None else self._ensure_stems()
        res = self._run_mix_into_new_version(
            stems_state,
            mode_tag="remix",
            write_wav=True,
            mp3_bitrate=None,
            run_ffmpeg_ebur128=False,
        )
        return CommandResult(
            op="remix",
            raw=cmd.raw,
            ok=True,
            message=f"已完成快速重混並建立 `{res['version_dir'].name}`（耗時 {res['elapsed_s']:.2f}s）",
            data={
                "version_dir": str(res["version_dir"]),
                "elapsed_s": res["elapsed_s"],
            },
        )

    def _next_version_dir(self) -> Path:
        """每首歌的輸出放在自己的資料夾，版本接著編號，不蓋掉舊的。"""
        return allocate_next_version_dir(self.renders_dir / safe_name(self._require_loaded()["project"]["name"]), prefix="Mix_")

    def _cmd_export(self, cmd: ParsedCommand) -> CommandResult:
        recipe = self._require_loaded()
        sub = cmd.args[0].lower()
        if sub == "midi":
            return self._export_midi(cmd)
        stems_state = self._stem_state if self._stem_state is not None else self._ensure_stems()
        if sub == "stems":
            return self._export_stems(cmd, stems_state)
        if sub in ("wav", "mp3") or len(cmd.args) > 1:
            return self._export_format(cmd, stems_state)

        if sub == "flac":  # 24-bit FLAC 母帶；同樣先看授權
            note = self.registry.enforce_master_export(recipe)
            res = self._run_mix_into_new_version(
                stems_state, mode_tag="export_flac", write_wav=False, write_flac=True
            )
            return CommandResult(
                op="export", raw=cmd.raw, ok=True,
                message=f"24-bit FLAC 輸出好了：{res['flac_path']}{note}",
                data={"version_dir": str(res["version_dir"]), "flac_path": str(res["flac_path"])},
            )

        if sub == "master":
            note = self.registry.enforce_master_export(recipe)
            res = self._run_mix_into_new_version(
                stems_state,
                mode_tag="export_master",
                write_wav=True,
                mp3_bitrate=recipe["master"]["exports"].get("mp3_bitrate", "320k"),
                run_ffmpeg_ebur128=True,
            )
            return CommandResult(
                op="export",
                raw=cmd.raw,
                ok=True,
                message=f"24-bit WAV 和 320k MP3 輸出好了：{res['version_dir']}{note}",
                data={
                    "version_dir": str(res["version_dir"]),
                    "wav_path": str(res["wav_path"]),
                    "mp3_path": str(res["mp3_path"]),
                },
            )

        # export review：授權還沒登記的也能輸出來自己聽，但會附上提醒
        warnings = [v.format() for v in self.registry.check_recipe(recipe)]
        res = self._run_mix_into_new_version(
            stems_state,
            mode_tag="export_review",
            write_wav=False,
            mp3_bitrate="160k",
            run_ffmpeg_ebur128=True,
        )
        return CommandResult(
            op="export",
            raw=cmd.raw,
            ok=True,
            message=f"試聽用的 MP3 輸出好了：{res['mp3_path']}",
            data={
                "version_dir": str(res["version_dir"]),
                "mp3_path": str(res["mp3_path"]),
                "license_warnings": warnings,
            },
        )



    def _cmd_import_wav(self, cmd: ParsedCommand) -> CommandResult:
        tid = cmd.args[1] if len(cmd.args) >= 2 else None
        return self.import_wav_track(cmd.args[0], track_id=tid)

    def import_wav_track(self, wav_path: str | Path, track_id: str | None = None) -> CommandResult:
        """把錄音複製進專案，放在新的一軌，從頭開始播。"""
        wp = Path(wav_path)
        if not wp.is_file():
            raise ConsoleExecutionError(f"找不到音檔：{wp}")

        def run(_m: Any, rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            base = tid = "_".join((track_id or wp.stem).split()).lstrip("#") or "Audio_Track"
            used, n = {t["id"] for t in rec["tracks"]}, 2
            while tid in used:
                tid, n = f"{base}_{n}", n + 1
            try:
                length = ac.source_duration_s(wp)
            except Exception as exc:
                raise EditError(f"讀不了音檔 {wp.name}：{exc}") from exc
            clips: list[dict[str, Any]] = []
            c = ac.new_clip(clips, self._copy_into_project(wp), 0.0, length)
            rec["tracks"].append(new_track(tid, "other", "audio", USER_AUDIO, kind="audio", clips=clips))
            rec["mix"]["group_gains_db"].setdefault("other", 0.0)
            return f"已匯入錄音「{wp.name}」到 `{tid}`（{length:.1f} 秒）", {"track_id": tid, "clip": c["id"]}

        raw = f'import_wav "{wp}"' + (f" {quote(track_id)}" if track_id else "")
        try:
            res = self._edit_apply(ParsedCommand(0, raw, "audio", (str(wp),)), run, needs_model=False)
        except EditError as exc:
            raise ConsoleExecutionError(str(exc)) from exc
        res.op = "import_wav"
        return res


def replay_history(initial_recipe: dict[str, Any], history_lines: list[str], tmp_dir: Path) -> dict[str, Any]:
    """從初始 recipe 重播一串 set/auto 指令歷史，回傳最終 recipe（供 G2.3 驗證）。"""
    session = ConsoleSession(workspace_dir=tmp_dir, host_kind="fake")
    session.recipe = copy.deepcopy(initial_recipe)
    session.initial_recipe = copy.deepcopy(initial_recipe)
    if history_lines:
        session.execute_script("\n".join(history_lines))
    assert session.recipe is not None
    return copy.deepcopy(session.recipe)
