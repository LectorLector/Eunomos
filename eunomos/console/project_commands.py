"""U5：新專案範本（`new`）與分軌／MIDI 輸出（ConsoleSession 的 mixin）。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf

from eunomos.assets.config import get_resource_path
from eunomos.engine import drumkit
from eunomos.engine.fxchain import with_keys
from eunomos.engine.midi_edit import EditModel
from eunomos.engine.mixer import mix_stems
from eunomos.files import safe_name, write_text
from eunomos.recipe.validator import validate_recipe_v1

from .tracks import BUILT_IN_SOUNDS, USER_AUDIO, new_track
from .parser import CommandSyntaxError, ParsedCommand

_BAD_NAME = set('\\/:*?"<>|')


def templates_dir() -> Path:
    p = get_resource_path("eunomos/templates")
    return p if p.is_dir() else Path(__file__).resolve().parents[1] / "templates"


def list_templates() -> list[tuple[str, str]]:
    """(範本 id, 顯示名稱)。"""
    out = []
    for p in sorted(templates_dir().glob("*.json")):
        if p.stem != "base":
            out.append((p.stem, json.loads(p.read_text(encoding="utf-8"))["title"]))
    return out


class ProjectCommandsMixin:
    @staticmethod
    def _empty_recipe(name: str) -> dict[str, Any]:
        rec = json.loads((templates_dir() / "base.json").read_text(encoding="utf-8"))
        rec["project"].update(name=name, log_name=f"render_log_{name}.json")
        return rec

    def _create_project(self, folder: Path, rec: dict[str, Any], midi: EditModel, cmd: ParsedCommand) -> None:
        """寫出一個新專案並打開它。"""
        for t in rec["tracks"]:
            if t["instrument_type"] != "audio" and t["id"] not in midi.groups:
                midi.add_group(t["id"])
        validate_recipe_v1(rec)
        folder.mkdir(parents=True)
        midi.to_midi(folder / "arrangement.mid")
        write_text(folder / "recipe.json", json.dumps(rec, ensure_ascii=False, indent=2))
        self._cmd_load(ParsedCommand(cmd.line_no, cmd.raw, "load", (str(folder),)))

    def _build_project(self, name: str, template: str) -> tuple[dict[str, Any], list[str]]:
        d = templates_dir()
        tpl_path = d / f"{template}.json"
        if template == "base" or not tpl_path.is_file():
            raise self._exec_error(f"找不到範本 `{template}`（可用：{', '.join(t for t, _ in list_templates())}）")
        rec = self._empty_recipe(name)
        midi_tracks: list[str] = []
        for t in json.loads(tpl_path.read_text(encoding="utf-8"))["tracks"]:
            group = t.get("group", "other")
            if t["sound"] is None:
                tr = new_track(t["id"], group, "audio", USER_AUDIO, kind="audio", clips=[])
            else:
                midi_tracks.append(t["id"])
                if t["sound"] == "kit":  # 取樣器鼓組，可以用步進編輯
                    tr = new_track(t["id"], group, "sampler", USER_AUDIO, sampler={"pads": drumkit.kit_pads()})
                else:
                    tr = new_track(t["id"], group, "sound", BUILT_IN_SOUNDS, sound=t["sound"])
            tr["mix"].update(wet=t.get("wet", 0.2), pan=t.get("pan", 0.0))
            rec["tracks"].append(tr)
            rec["mix"]["group_gains_db"].setdefault(group, 0.0)
        return rec, midi_tracks

    # ───────────── new ─────────────
    def _cmd_new(self, cmd: ParsedCommand):
        from .executor import CommandResult

        if len(cmd.args) > 3:
            raise CommandSyntaxError(cmd.line_no, cmd.raw, "用法：new <名稱> [範本] [資料夾]")
        name = cmd.args[0].strip()
        template = cmd.args[1].lower() if len(cmd.args) > 1 else "classical"
        if not name or name in (".", "..") or _BAD_NAME & set(name):
            raise self._exec_error(f"專案名稱不可用：`{name}`")
        parent = Path(cmd.args[2]) if len(cmd.args) > 2 else self.projects_dir
        proj = parent / name
        if (proj / "recipe.json").exists():
            raise self._exec_error(f"專案已存在：{proj}")
        rec, midi_tracks = self._build_project(name, template)

        mid = mido.MidiFile(type=1, ticks_per_beat=480, charset="utf-8")
        head = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120)),
                               mido.MetaMessage("time_signature", numerator=4, denominator=4)])
        mid.tracks.append(head)
        for tid in midi_tracks:
            mid.tracks.append(mido.MidiTrack([mido.MetaMessage("track_name", name=tid)]))
        validate_recipe_v1(rec)
        proj.mkdir(parents=True, exist_ok=True)
        if any(t["instrument_type"] == "sampler" for t in rec["tracks"]):
            drumkit.write_kit(proj, int(rec["project"]["sample_rate"]))
        mid.save(str(proj / "arrangement.mid"))
        write_text(proj / "recipe.json", json.dumps(rec, ensure_ascii=False, indent=2))
        self._cmd_load(ParsedCommand(cmd.line_no, cmd.raw, "load", (str(proj),)))
        msg = f"已用範本 `{template}` 建立專案 `{name}`（{len(rec['tracks'])} 軌）：{proj}"
        return CommandResult(op="new", raw=cmd.raw, ok=True, message=msg,
                             data={"recipe_path": str(proj / "recipe.json")})

    # ───────────── export stems / midi ─────────────
    def _export_stems(self, cmd: ParsedCommand, state: dict[str, Any]):
        """每軌一個 WAV（32-bit float、等長）：含效果槽、聲像、推桿、群組、車道、殘響與送出；不含母帶增益，忽略靜音／獨奏。"""
        from .executor import CommandResult

        recipe = self._require_loaded()
        vdir = self._next_version_dir()  # type: ignore[attr-defined]
        out = vdir / "stems"
        out.mkdir(parents=True, exist_ok=True)
        sr, n = int(recipe["project"]["sample_rate"]), int(state["n_samples"])
        paths = []
        tracks = [t for t in recipe["tracks"]]
        ctx = with_keys(self._fx_context(), state["stems"])
        for i, tr in enumerate(tracks, 1):
            tid = tr["id"]
            one = copy.deepcopy(recipe)
            one["tracks"] = [copy.deepcopy(tr)]
            for k in ("mute", "solo"):
                one["tracks"][0]["mix"].pop(k, None)
            if tid in state["stems"]:
                y, _ = mix_stems({tid: state["stems"][tid]}, one, self._reverb_host, sr, n, fx_ctx=ctx)
            else:  # 沒有音符的樂器軌：靜音檔
                y = np.zeros((2, n), dtype=np.float32)
            safe = "".join("_" if c in _BAD_NAME else c for c in tid)
            path = out / f"{i:02d}_{safe}.wav"
            sf.write(str(path), y.T, sr, subtype="FLOAT")
            paths.append(str(path))
            self._report_stage_progress("mix", i, len(tracks), f"輸出分軌 {tid}")
        return CommandResult(
            op="export", raw=cmd.raw, ok=True, message=f"{len(paths)} 軌分開輸出好了：{vdir / 'stems'}",
            data={"version_dir": str(vdir), "stem_paths": paths,
                  "license_warnings": [v.format() for v in self.registry.check_recipe(recipe)]},
        )

    def _export_midi(self, cmd: ParsedCommand):
        from .executor import CommandResult

        recipe = self._require_loaded()
        model = self._ensure_model()
        vdir = self._next_version_dir()  # type: ignore[attr-defined]
        path = model.to_midi(vdir / f"{safe_name(recipe['project']['name'])}.mid")
        return CommandResult(op="export", raw=cmd.raw, ok=True, message=f"MIDI 輸出好了：{path}",
                             data={"version_dir": str(vdir), "midi_path": str(path)})
