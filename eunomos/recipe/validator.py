"""Recipe v1 驗證器：提供可讀的中文錯誤訊息，明確指出欄位路徑與原因。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jsonschema

from eunomos.ai.instruments import INSTRUMENTS

from .loader import load_schema


@dataclass(frozen=True)
class FieldIssue:
    field_path: str
    reason: str

    def format(self) -> str:
        return f"欄位 `{self.field_path}`：{self.reason}"


class RecipeValidationError(ValueError):
    """配方驗證失敗例外，附帶所有結構化欄位錯誤清單。"""

    def __init__(self, issues: list[FieldIssue]) -> None:
        self.issues = list(issues)
        msg = "配方驗證失敗：\n" + "\n".join(f"  - {i.format()}" for i in self.issues)
        super().__init__(msg)


def _format_path(path_parts: list[Any]) -> str:
    if not path_parts:
        return "<root>"
    out: list[str] = []
    for p in path_parts:
        if isinstance(p, int):
            if out:
                out[-1] = f"{out[-1]}[{p}]"
            else:
                out.append(f"[{p}]")
        else:
            out.append(str(p))
    return ".".join(out)


def validate_recipe_v1(recipe: dict[str, Any]) -> None:
    """執行 JSON Schema 驗證與語意檢查；不合規時拋出 RecipeValidationError。"""
    schema = load_schema()
    validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)

    issues: list[FieldIssue] = []
    for err in sorted(validator.iter_errors(recipe), key=lambda e: list(e.absolute_path)):
        fp = _format_path(list(err.absolute_path))
        issues.append(FieldIssue(field_path=fp, reason=err.message))

    if issues:
        raise RecipeValidationError(issues)

    from eunomos.engine.synth import DEFAULT as SYNTH_DEFAULT  # 延後匯入，避免循環

    # 語意層檢查
    seen_ids: set[str] = set()
    for idx, tr in enumerate(recipe.get("tracks") or []):
        tid = tr["id"]
        if tid in seen_ids:
            issues.append(FieldIssue(f"tracks[{idx}].id", f"軌道名稱重複：{tid}"))
        seen_ids.add(tid)

    for idx, blk in enumerate(recipe.get("automation") or []):
        a0, a1, b0, b1 = blk["window_s"]
        if not (a0 < a1 <= b0 < b1):
            issues.append(
                FieldIssue(
                    f"automation[{idx}].window_s",
                    f"時間窗必須嚴格滿足 a0 < a1 <= b0 < b1，實際為 {blk['window_s']}",
                )
            )
        for tid in (blk.get("gain_db") or {}):
            if tid not in seen_ids:
                issues.append(FieldIssue(f"automation[{idx}].gain_db.{tid}", f"找不到對應軌道：{tid}"))
        for tid in (blk.get("low_shelf") or {}):
            if tid not in seen_ids:
                issues.append(FieldIssue(f"automation[{idx}].low_shelf.{tid}", f"找不到對應軌道：{tid}"))

    for idx, tr in enumerate(recipe.get("tracks") or []):
        if tr.get("clips") and tr.get("kind") != "audio":
            issues.append(FieldIssue(f"tracks[{idx}].clips", "只有 kind=audio 的軌道可以有 clips"))
        if tr["instrument_type"] == "sound" and tr.get("sound") not in INSTRUMENTS:
            issues.append(FieldIssue(f"tracks[{idx}].sound", f"沒有這個內附樂器：{tr.get('sound')}"))
        if tr["instrument_type"] == "synth" and not set(tr.get("synth") or {}) <= set(SYNTH_DEFAULT):
            issues.append(FieldIssue(f"tracks[{idx}].synth", "合成器有不認得的參數"))
        smp = tr.get("sampler")
        if tr["instrument_type"] == "sampler" and (smp is None or ("pads" in smp) == ("melodic" in smp)):
            issues.append(FieldIssue(f"tracks[{idx}].sampler", "取樣器軌需要 sampler.pads 或 sampler.melodic（擇一）"))
        cids = [c["id"] for c in tr.get("clips") or []]
        if len(set(cids)) != len(cids):
            issues.append(FieldIssue(f"tracks[{idx}].clips", "片段 id 重複"))

    bus_ids = {b["id"] for b in recipe.get("buses") or []}
    if len(bus_ids) != len(recipe.get("buses") or []):
        issues.append(FieldIssue("buses", "匯流排名稱重複"))
    owners = [(f"tracks[{i}]", t) for i, t in enumerate(recipe.get("tracks") or [])]
    owners += [(f"buses[{i}]", b) for i, b in enumerate(recipe.get("buses") or [])]
    for path, ow in owners:
        slot_ids = [s["id"] for s in ow.get("fx") or []]
        if len(set(slot_ids)) != len(slot_ids):
            issues.append(FieldIssue(f"{path}.fx", "效果槽 id 重複"))
        for s in ow.get("fx") or []:
            if s["kind"] == "vst3" and not s.get("plugin"):
                issues.append(FieldIssue(f"{path}.fx.{s['id']}", "VST3 效果槽需要 plugin"))
            if s.get("key") and s["key"] not in seen_ids:
                issues.append(FieldIssue(f"{path}.fx.{s['id']}.key", f"找不到觸發軌：{s['key']}"))
        if ow.get("out") and ow["out"] not in bus_ids:
            issues.append(FieldIssue(f"{path}.out", f"找不到匯流排：{ow['out']}"))
        for snd in ow.get("sends") or []:
            if snd["bus"] not in bus_ids:
                issues.append(FieldIssue(f"{path}.sends", f"找不到匯流排：{snd['bus']}"))
        for tgt, pts in (ow.get("lanes") or {}).items():
            ts = [p["t"] for p in pts]
            if any(b <= a for a, b in zip(ts, ts[1:])):
                issues.append(FieldIssue(f"{path}.lanes.{tgt}", "車道的點必須依時間嚴格遞增"))
            parts = tgt.split(".")
            ok = tgt in ("volume", "pan") or (parts[0] == "send" and len(parts) == 2 and parts[1] in bus_ids) or (
                parts[0] == "fx" and len(parts) == 3 and parts[1] in slot_ids)
            if not ok:
                issues.append(FieldIssue(f"{path}.lanes.{tgt}", "車道目標無效（volume／pan／send.<匯流排>／fx.<槽id>.<參數>）"))

    from eunomos.engine.fxchain import bus_order  # 延後匯入，避免循環

    try:
        bus_order(recipe.get("buses") or [])
    except ValueError as exc:
        issues.append(FieldIssue("buses", str(exc)))

    for idx, sec in enumerate(recipe.get("sections") or []):
        if int(sec["bar_start"]) > int(sec["bar_end"]):
            issues.append(
                FieldIssue(
                    f"sections[{idx}]",
                    f"起始小節 {sec['bar_start']} 不得大於結束小節 {sec['bar_end']}",
                )
            )

    if issues:
        raise RecipeValidationError(issues)
