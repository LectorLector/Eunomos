"""聲音的授權。內附的都可以商用；使用者自己加的插件，Eunomos 不知道授權，輸出母帶時提醒一句。

只有登記為「不能商用」或「待確認」的，才會擋下母帶輸出。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import get_config_dir, get_resource_path

DEFAULT_LICENSES_PATH = get_resource_path("assets/licenses.json")


@dataclass(frozen=True)
class LicenseViolation:
    license_ref: str
    used_by: str
    reason: str
    blocks: bool = True  # False：Eunomos 不認得，只提醒

    def format(self) -> str:
        return f"`{self.license_ref}`（使用位置：{self.used_by}）— {self.reason}"


class LicenseBlockedError(RuntimeError):
    """export master 因授權白名單不合規而被擋下時拋出。"""

    def __init__(self, violations: list[LicenseViolation]) -> None:
        self.violations = list(violations)
        msg = "不能輸出母帶，這些聲音登記為不能商用，或還沒確認：\n" + "\n".join(
            f"  - {v.format()}" for v in self.violations
        )
        super().__init__(msg)


def get_user_licenses_path() -> Path:
    """使用者自行登記新音源／插件授權的檔案（settings/licenses.json）。"""
    return get_config_dir() / "licenses.json"


class LicenseRegistry:
    """讀取並查詢 assets/licenses.json。"""

    def __init__(self, entries: dict[str, dict[str, Any]]) -> None:
        self.entries = entries

    @classmethod
    def from_file(cls, path: str | Path | None = None, user_path: str | Path | None = None) -> "LicenseRegistry":
        """讀內建白名單；未指定 path 時再合併使用者自己的 licenses.json（同 id 以使用者的為準）。"""
        p = Path(path) if path is not None else DEFAULT_LICENSES_PATH
        if not p.is_file():
            raise FileNotFoundError(f"找不到授權白名單檔：{p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = {e["id"]: e for e in data.get("entries", [])}
        up = Path(user_path) if user_path is not None else (get_user_licenses_path() if path is None else None)
        if up is not None and up.is_file():
            try:
                udata = json.loads(up.read_text(encoding="utf-8"))
                for e in udata.get("entries", []):
                    if isinstance(e, dict) and e.get("id"):
                        entries[str(e["id"])] = {**e, "_source": "user"}
            except (OSError, ValueError):
                pass
        return cls(entries)

    def check_recipe(self, recipe: dict[str, Any]) -> list[LicenseViolation]:
        """收集 recipe 中所有引用的 license_ref 並檢查商用合規性。"""
        refs: list[tuple[str, str]] = []
        for tr in recipe.get("tracks") or []:
            if tr.get("license_ref"):
                refs.append((tr["license_ref"], f"tracks.{tr['id']}"))
        for owner_kind, owner in [(f"tracks.{t['id']}", t) for t in recipe.get("tracks") or []] + [(f"buses.{b['id']}", b) for b in recipe.get("buses") or []]:
            for slot in owner.get("fx") or []:
                if slot.get("kind") == "vst3":  # U3：VST3 效果槽也要過白名單；內建效果免登記
                    refs.append((slot.get("license_ref") or slot.get("plugin") or "", f"{owner_kind}.fx.{slot.get('id')}"))

        violations: list[LicenseViolation] = []
        seen: set[tuple[str, str]] = set()
        for ref, where in refs:
            if (ref, where) in seen:
                continue
            seen.add((ref, where))
            entry = self.entries.get(ref) or self.entries.get(Path(ref).stem)  # 插件可能寫成路徑或檔名
            if entry is None:
                violations.append(
                    LicenseViolation(
                        license_ref=ref,
                        used_by=where,
                        reason="Eunomos 不認得這個插件的授權，請自己確認能不能商用",
                        blocks=False,
                    )
                )
            elif entry.get("status") != "已確認" or entry.get("commercial_allowed") is not True:
                status = entry.get("status", "未知")
                lic = entry.get("license", "未說明")
                violations.append(
                    LicenseViolation(
                        license_ref=ref,
                        used_by=where,
                        reason=f"狀態為「{status}」（commercial_allowed={entry.get('commercial_allowed')}，授權：{lic}）",
                    )
                )
        return violations

    def enforce_master_export(self, recipe: dict[str, Any]) -> str:
        """登記為不能商用的會擋下；Eunomos 不認得的，回傳一句提醒接在結果後面。"""
        found = self.check_recipe(recipe)
        if blocked := [v for v in found if v.blocks]:
            raise LicenseBlockedError(blocked)
        unknown = "、".join(dict.fromkeys(v.license_ref for v in found))
        return f"。這些是外面的插件，請自己確認授權能不能商用：{unknown}" if unknown else ""
