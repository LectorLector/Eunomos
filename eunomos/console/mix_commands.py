"""U3 混音指令（ConsoleSession 的 mixin）：效果槽、匯流排與送出、靜音／獨奏、自動化車道。

全部走 `_edit_apply`（複製 recipe → 修改 → 驗證 → 推入 undo → 通知 `on_edit_changed`），因此都能 undo、重播。
語法見 docs/u3_mixing.md。
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from eunomos.engine.fxchain import (
    BUILTIN_KINDS,
    CURVES,
    FX_DEFAULTS,
    MAX_FX_SLOTS,
    SEND_POS,
    FxContext,
    audible_map,
    list_buses,
)
from eunomos.engine.midi_edit import EditError, EditSyntaxError
from eunomos.engine.vocalfx import CHAINS

from .parser import ParsedCommand

_BUS_NAME_RE = re.compile(r"^[^\s.:=]+$")


def _num(tok: str, what: str) -> float:
    try:
        return float(tok)
    except ValueError as exc:
        raise EditSyntaxError(f"{what} 必須是數字（收到 `{tok}`）") from exc


def _onoff(args: list[str], cur: bool) -> bool:
    if not args:
        return not cur
    v = args[0].lower()
    if v in ("on", "1", "true"):
        return True
    if v in ("off", "0", "false"):
        return False
    raise EditSyntaxError(f"請寫 on 或 off（收到 `{args[0]}`）")


class MixCommandsMixin:
    recipe: dict[str, Any] | None

    # ───────────── 公開唯讀存取（GUI 用，回傳複本） ─────────────
    def _fx_context(self) -> FxContext:
        return FxContext(
            project_dir=self._project_dir(),  # type: ignore[attr-defined]
            presets_dir=getattr(self, "presets_dir", None),
            vst3_registry=getattr(self, "vst3_instruments", None),
        )

    @property
    def buses(self) -> list[dict[str, Any]]:
        """群組（kind="group"，id 為 `group:<名>`）加自訂匯流排（kind="aux"）。"""
        return [dict(b) for b in list_buses(self.recipe or {"tracks": [], "mix": {}})]

    def fx_slots(self, owner: str) -> list[dict[str, Any]]:
        """某軌（或 `bus:<id>`）的效果槽清單（複本）。"""
        rec = self._require_loaded()  # type: ignore[attr-defined]
        return copy.deepcopy(self._fx_owner(rec, owner).get("fx") or [])

    def sends(self, track: str) -> list[dict[str, Any]]:
        rec = self._require_loaded()  # type: ignore[attr-defined]
        return copy.deepcopy(self._resolve_track(rec, track).get("sends") or [])

    def lanes(self, track: str) -> dict[str, list[dict[str, Any]]]:
        rec = self._require_loaded()  # type: ignore[attr-defined]
        return copy.deepcopy(self._resolve_track(rec, track).get("lanes") or {})

    def mix_state(self) -> dict[str, dict[str, bool]]:
        """{"mute": {軌: bool}, "solo": {...}, "solo_safe": {...}, "audible": {...}}（audible＝實際聽得到）。"""
        rec = self._require_loaded()  # type: ignore[attr-defined]
        tr = rec["tracks"]
        return {
            "mute": {t["id"]: bool(t["mix"].get("mute")) for t in tr},
            "solo": {t["id"]: bool(t["mix"].get("solo")) for t in tr},
            "solo_safe": {t["id"]: bool(t["mix"].get("solo_safe")) for t in tr},
            "audible": audible_map(rec),
        }

    # ───────────── 解析工具 ─────────────
    @staticmethod
    def _resolve_track(rec: dict[str, Any], ref: str) -> dict[str, Any]:
        tracks = rec["tracks"]
        for t in tracks:
            if t["id"] == ref:
                return t
        pref = [t for t in tracks if t["id"].lower().startswith(ref.lower())]
        if len(pref) == 1:
            return pref[0]
        raise EditError(f"找不到軌道 `{ref}`（目前軌道：{', '.join(t['id'] for t in tracks)}）")

    def _fx_owner(self, rec: dict[str, Any], ref: str) -> dict[str, Any]:
        if ref.lower().startswith("bus:"):
            bid = ref[4:]
            for b in rec.get("buses") or []:
                if b["id"] == bid:
                    return b
            raise EditError(f"找不到匯流排 `{bid}`")
        return self._resolve_track(rec, ref)

    def _key_track(self, rec: dict[str, Any], owner: dict[str, Any], ref: str) -> str:
        t = self._resolve_track(rec, ref)
        if t is owner:
            raise EditError("觸發軌不能是自己")
        return t["id"]

    @staticmethod
    def _slot(owner: dict[str, Any], ref: str) -> tuple[int, dict[str, Any]]:
        slots = owner.get("fx") or []
        if re.fullmatch(r"\d+", ref):
            i = int(ref) - 1
            if 0 <= i < len(slots):
                return i, slots[i]
        else:
            for i, s in enumerate(slots):
                if s["id"] == ref:
                    return i, s
        raise EditError(f"找不到效果槽 `{ref}`（共 {len(slots)} 槽；用槽號 1..{len(slots)} 或槽 id）")

    @staticmethod
    def _need(args: list[str], lo: int, hi: int | None, usage: str) -> None:
        if len(args) < lo or (hi is not None and len(args) > hi):
            raise EditSyntaxError(f"參數數量不對；用法：{usage}")

    # ───────────── fx ─────────────
    def _cmd_fx(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])
        if sub in ("store", "forget"):
            return self._fx_store(cmd)  # type: ignore[attr-defined]

        def run(_m, rec: dict[str, Any]):
            if sub == "add":
                self._need(a, 2, None, f"fx add <軌|bus:名> <{'|'.join(BUILTIN_KINDS)}|vst3 <插件>|插件名> [槽號] [key=<觸發軌>] [license=<ref>]")
                owner = self._fx_owner(rec, a[0])
                lic = next((t.split("=", 1)[1] for t in a[1:] if t.lower().startswith("license=")), None)
                key = next((t.split("=", 1)[1] for t in a[1:] if t.lower().startswith("key=")), None)
                rest = [t for t in a[1:] if not t.lower().startswith(("license=", "key="))]
                kind = rest[0].lower()
                slot: dict[str, Any]
                if kind in BUILTIN_KINDS:
                    slot = {"kind": kind, "params": dict(FX_DEFAULTS[kind]), "bypass": False}
                    rest = rest[1:]
                    if kind == "duck":
                        if key is None:
                            raise EditSyntaxError("側鏈要指定觸發軌：fx add <軌|bus:名> duck key=<觸發軌>")
                        slot["key"] = self._key_track(rec, owner, key)
                else:
                    if kind == "vst3":
                        self._need(rest, 2, 3, "fx add <軌> vst3 <插件> [槽號]")
                        rest = rest[1:]
                    plugin = rest[0]
                    slot = {"kind": "vst3", "plugin": plugin, "params": {}, "bypass": False, "license_ref": lic or plugin}
                    rest = rest[1:]
                fx = owner.setdefault("fx", [])
                if len(fx) >= MAX_FX_SLOTS:
                    raise EditError(f"效果槽已滿（最多 {MAX_FX_SLOTS} 槽）")
                n = max([int(s["id"][2:]) for s in fx if re.fullmatch(r"fx\d+", s["id"])] + [0]) + 1
                slot = {"id": f"fx{n}", **slot}
                pos = len(fx)
                if rest:
                    pos = int(_num(rest[0], "槽號")) - 1
                    if not 0 <= pos <= len(fx):
                        raise EditError(f"槽號必須在 1..{len(fx) + 1}")
                fx.insert(pos, slot)
                return f"已在 `{a[0]}` 第 {pos + 1} 槽加入 {slot.get('plugin') or slot['kind']}（id {slot['id']}）", {"slot": slot["id"], "index": pos + 1}
            if sub == "chain":
                self._need(a, 2, 2, f"fx chain <軌|bus:名> <{'|'.join(CHAINS)}>")
                owner = self._fx_owner(rec, a[0])
                own = self.own_chains()  # type: ignore[attr-defined]
                if a[1] in own:
                    chain = copy.deepcopy(own[a[1]])
                elif a[1].lower() in CHAINS:
                    chain = [{"kind": k, "params": {**FX_DEFAULTS[k], **p}, "bypass": False} for k, p in CHAINS[a[1].lower()]]
                else:
                    raise EditError(f"沒有效果鏈 `{a[1]}`（可用：{' '.join([*CHAINS, *own])}）")
                fx = owner.setdefault("fx", [])
                if len(fx) + len(chain) > MAX_FX_SLOTS:
                    raise EditError(f"效果槽不夠：這條鏈要 {len(chain)} 槽，目前已用 {len(fx)}／{MAX_FX_SLOTS}")
                n = max([int(s["id"][2:]) for s in fx if re.fullmatch(r"fx\d+", s["id"])] + [0])
                fx += [{"id": f"fx{n + i}", **s} for i, s in enumerate(chain, 1)]
                return f"已在 `{a[0]}` 加入 {a[1]} 效果鏈：{' → '.join(s.get('plugin') or s['kind'] for s in chain)}（起點設定，請聽過再調）", {"slots": [s["id"] for s in fx[-len(chain):]]}
            owner = self._fx_owner(rec, a[0]) if a else None
            if owner is None:
                raise EditSyntaxError("用法：fx add|del|move|bypass|set|state <軌|bus:名> …")
            if sub == "del":
                self._need(a, 2, 2, "fx del <軌> <槽>")
                i, s = self._slot(owner, a[1])
                owner["fx"].pop(i)
                for k in [k for k in (owner.get("lanes") or {}) if k.startswith(f"fx.{s['id']}.")]:
                    owner["lanes"].pop(k)
                return f"已移除效果槽 {s['id']}", {"slot": s["id"]}
            if sub == "move":
                self._need(a, 3, 3, "fx move <軌> <槽> <新槽號>")
                i, s = self._slot(owner, a[1])
                j = int(_num(a[2], "新槽號")) - 1
                if not 0 <= j < len(owner["fx"]):
                    raise EditError(f"新槽號必須在 1..{len(owner['fx'])}")
                owner["fx"].insert(j, owner["fx"].pop(i))
                return f"已把效果槽 {s['id']} 移到第 {j + 1} 槽", {"slot": s["id"], "index": j + 1}
            if sub == "bypass":
                self._need(a, 2, 3, "fx bypass <軌> <槽> [on|off]")
                _, s = self._slot(owner, a[1])
                s["bypass"] = _onoff(a[2:], bool(s.get("bypass")))
                return f"效果槽 {s['id']} 旁通：{'開' if s['bypass'] else '關'}", {"slot": s["id"], "bypass": s["bypass"]}
            if sub == "set":
                self._need(a, 3, None, "fx set <軌> <槽> <參數>=<值> …")
                _, s = self._slot(owner, a[1])
                for tok in a[2:]:
                    if "=" not in tok:
                        raise EditSyntaxError(f"參數要寫成 名稱=值（收到 `{tok}`）")
                    k, v = tok.split("=", 1)
                    if k == "key" and s["kind"] == "duck":
                        s["key"] = self._key_track(rec, owner, v)
                    elif s["kind"] == "vst3":
                        low = v.lower()
                        s["params"][k] = True if low == "true" else False if low == "false" else (_num(v, k) if re.fullmatch(r"-?\d+(\.\d+)?", v) else v)
                    else:
                        if k not in FX_DEFAULTS[s["kind"]]:
                            raise EditError(f"{s['kind']} 沒有參數 `{k}`（可用：{' '.join(FX_DEFAULTS[s['kind']])}）")
                        s["params"][k] = _num(v, k)
                return f"已設定效果槽 {s['id']}：{' '.join(a[2:])}", {"slot": s["id"]}
            if sub == "state":
                self._need(a, 3, 3, "fx state <軌> <槽> <狀態檔>")
                _, s = self._slot(owner, a[1])
                if s["kind"] != "vst3":
                    raise EditError("只有 VST3 效果槽有狀態檔")
                s["state_file"] = a[2]
                return f"效果槽 {s['id']} 的狀態檔：{a[2]}", {"slot": s["id"]}
            raise EditSyntaxError(f"不支援的 fx 子指令：`{sub}`（支援 add／chain／store／forget／del／move／bypass／set／state）")

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── bus / send ─────────────
    def _cmd_bus(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])

        def run(_m, rec: dict[str, Any]):
            buses = rec.setdefault("buses", [])
            if sub == "add":
                self._need(a, 1, 2, "bus add <名稱> [dB]")
                if not _BUS_NAME_RE.match(a[0]) or a[0].lower().startswith("group"):
                    raise EditError("匯流排名稱不可含空白、`.`、`:`、`=`，也不可以 group 開頭")
                if any(b["id"] == a[0] for b in buses):
                    raise EditError(f"匯流排 `{a[0]}` 已存在")
                buses.append({"id": a[0], "gain_db": _num(a[1], "dB") if len(a) > 1 else 0.0, "fx": []})
                return f"已新增匯流排 `{a[0]}`", {"bus": a[0]}
            if sub == "del":
                self._need(a, 1, 1, "bus del <名稱>")
                b = next((b for b in buses if b["id"] == a[0]), None)
                if b is None:
                    raise EditError(f"找不到匯流排 `{a[0]}`")
                buses.remove(b)
                for t in rec["tracks"] + buses:
                    t["sends"] = [s for s in t.get("sends") or [] if s["bus"] != a[0]]
                    (t.get("lanes") or {}).pop(f"send.{a[0]}", None)
                    if not t["sends"]:
                        t.pop("sends")
                    if t.get("out") == a[0]:
                        t.pop("out")
                return f"已刪除匯流排 `{a[0]}`（指向它的送出已移除，改走它的軌回到主混音）", {"bus": a[0]}
            if sub == "gain":
                self._need(a, 2, 2, "bus gain <名稱> <dB>")
                b = next((b for b in buses if b["id"] == a[0]), None)
                if b is None:
                    raise EditError(f"找不到匯流排 `{a[0]}`")
                b["gain_db"] = _num(a[1], "dB")
                return f"匯流排 `{a[0]}` 推桿 {b['gain_db']:g} dB", {"bus": a[0]}
            raise EditSyntaxError(f"不支援的 bus 子指令：`{sub}`（支援 add／del／gain）")

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    def _cmd_send(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(_m, rec: dict[str, Any]):
            self._need(a, 3, 4, "send <軌|bus:名> <匯流排> <dB|off> [pre|post]")
            tr = self._fx_owner(rec, a[0])
            if not any(b["id"] == a[1] for b in rec.get("buses") or []):
                raise EditError(f"找不到匯流排 `{a[1]}`（先 `bus add {a[1]}`）")
            sends = tr.setdefault("sends", [])
            cur = next((s for s in sends if s["bus"] == a[1]), None)
            if a[2].lower() == "off":
                if cur is None:
                    raise EditError(f"`{tr['id']}` 沒有送到 `{a[1]}`")
                sends.remove(cur)
                if not sends:
                    tr.pop("sends")
                (tr.get("lanes") or {}).pop(f"send.{a[1]}", None)
                return f"已移除 `{tr['id']}` → `{a[1]}` 的送出", {"track": tr["id"]}
            pos = a[3].lower() if len(a) > 3 else (cur or {}).get("pos", "post")
            if pos not in SEND_POS:
                raise EditSyntaxError("送出位置請寫 pre 或 post")
            ent = {"bus": a[1], "db": _num(a[2], "dB"), "pos": pos}
            if cur is None:
                sends.append(ent)
            else:
                cur.update(ent)
            return f"`{tr['id']}` → `{a[1]}` {ent['db']:g} dB（{pos}）", {"track": tr["id"], "bus": a[1]}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    def _cmd_route(self, cmd: ParsedCommand):
        a = list(cmd.args)

        def run(_m, rec: dict[str, Any]):
            self._need(a, 2, 2, "route <軌|bus:名> <匯流排|main>")
            ow = self._fx_owner(rec, a[0])
            if a[1].lower() == "main":
                ow.pop("out", None)
                return f"`{ow['id']}` 直接輸出到主混音", {"track": ow["id"], "out": None}
            if not any(b["id"] == a[1] for b in rec.get("buses") or []):
                raise EditError(f"找不到匯流排 `{a[1]}`（先 `bus add {a[1]}`）")
            ow["out"] = a[1]
            return f"`{ow['id']}` 的輸出改走匯流排 `{a[1]}`", {"track": ow["id"], "out": a[1]}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    # ───────────── mute / solo / solosafe ─────────────
    def _flag_cmd(self, cmd: ParsedCommand, key: str, label: str):
        a = list(cmd.args)

        def run(_m, rec: dict[str, Any]):
            self._need(a, 1, 2, f"{cmd.op} <軌> [on|off]")
            tr = self._resolve_track(rec, a[0])
            tr["mix"][key] = _onoff(a[1:], bool(tr["mix"].get(key)))
            return f"`{tr['id']}` {label}：{'開' if tr['mix'][key] else '關'}", {"track": tr["id"], key: tr["mix"][key]}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]

    def _cmd_mute(self, cmd: ParsedCommand):
        return self._flag_cmd(cmd, "mute", "靜音")

    def _cmd_solo(self, cmd: ParsedCommand):
        return self._flag_cmd(cmd, "solo", "獨奏")

    def _cmd_solosafe(self, cmd: ParsedCommand):
        return self._flag_cmd(cmd, "solo_safe", "獨奏安全")

    # ───────────── auto 車道：auto pt / ptdel / lane ─────────────
    def _cmd_auto_lane(self, cmd: ParsedCommand):
        sub = cmd.args[0].lower()
        a = list(cmd.args[1:])

        def run(_m, rec: dict[str, Any]):
            usage = {
                "pt": "auto pt <軌> <目標> <秒> <值> [linear|scurve]",
                "ptdel": "auto ptdel <軌> <目標> <秒>",
                "lane": "auto lane <軌> <目標> clear",
            }[sub]
            self._need(a, {"pt": 4, "ptdel": 3, "lane": 3}[sub], {"pt": 5, "ptdel": 3, "lane": 3}[sub], usage)
            tr = self._fx_owner(rec, a[0])
            target = a[1]
            parts = target.split(".")
            if target in ("volume", "pan"):
                pass
            elif parts[0] == "send" and len(parts) == 2:
                if not any(s["bus"] == parts[1] for s in tr.get("sends") or []):
                    raise EditError(f"`{tr['id']}` 沒有送到 `{parts[1]}`（先 `send`）")
            elif parts[0] == "fx" and len(parts) == 3:
                _, slot = self._slot(tr, parts[1])
                target = f"fx.{slot['id']}.{parts[2]}"
                if slot["kind"] != "vst3" and parts[2] not in FX_DEFAULTS[slot["kind"]]:
                    raise EditError(f"{slot['kind']} 沒有參數 `{parts[2]}`")
            else:
                raise EditSyntaxError("目標請寫 volume、pan、send.<匯流排>、fx.<槽>.<參數>")
            lanes = tr.setdefault("lanes", {})
            if sub == "lane":
                if a[2].lower() != "clear":
                    raise EditSyntaxError(usage)
                if lanes.pop(target, None) is None:
                    raise EditError(f"`{tr['id']}` 沒有 `{target}` 車道")
                if not lanes:
                    tr.pop("lanes")
                return f"已清除 `{tr['id']}` 的 `{target}` 車道", {"track": tr["id"], "target": target}
            t = _num(a[2], "秒")
            if t < 0:
                raise EditError("時間不可為負")
            pts = lanes.setdefault(target, [])
            if sub == "ptdel":
                keep = [p for p in pts if abs(p["t"] - t) > 1e-9]
                if len(keep) == len(pts):
                    raise EditError(f"車道 `{target}` 在 {t:g} 秒沒有點")
                lanes[target] = keep
                if not keep:
                    lanes.pop(target)
                if not lanes:
                    tr.pop("lanes")
                return f"已刪除 `{target}` 在 {t:g} 秒的點", {"track": tr["id"], "target": target}
            v = _num(a[3], "值")
            curve = a[4].lower() if len(a) > 4 else "linear"
            if curve not in CURVES:
                raise EditSyntaxError("曲線請寫 linear 或 scurve")
            lo, hi = (-1.0, 1.0) if target == "pan" else (-96.0, 24.0) if target in ("volume",) or target.startswith("send.") else (-1e9, 1e9)
            if not lo <= v <= hi:
                raise EditError(f"`{target}` 的值必須在 {lo:g}..{hi:g}")
            pts[:] = [p for p in pts if abs(p["t"] - t) > 1e-9] + [{"t": t, "v": v, "curve": curve}]
            pts.sort(key=lambda p: p["t"])
            return f"`{tr['id']}` `{target}` 在 {t:g} 秒 = {v:g}（{curve}）", {"track": tr["id"], "target": target}

        return self._edit_apply(cmd, run, needs_model=False)  # type: ignore[attr-defined]
