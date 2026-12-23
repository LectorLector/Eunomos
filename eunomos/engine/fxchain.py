"""U3 混音擴充：每軌效果槽、送出／匯流排、靜音／獨奏、自動化車道。

離線 `mix_stems` 與即時層 `RealtimeMixerEngine` **共用本檔同一組函式**：
同樣的輸入走同樣的程式，數值差為 0（只剩 float32/float64 加總順序的 ~1e-7）。

recipe 欄位（全部選填；舊專案沒有這些欄位時完全不會進入本檔的處理，輸出與改版前位元相同）：
- `tracks[].fx`：效果槽清單（上限 8，由上而下串接）。每槽 `{id, kind, plugin?, params, bypass, state_file?, license_ref?}`，
  kind ＝ eq／comp／delay／reverb／filter／deess／gate／duck／sat／vst3。`duck` 另有 `key`（觸發軌 id；取該軌未處理的乾聲，與靜音無關）。
- `tracks[].sends`：`[{bus, db, pos: "pre"|"post"}]`；`pre`＝推桿前（含效果槽、聲像，不含音量車道與群組／軌推桿）。
- `tracks[].mix.mute / solo / solo_safe`：布林。
- `tracks[].lanes`：自動化車道 `{目標: [{t, v, curve}]}`，目標 ＝ `volume`（dB）、`pan`（-1..1，存在時取代靜態 pan）、
  `send.<匯流排>`（dB，存在時取代該送出的靜態 db）、`fx.<槽id>.<參數>`。`curve` 描述「這個點到下一個點」的內插：
  `linear` 或 `scurve`（升餘弦 S 曲線）；第一點之前、最後一點之後保持定值。
- `tracks[].out`：乾聲改送到這條匯流排而不直接進主混音（共用殘響的濕聲照舊直接進主混音）。
- `buses`：`[{id, gain_db, fx, sends, lanes, out}]`。沒有 `out` 的匯流排直接加進主混音（殘響之後、母帶之前）；
  匯流排之間可以互送，依相依順序處理，不可成環。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import vocalfx

MAX_FX_SLOTS = 8
SEND_POS = ("pre", "post")
CURVES = ("linear", "scurve")
LANE_BLOCK = 512  # 有參數車道的效果槽以此區塊大小逐塊更新參數

# 內建效果的全部參數與預設值（`fx set` 只能改這些；即時／離線共用）
FX_DEFAULTS: dict[str, dict[str, float]] = {
    "eq": {
        "low_freq_hz": 100.0, "low_gain_db": 0.0,
        "mid_freq_hz": 1000.0, "mid_gain_db": 0.0, "mid_q": 1.0,
        "high_freq_hz": 8000.0, "high_gain_db": 0.0,
    },
    "comp": {"threshold_db": -18.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 100.0, "makeup_db": 0.0},
    "delay": {"delay_s": 0.25, "feedback": 0.3, "mix": 0.25},
    "reverb": {"room_size": 0.5, "damping": 0.5, "wet_level": 0.25, "dry_level": 0.8, "width": 1.0},
    # 一般效果，由 pedalboard 計算
    "peq": {"hp_hz": 20.0, "low_freq_hz": 120.0, "low_gain_db": 0.0, "a_freq_hz": 400.0, "a_gain_db": 0.0, "a_q": 1.0,
            "b_freq_hz": 1500.0, "b_gain_db": 0.0, "b_q": 1.0, "c_freq_hz": 4000.0, "c_gain_db": 0.0, "c_q": 1.0,
            "high_freq_hz": 9000.0, "high_gain_db": 0.0, "lp_hz": 20000.0},
    "chorus": {"rate_hz": 1.0, "depth": 0.25, "delay_ms": 7.0, "feedback": 0.0, "mix": 0.5},
    "flanger": {"rate_hz": 0.3, "depth": 0.4, "delay_ms": 1.5, "feedback": 0.55, "mix": 0.5},
    "phaser": {"rate_hz": 0.6, "depth": 0.5, "center_hz": 1300.0, "feedback": 0.2, "mix": 0.5},
    "drive": {"drive_db": 18.0, "tone_hz": 6000.0, "level_db": -6.0},
    "crush": {"bits": 8.0},
    "shift": {"semitones": 0.0},
    "limit": {"threshold_db": -6.0, "release_ms": 100.0},
    "ladder": {"cutoff_hz": 1200.0, "resonance": 0.3, "drive": 1.0},
    **vocalfx.DEFAULTS,
}
BUILTIN_KINDS = tuple(FX_DEFAULTS)
FX_KINDS = BUILTIN_KINDS + ("vst3",)


@dataclass
class FxContext:
    """解析 VST3 效果所需的環境（皆可省略）。"""

    project_dir: Path | None = None
    presets_dir: Path | None = None
    vst3_registry: dict[str, str] | None = None
    keys: dict[str, np.ndarray] | None = None  # 側鏈觸發用的各軌乾聲


def with_keys(ctx: FxContext | None, stems: dict[str, np.ndarray]) -> FxContext:
    """補上側鏈觸發訊號（呼叫端已給就沿用，例如逐軌輸出時要用全部分軌）。"""
    ctx = ctx or FxContext()
    return ctx if ctx.keys is not None else replace(ctx, keys=stems)


def key_dependents(recipe: dict[str, Any], ids: set[str]) -> set[str]:
    """哪些軌的側鏈由 ids 觸發（那些軌的乾聲一變，這些軌也要重算）。"""
    return {t["id"] for t in recipe.get("tracks", []) if any(s.get("key") in ids for s in t.get("fx") or [])}


# ───────────── 查詢小工具（GUI 也可用） ─────────────
def track_uses_u3(tr: dict[str, Any]) -> bool:
    return bool(tr.get("fx") or tr.get("sends") or tr.get("lanes") or tr.get("out"))


def list_buses(recipe: dict[str, Any]) -> list[dict[str, Any]]:
    """所有匯流排：現有群組自動視為 kind="group" 的匯流排（增益＝mix.group_gains_db），再加上 kind="aux" 的自訂匯流排。"""
    out: list[dict[str, Any]] = []
    for g, db in (recipe.get("mix", {}).get("group_gains_db") or {}).items():
        members = [t["id"] for t in recipe.get("tracks", []) if t.get("group") == g]
        out.append({"id": f"group:{g}", "kind": "group", "gain_db": float(db), "fx": [], "tracks": members})
    for b in recipe.get("buses") or []:
        out.append({"id": b["id"], "kind": "aux", "gain_db": float(b.get("gain_db", 0.0)), "fx": list(b.get("fx") or []),
                    "tracks": [t["id"] for t in recipe.get("tracks", []) if any(s["bus"] == b["id"] for s in t.get("sends") or [])],
                    **{k: b[k] for k in ("sends", "out") if b.get(k)}})
    return out


def audible_map(recipe: dict[str, Any], rt_mute: dict[str, bool] | None = None, rt_solo: dict[str, bool] | None = None) -> dict[str, bool]:
    """靜音／獨奏／獨奏安全：有任何軌獨奏時，非獨奏且非 solo_safe 的軌靜默；靜音永遠優先。離線與即時共用。"""
    rt_mute, rt_solo = rt_mute or {}, rt_solo or {}
    tracks = recipe.get("tracks", [])
    solo = {t["id"]: bool(t["mix"].get("solo")) or bool(rt_solo.get(t["id"])) for t in tracks}
    any_solo = any(solo.values())
    res: dict[str, bool] = {}
    for t in tracks:
        tid, m = t["id"], t["mix"]
        muted = bool(m.get("mute")) or bool(rt_mute.get(tid))
        res[tid] = (not muted) and ((not any_solo) or solo[tid] or bool(m.get("solo_safe")))
    return res


# ───────────── 車道 ─────────────
def lane_values(pts: list[dict[str, Any]], t: np.ndarray) -> np.ndarray:
    """車道在時間陣列 t（秒）上的值（float64）。點需依時間遞增。"""
    ts = np.array([float(p["t"]) for p in pts], dtype=np.float64)
    vs = np.array([float(p["v"]) for p in pts], dtype=np.float64)
    s_curve = np.array([p.get("curve", "linear") == "scurve" for p in pts], dtype=bool)
    idx = np.searchsorted(ts, t, side="right") - 1
    out = np.empty(t.shape, dtype=np.float64)
    lo = idx < 0
    hi = idx >= len(ts) - 1
    mid = ~(lo | hi)
    out[lo] = vs[0]
    out[hi] = vs[-1]
    if mid.any():
        a = idx[mid]
        frac = (t[mid] - ts[a]) / (ts[a + 1] - ts[a])
        frac = np.where(s_curve[a], 0.5 - 0.5 * np.cos(np.pi * frac), frac)
        out[mid] = vs[a] + (vs[a + 1] - vs[a]) * frac
    return out


def _lane_env(pts: list[dict[str, Any]], n: int, sr: int) -> np.ndarray:
    return lane_values(pts, np.arange(n, dtype=np.float64) / float(sr))


# ───────────── 效果槽 ─────────────
def _comp_cls(pb):
    # 使用者明確加入的壓縮效果槽（不是自動動態處理）；tests/test_phase0 的靜態掃描只放行本檔。
    return pb.Compressor


def _build_builtin(kind: str, params: dict[str, Any], moving: frozenset[str] = frozenset()):
    """moving：有自動化在動的參數名稱。"""
    import pedalboard as pb

    p = {**FX_DEFAULTS[kind], **{k: v for k, v in params.items() if k in FX_DEFAULTS[kind]}}
    if kind == "eq":
        objs = [
            pb.LowShelfFilter(cutoff_frequency_hz=float(p["low_freq_hz"]), gain_db=float(p["low_gain_db"]), q=0.707),
            pb.PeakFilter(cutoff_frequency_hz=float(p["mid_freq_hz"]), gain_db=float(p["mid_gain_db"]), q=float(p["mid_q"])),
            pb.HighShelfFilter(cutoff_frequency_hz=float(p["high_freq_hz"]), gain_db=float(p["high_gain_db"]), q=0.707),
        ]
        names = {
            "low_freq_hz": (0, "cutoff_frequency_hz"), "low_gain_db": (0, "gain_db"),
            "mid_freq_hz": (1, "cutoff_frequency_hz"), "mid_gain_db": (1, "gain_db"), "mid_q": (1, "q"),
            "high_freq_hz": (2, "cutoff_frequency_hz"), "high_gain_db": (2, "gain_db"),
        }
    elif kind == "comp":
        objs = [
            _comp_cls(pb)(threshold_db=float(p["threshold_db"]), ratio=float(p["ratio"]),
                          attack_ms=float(p["attack_ms"]), release_ms=float(p["release_ms"])),
            pb.Gain(gain_db=float(p["makeup_db"])),
        ]
        names = {"threshold_db": (0, "threshold_db"), "ratio": (0, "ratio"), "attack_ms": (0, "attack_ms"),
                 "release_ms": (0, "release_ms"), "makeup_db": (1, "gain_db")}
    elif kind == "delay":
        objs = [pb.Delay(delay_seconds=float(p["delay_s"]), feedback=float(p["feedback"]), mix=float(p["mix"]))]
        names = {"delay_s": (0, "delay_seconds"), "feedback": (0, "feedback"), "mix": (0, "mix")}
    elif kind == "peq":
        # 高低切放在最邊邊就是不用，整個拿掉，才不會動到相位
        edge = lambda name, cut: cut(p[name]) if name in moving or 20 < p[name] < 20000 else pb.Gain(0.0)
        objs = [edge("hp_hz", pb.HighpassFilter), pb.LowShelfFilter(p["low_freq_hz"], p["low_gain_db"], 0.707),
                *(pb.PeakFilter(p[f"{b}_freq_hz"], p[f"{b}_gain_db"], p[f"{b}_q"]) for b in "abc"),
                pb.HighShelfFilter(p["high_freq_hz"], p["high_gain_db"], 0.707), edge("lp_hz", pb.LowpassFilter)]
        names = {"hp_hz": (0, "cutoff_frequency_hz"), "lp_hz": (6, "cutoff_frequency_hz")}
        for i, b in ((1, "low"), (2, "a"), (3, "b"), (4, "c"), (5, "high")):
            names[f"{b}_freq_hz"], names[f"{b}_gain_db"] = (i, "cutoff_frequency_hz"), (i, "gain_db")
            if len(b) == 1:
                names[f"{b}_q"] = (i, "q")
    elif kind in ("chorus", "flanger"):
        objs = [pb.Chorus(p["rate_hz"], p["depth"], p["delay_ms"], p["feedback"], p["mix"])]
        names = {"rate_hz": (0, "rate_hz"), "depth": (0, "depth"), "delay_ms": (0, "centre_delay_ms"), "feedback": (0, "feedback"), "mix": (0, "mix")}
    elif kind == "phaser":
        objs = [pb.Phaser(p["rate_hz"], p["depth"], p["center_hz"], p["feedback"], p["mix"])]
        names = {"rate_hz": (0, "rate_hz"), "depth": (0, "depth"), "center_hz": (0, "centre_frequency_hz"), "feedback": (0, "feedback"), "mix": (0, "mix")}
    elif kind == "drive":
        objs = [pb.Distortion(p["drive_db"]), pb.LowpassFilter(p["tone_hz"]), pb.Gain(p["level_db"])]
        names = {"drive_db": (0, "drive_db"), "tone_hz": (1, "cutoff_frequency_hz"), "level_db": (2, "gain_db")}
    elif kind == "crush":
        objs, names = [pb.Bitcrush(p["bits"])], {"bits": (0, "bit_depth")}
    elif kind == "shift":
        objs, names = [pb.PitchShift(p["semitones"])], {"semitones": (0, "semitones")}
    elif kind == "limit":
        objs = [pb.Limiter(p["threshold_db"], p["release_ms"])]
        names = {"threshold_db": (0, "threshold_db"), "release_ms": (0, "release_ms")}
    elif kind == "ladder":
        objs = [pb.LadderFilter(pb.LadderFilter.Mode.LPF24, p["cutoff_hz"], p["resonance"], p["drive"])]
        names = {"cutoff_hz": (0, "cutoff_hz"), "resonance": (0, "resonance"), "drive": (0, "drive")}
    else:
        objs = [pb.Reverb(room_size=float(p["room_size"]), damping=float(p["damping"]), wet_level=float(p["wet_level"]),
                          dry_level=float(p["dry_level"]), width=float(p["width"]))]
        names = {k: (0, k) for k in FX_DEFAULTS["reverb"]}
    setters = {k: (lambda v, o=objs[i], a=attr: setattr(o, a, float(v))) for k, (i, attr) in names.items()}
    return objs, setters


def _build_vst3(slot: dict[str, Any], ctx: FxContext):
    from eunomos.assets.config import resolve_vst3_plugin
    from eunomos.engine.pipeline import resolve_state_file
    from eunomos.engine.plugin_scan import open_plugin

    path = resolve_vst3_plugin(str(slot.get("plugin", "")), ctx.vst3_registry)
    if path is None:
        raise FileNotFoundError(f"找不到效果槽 {slot.get('id')} 的 VST3「{slot.get('plugin')}」：請在資產設定登記或裝到系統 VST3 目錄")
    plug = open_plugin(path, str(slot.get("plugin", "")))
    if slot.get("state_file"):
        sf = resolve_state_file(slot["state_file"], ctx.project_dir or Path("."), ctx.presets_dir)
        if sf is None:
            raise FileNotFoundError(f"找不到效果槽 {slot.get('id')} 的狀態檔：{slot['state_file']}")
        plug.raw_state = sf.read_bytes()
    for k, v in (slot.get("params") or {}).items():
        setattr(plug, k, v)
    return [plug], {}


def _make_slot(slot: dict[str, Any], ctx: FxContext, moving: frozenset[str] = frozenset()):
    import pedalboard as pb

    if slot["kind"] == "vst3":
        objs, setters = _build_vst3(slot, ctx)
        plug = objs[0]
        return pb.Pedalboard(objs), lambda name, v: setattr(plug, name, v)
    objs, setters = _build_builtin(slot["kind"], slot.get("params") or {}, moving)
    return pb.Pedalboard(objs), lambda name, v: setters[name](v)


def _apply_chain(x: np.ndarray, slots: list[dict[str, Any]], sr: int, lanes: dict[str, list], ctx: FxContext) -> np.ndarray:
    y = np.ascontiguousarray(x, dtype=np.float32)
    n = y.shape[1]
    for slot in slots:
        if slot.get("bypass"):
            continue
        pre = f"fx.{slot['id']}."
        mine = {k[len(pre):]: v for k, v in lanes.items() if k.startswith(pre)}
        if slot["kind"] in vocalfx.DEFAULTS:
            p: dict[str, Any] = {**vocalfx.DEFAULTS[slot["kind"]], **(slot.get("params") or {})}
            p.update({k: _lane_env(v, n, sr) for k, v in mine.items()})
            y = np.ascontiguousarray(vocalfx.process(slot["kind"], y, sr, p, (ctx.keys or {}).get(slot.get("key") or "")), dtype=np.float32)
            continue
        board, setter = _make_slot(slot, ctx, frozenset(mine))
        if not mine:
            y = np.ascontiguousarray(board(y, sr, reset=True), dtype=np.float32)
            continue
        out = np.empty_like(y)
        for i in range(0, n, LANE_BLOCK):
            t0 = np.array([i / float(sr)])
            for name, pts in mine.items():
                setter(name, float(lane_values(pts, t0)[0]))
            out[:, i : i + LANE_BLOCK] = board(y[:, i : i + LANE_BLOCK], sr, reset=(i == 0))
        y = out
    return y


def apply_fx_chain(x: np.ndarray, slots: list[dict[str, Any]], sr: int, lanes: dict[str, list] | None = None,
                   ctx: FxContext | None = None) -> np.ndarray:
    """依序套用效果槽（略過旁通槽）。含 VST3 時整條鏈在插件專屬執行緒上跑。"""
    ctx = ctx or FxContext()
    lanes = lanes or {}
    active = [s for s in slots if not s.get("bypass")]
    if not active:
        return x
    if any(s["kind"] == "vst3" for s in active):
        from eunomos.engine.plugin_host import run_on_plugin_thread

        return run_on_plugin_thread(_apply_chain, x, active, sr, lanes, ctx)
    return _apply_chain(x, active, sr, lanes, ctx)


# ───────────── 軌道後製／匯流排 ─────────────
def process_track(x: np.ndarray, tr: dict[str, Any], sr: int, ctx: FxContext | None = None) -> tuple[np.ndarray, np.ndarray]:
    """（EQ、擺位、M/S、段落自動化之後）套效果槽、聲像車道、音量車道。回傳 (y_main, y_pre)；pre＝音量車道之前。"""
    lanes = tr.get("lanes") or {}
    y = apply_fx_chain(x, tr.get("fx") or [], sr, lanes, ctx)
    n = y.shape[1]
    if "pan" in lanes:
        ang = (np.clip(_lane_env(lanes["pan"], n, sr), -1.0, 1.0) + 1.0) * np.pi / 4.0
        gl = (np.cos(ang) * np.sqrt(2.0)).astype(np.float32)
        gr = (np.sin(ang) * np.sqrt(2.0)).astype(np.float32)
        y = np.stack([y[0] * gl, y[1] * gr]).astype(np.float32)
    y_pre = y
    if "volume" in lanes:
        env = np.power(10.0, _lane_env(lanes["volume"], n, sr) / 20.0).astype(np.float32)
        y = (y * env).astype(np.float32)
    return y, y_pre


def bus_order(buses: list[dict[str, Any]]) -> list[str]:
    """依相依關係（送出與 out）排好的處理順序；成環時丟 ValueError。"""
    down = {b["id"]: {s["bus"] for s in b.get("sends") or []} | ({b["out"]} if b.get("out") else set()) for b in buses}
    order: list[str] = []
    while len(order) < len(down):
        ready = [i for i in down if i not in order and not any(i in down[j] for j in down if j not in order)]
        if not ready:
            raise ValueError("匯流排互送成環：" + "、".join(i for i in down if i not in order))
        order += ready
    return order


def render_buses(recipe: dict[str, Any], sources: list[tuple[dict[str, Any], np.ndarray, np.ndarray, float]],
                 sr: int, ctx: FxContext | None = None) -> np.ndarray | None:
    """sources＝[(軌 dict, y_main, y_pre, 推桿線性增益 g_lin)]（只含聽得到的軌）。回傳所有匯流排輸出的總和，無送出回傳 None。"""
    buses = {b["id"]: b for b in recipe.get("buses") or []}
    acc: dict[str, np.ndarray] = {}

    def feed(owner: dict[str, Any], y_main: np.ndarray, y_pre: np.ndarray, g_lin: float, dry: float) -> None:
        def add(bus: str, sig: np.ndarray) -> None:
            acc[bus] = sig if bus not in acc else acc[bus] + sig

        for s in owner.get("sends") or []:
            if s["bus"] not in buses:
                continue
            lane = (owner.get("lanes") or {}).get(f"send.{s['bus']}")
            if lane:
                lin = np.power(10.0, _lane_env(lane, y_main.shape[1], sr) / 20.0).astype(np.float32)
            else:
                lin = np.float32(10.0 ** (float(s["db"]) / 20.0))
            add(s["bus"], y_pre * lin if s.get("pos", "post") == "pre" else y_main * (lin * np.float32(g_lin)))
        if owner.get("out") in buses:
            add(owner["out"], y_main * np.float32(g_lin * dry))

    for tr, y_main, y_pre, g_lin in sources:
        feed(tr, y_main, y_pre, g_lin, 1.0 - float(tr["mix"].get("wet", 0.0)))
    out: np.ndarray | None = None
    for bid in bus_order(list(buses.values())):
        if bid not in acc:
            continue
        b = buses[bid]
        g = float(10.0 ** (float(b.get("gain_db", 0.0)) / 20.0))
        y, y_pre = process_track(acc.pop(bid).astype(np.float32), b, sr, ctx)
        feed(b, y, y_pre, g, 1.0)
        if not b.get("out"):
            y = (y * np.float32(g)).astype(np.float32)
            out = y if out is None else out + y
    return out
