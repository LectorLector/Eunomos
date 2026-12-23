"""幫整首做混音。先量每一軌的大小聲、頻率和左右，再決定音量、左右位置、等化、壓縮和殘響。

沒有任何一套寫死的「曲風設定」：數字都從這首歌量出來，唯一固定的是誰該在前面（唱旋律的）、誰該墊在後面（長音）。
重複執行會從頭重算，放的效果用固定的名字，不會越疊越多。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import stft

from .fxchain import FX_DEFAULTS, MAX_FX_SLOTS

EQ_SLOT, COMP_SLOT = "mix_eq", "mix_comp"
#: 和主旋律比，各角色要小聲多少（LU）。一條線獨自彈的時候本來就會浮出來，所以不用拉太開。
BEHIND = {"lead": 0.0, "drums": 1.5, "bass": 2.0, "inner": 4.0, "held": 7.0}
WET = {"lead": 0.18, "drums": 0.10, "bass": 0.05, "inner": 0.23, "held": 0.31}
LEAN = 3.0  # 一段裡左右最多差幾 dB
REEDY = 2.0  # 簧片的樂器唱旋律時退後幾 LU
ROLE_NAMES = {"lead": "主旋律", "drums": "鼓", "bass": "低音", "inner": "中間的聲部", "held": "墊在後面的長音"}


@dataclass
class Part:
    """一軌量到的東西。notes：(開始秒, 長度秒, 音高, 力度)。"""

    id: str
    audio: np.ndarray
    notes: list[tuple[float, float, int, int]] = field(default_factory=list)
    drums: bool = False
    voice: bool = False  # 人聲或使用者錄的聲音
    lead_share: float | None = None  # 這首歌有寫誰唱旋律時：唱了幾成的時間
    seat: float = 0.0  # 樂器習慣坐的位置
    blown: bool = False  # 吹的或拉的：音會一直響，遠近特別聽得出來
    reedy: bool = False  # 簧片的聲音又直又亮，一樣的音量聽起來比較大聲
    placed: float | np.ndarray | None = None  # 使用者自己放的左右（畫了線的就是每個取樣一個值），不能動
    role: str = ""
    level: float = -math.inf  # LUFS
    power: np.ndarray | None = None  # 每個頻率的平均能量
    close: float = 0.0  # 錄得多近：0 自然，1 像貼著耳朵


def _loudness(y: np.ndarray, sr: int) -> float:
    from .measure import lufs

    v = float(lufs(y, sr))
    return v if math.isfinite(v) else -math.inf


def _spectrum(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """只看有聲音的時候。"""
    f, _, z = stft(y.mean(axis=0), sr, nperseg=4096, noverlap=2048, boundary=None)
    e = (np.abs(z) ** 2)
    on = e.sum(axis=0) > e.sum(axis=0).max(initial=0.0) * 1e-4
    return f, e[:, on].mean(axis=1) if on.any() else e.mean(axis=1)


def band_db(f: np.ndarray, power: np.ndarray, low: float, high: float) -> float:
    return 10 * math.log10(float(power[(f >= low) & (f < high)].sum()) + 1e-20)


def _close(p: Part, f: np.ndarray) -> float:
    """錄得多近。左右完全一樣、高頻又多，聽起來就像貼著耳朵吹；別的樂器帶著空間，它就會跳出來。"""
    if not p.blown or p.audio.shape[0] < 2:
        return 0.0
    mid, side = float(((p.audio[0] + p.audio[1]) ** 2).mean()), float(((p.audio[0] - p.audio[1]) ** 2).mean())
    if side > mid * 0.01:
        return 0.0
    bright = band_db(f, p.power, 2000, 7000) - 10 * math.log10(float(p.power.sum()) + 1e-20)
    return max(0.0, min(1.0, (bright + 24) / 12))


def _pitch(p: Part, q: float) -> float:
    return float(np.quantile([n[2] for n in p.notes], q)) if p.notes else 60.0


def give_roles(parts: list[Part]) -> None:
    for p in parts:
        p.role = "drums" if p.drums else "lead" if p.voice else ""
    rest = [p for p in parts if not p.role and p.notes]
    low = [p for p in rest if _pitch(p, 0.5) < 50]
    if low:
        min(low, key=lambda p: _pitch(p, 0.5)).role = "bass"
    rest = [p for p in rest if not p.role]
    if any(p.lead_share is not None for p in rest):
        top = max((p.lead_share or 0.0 for p in parts), default=0.0)
        for p in rest:
            if (p.lead_share or 0.0) >= max(0.2, top * 0.5):
                p.role = "lead"
    elif rest and not any(p.role == "lead" for p in parts):  # 沒有寫：音高、又常常動的那一軌
        def sings(p: Part) -> float:
            starts = len({round(n[0], 2) for n in p.notes})
            return _pitch(p, 0.5) + 6 * min(1.0, starts / max(1, len(p.notes))) - 8 * (np.mean([n[1] for n in p.notes]) > 1.5)

        max(rest, key=sings).role = "lead"
    for p in rest:
        if not p.role:
            p.role = "held" if np.mean([n[1] for n in p.notes]) > 1.1 else "inner"
    for p in parts:
        p.role = p.role or "inner"


def _sides(pan: Any) -> tuple[Any, Any]:
    """放在 pan 的時候，左右的能量各乘多少。"""
    a = (np.asarray(pan, dtype=float) + 1) * np.pi / 4
    return 2 * np.cos(a) ** 2, 2 * np.sin(a) ** 2


def settle(parts: list[Part], out: dict[str, dict[str, Any]], spans: list[tuple[str, float, float]], sr: int) -> list[str]:
    """一段一段量左右，差太多就把站在重的那一邊的往中間拉。每一軌只往一個方向移，所以一定會停。"""
    left, right = np.zeros((len(parts), len(spans))), np.zeros((len(parts), len(spans)))
    for i, p in enumerate(parts):
        for k, (_, a, b) in enumerate(spans):
            cut = slice(int(a * sr), int(b * sr))
            x = p.audio[:, cut].astype(np.float64) ** 2 * 10 ** (out[p.id]["gain"] / 10)
            if p.placed is not None:
                x = x * np.stack(np.broadcast_arrays(*_sides(p.placed[cut] if isinstance(p.placed, np.ndarray) else p.placed), x[0])[:2])
            left[i, k], right[i, k] = x[0].sum(), x[1].sum()
    pans = np.array([0.0 if p.placed is not None else out[p.id]["pan"] for p in parts])
    free = np.array([p.placed is None for p in parts])
    way = -np.sign(pans)  # 每一軌能移的方向；本來在中間的，第一次移的時候才決定
    total = (left + right).sum(axis=0) / [max(b - a, 1e-6) for _, a, b in spans]
    heard = total > total.max(initial=0.0) * 1e-4
    before: np.ndarray | None = None
    while heard.any():
        gl, gr = _sides(pans)
        el, er = left * gl[:, None], right * gr[:, None]
        lean = np.where(heard, 10 * np.log10((el.sum(axis=0) + 1e-20) / (er.sum(axis=0) + 1e-20)), 0.0)
        before = lean if before is None else before
        k = int(np.abs(lean).argmax())
        if abs(lean[k]) <= LEAN:
            break
        to = 1.0 if lean[k] > 0 else -1.0  # 左邊重就往右
        weight = np.where(free & (way * to >= 0) & (pans * to < 0.15), (el - er)[:, k] * to, 0.0)
        i = int(weight.argmax())
        if weight[i] <= 0:
            heard[k] = False  # 這一段是使用者自己放的，或已經沒得拉
            continue
        way[i], pans[i] = to, round(pans[i] + to * 0.02, 2)
    moved = [p.id for p, x in zip(parts, pans) if p.placed is None and x != out[p.id]["pan"]]
    for p, x in zip(parts, pans):
        out[p.id]["pan"] = float(x)
    if not moved or before is None:
        return []
    worst = [f"「{name}」偏{'左' if d > 0 else '右'} {abs(d):.0f} dB" for (name, _, _), d in zip(spans, before) if abs(d) > LEAN]
    return [f"{'、'.join(worst[:3])}{'等' * (len(worst) > 3)}，把 {'、'.join(moved)} 往中間拉"]


def decide(parts: list[Part], sr: int, spans: list[tuple[str, float, float]] | None = None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """回傳（每一軌的設定，做了什麼）。設定：gain（要到的 LUFS 減掉現在的）、pan、wet、eq、comp。

    spans：（段落名稱，開始秒，結束秒）。沒有段落的曲子，每 8 秒當一段。"""
    parts = [p for p in parts if np.abs(p.audio).max(initial=0.0) > 1e-5]
    if not parts:
        return {}, []
    for p in parts:
        p.level = _loudness(p.audio, sr)
        f, p.power = _spectrum(p.audio, sr)
        p.close = _close(p, f)
    parts = [p for p in parts if math.isfinite(p.level)]
    give_roles(parts)
    leads = [p for p in parts if p.role == "lead"]
    anchor = float(np.median([p.level for p in leads or parts]))
    out: dict[str, dict[str, Any]] = {p.id: {"role": p.role} for p in parts}
    did: list[str] = []

    # 音量
    for p in parts:
        out[p.id]["gain"] = round(max(-24.0, min(18.0, anchor - BEHIND[p.role] - (REEDY if p.reedy and p.role == "lead" else 0.0) - p.level)), 1)

    # 等化：先切掉用不到的低頻，再讓出主旋律的位置
    lead_power = sum((p.power / p.power.sum() for p in leads), np.zeros_like(parts[0].power)) if leads else None
    home = 0.0
    if lead_power is not None:
        mid = (f >= 400) & (f <= 5000)
        home = float(np.exp(np.average(np.log(f[mid]), weights=lead_power[mid] + 1e-20)))  # 主旋律在中高頻的重心
    room = []
    for p in parts:
        eq: dict[str, float] = {}
        if p.role not in ("bass", "drums"):
            lowest = 440 * 2 ** ((min((n[2] for n in p.notes), default=48) - 69) / 12)
            eq["hp_hz"] = round(max(30.0, min(220.0, (90.0 if p.voice else lowest) * 0.7)))
        mud = band_db(f, p.power, 200, 500) - band_db(f, p.power, 500, 2000)
        if p.role in ("inner", "held") and mud > 5:
            eq.update(a_freq_hz=320.0, a_q=0.9, a_gain_db=-round(min(3.5, (mud - 5) / 3 + 0.8), 1))
        if home and p.role in ("inner", "held"):
            lo, hi = home / 1.5, home * 1.5
            mine = band_db(f, p.power, lo, hi) - 10 * math.log10(p.power.sum()) + p.level + out[p.id]["gain"]
            theirs = max(band_db(f, q.power, lo, hi) - 10 * math.log10(q.power.sum()) + q.level + out[q.id]["gain"] for q in leads)
            if mine > theirs - 9:
                eq.update(b_freq_hz=round(home), b_q=0.8, b_gain_db=-round(min(4.0, (mine - theirs + 9) / 2.5 + 0.8), 1))
                room.append(p.id)
        if p.role == "lead":
            air = band_db(f, p.power, 2500, 6000) - band_db(f, p.power, 300, 2500)
            if air < -24:
                eq.update(c_freq_hz=3200.0, c_q=0.7, c_gain_db=round(min(2.5, (-24 - air) / 6 + 0.8), 1))
        if p.close > 0.2 and p.role in ("lead", "inner", "held"):  # 遠一點的聲音，高頻會先被空氣吃掉
            eq.update(high_freq_hz=5000.0, high_gain_db=-round(3.5 * p.close, 1))
        if eq:
            out[p.id]["eq"] = eq
    if room:
        did.append(f"在 {home:.0f} Hz 附近幫主旋律讓出位置（{'、'.join(room)}）")

    # 整體亮度：2～6 kHz 比低中頻暗太多，聽起來像隔著一扇門。由旋律、鼓和中間的聲部一起打開
    total = sum((p.power * 10 ** (out[p.id]["gain"] / 10) for p in parts), np.zeros_like(parts[0].power))
    dark = band_db(f, total, 200, 800) - band_db(f, total, 2000, 6000)
    if dark > 14:
        lift = round(min(5.0, (dark - 14) / 1.6 + 0.8), 1)
        opened = [p for p in parts if p.role in ("lead", "drums", "inner") and p.close < 0.5]
        for p in opened:
            eq = out[p.id].setdefault("eq", {})
            eq.update(c_freq_hz=3400.0, c_q=0.5, c_gain_db=round(min(6.0, max(eq.get("c_gain_db", 0.0), lift * (0.7 if p.role == "inner" else 1.0))), 1))
        if opened:
            did.append(f"整體偏暗，把 2～6 kHz 打開 {lift:g} dB")

    # 壓縮：只收過大的起伏，輕重要留著
    for p in parts:
        n = int(0.4 * sr)
        k = p.audio.shape[1] // n
        if k < 8 or p.role in ("held",):
            continue
        blocks = 10 * np.log10((p.audio[:, : k * n].reshape(2, k, n) ** 2).mean(axis=(0, 2)) + 1e-12)
        blocks = blocks[blocks > blocks.max() - 40]
        spread = float(np.quantile(blocks, 0.97) - np.quantile(blocks, 0.5))
        if spread > (6 if p.role in ("bass", "drums") else 9):
            peak = 20 * math.log10(float(np.abs(p.audio).max()) + 1e-9)
            loud = float(np.quantile(blocks, 0.8))
            out[p.id]["comp"] = {"threshold_db": round(max(-60.0, min(-3.0, (loud + peak) / 2)), 1), "ratio": 2.0 if p.role != "drums" else 2.5,
                                 "attack_ms": 25.0, "release_ms": 160.0, "makeup_db": 0.0}

    # 左右：低音和鼓在中間；旋律一件在中間，兩件以上就稍微分開站；其他的輪流往兩邊放，讓左右一樣重
    centre = [p for p in parts if p.role in ("bass", "drums")]
    for p in centre:
        out[p.id]["pan"] = 0.0
    side = 0.0
    for p in parts:
        if p.placed is not None:
            side += float(np.mean(p.placed)) * 10 ** ((p.level + out[p.id]["gain"]) / 20)
    for i, p in enumerate(sorted((q for q in leads if q.placed is None), key=lambda q: -(q.lead_share or 0))):
        out[p.id]["pan"] = 0.0 if len(leads) == 1 else (0.3 if len(leads) == 2 else 0.25 * (i // 2 + 1)) * (1 if i % 2 else -1)
        side += out[p.id]["pan"] * 10 ** ((p.level + out[p.id]["gain"]) / 20)
    wings = sorted((p for p in parts if p.role in ("inner", "held") and p.placed is None), key=lambda q: -_pitch(q, 0.5))
    for i, p in enumerate(wings):
        size = min(0.7, 0.42 + 0.1 * (i // 2)) * (0.85 if p.role == "held" else 1.0)
        weight = 10 ** ((p.level + out[p.id]["gain"]) / 20)
        way = -math.copysign(1.0, side) if abs(side) > weight * 0.15 else math.copysign(1.0, p.seat or (1 if i % 2 else -1))
        out[p.id]["pan"] = round(way * size, 2)
        side += way * size * weight
    for p in parts:
        out[p.id].setdefault("pan", 0.0)
    end = max(p.audio.shape[1] for p in parts) / sr
    did += settle(parts, out, spans or [(f"{a // 60}:{a % 60:02d}", a, min(a + 8, end)) for a in range(0, math.ceil(end), 8)], sr)

    # 殘響：音越密，就越乾
    span = max((n[0] + n[1] for p in parts for n in p.notes), default=0.0)
    dense = sum(len(p.notes) for p in parts) / span if span else 4.0
    air = max(0.6, min(1.25, 1.25 - dense / 28))
    for p in parts:
        near = p.close if p.role in ("lead", "inner", "held") else 0.0
        out[p.id]["wet"] = round(min(0.45, WET[p.role] * air * (1 + 1.1 * near)), 3)

    who = {r: [p.id for p in parts if p.role == r] for r in BEHIND}
    did.insert(0, "；".join(f"{ROLE_NAMES[r]}：{'、'.join(v)}" for r, v in who.items() if v))
    moved = [f"{p.id} {out[p.id]['gain']:+.0f}" for p in parts if abs(out[p.id]["gain"]) >= 1.5]
    if moved:
        did.append("音量（dB）：" + "、".join(moved))
    if tamed := [p.id for p in parts if "comp" in out[p.id]]:
        did.append(f"收住忽大忽小：{'、'.join(tamed)}")
    return out, did


def write(track: dict[str, Any], s: dict[str, Any]) -> None:
    """把決定寫進一軌。自己放的效果放在最前面，使用者放的效果不動。"""
    mx = track["mix"]
    mx["extra_db"] = round(max(-30.0, min(18.0, s["gain"])), 1)
    mx["wet"] = s["wet"]
    if not mx.get("pan_set"):
        mx["pan"] = s["pan"]
    fx = [x for x in track.get("fx") or [] if x["id"] not in (EQ_SLOT, COMP_SLOT)]
    mine = [{"id": sid, "kind": kind, "params": {**FX_DEFAULTS[kind], **s[key]}, "bypass": False}
            for sid, kind, key in ((EQ_SLOT, "peq", "eq"), (COMP_SLOT, "comp", "comp")) if s.get(key)]
    track["fx"] = mine[: max(0, MAX_FX_SLOTS - len(fx))] + fx
    if not track["fx"]:
        track.pop("fx")
