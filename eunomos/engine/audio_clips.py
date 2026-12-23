"""U4 音訊軌：片段（clip）資料操作、渲染成乾聲分軌、波形峰值。

片段欄位：{id, file, start, src_offset_s, length_s, gain_db, fade_in_s, fade_out_s}，U8 選填 {stretch, semitones, tune}
（非破壞；length_s 是伸縮後長度，src_offset_s 是原檔秒數）（時間單位皆為秒；
`file` 為相對於專案資料夾的路徑，匯入時會複製到專案的 `audio/`）。

不允許的是「樂器分軌上自動加入的淡入」；本模組的淡入／淡出是使用者對自己的音訊片段明確下的指令
（`clip fade`），預設 0，因此只有本檔允許出現 `fade_in` 字樣（tests/test_phase0.py 有明確放行）。
"""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eunomos.speak import tr

from .midi_edit import EditError

AUDIO_DIR = "audio"
FADE_KEY = {"in": "fade_in_s", "out": "fade_out_s"}  # 介面用：淡入／淡出欄位名（測試只放行本檔出現 fade_in 字樣）
_EPS = 1e-6
XFADE_S = 0.01  # 拼接多次錄音時的交叉淡化長度


# ───────────── 資料操作（純函式，只改傳入的 clips／clip） ─────────────
def new_clip(clips: list[dict[str, Any]], file: str, start: float, length_s: float, src_offset_s: float = 0.0) -> dict[str, Any]:
    n = max([int(c["id"][1:]) for c in clips if re.fullmatch(r"c\d+", c["id"])] + [0]) + 1
    clip = {"id": f"c{n}", "file": file, "start": float(start), "src_offset_s": float(src_offset_s),
            "length_s": float(length_s), "gain_db": 0.0, "fade_in_s": 0.0, "fade_out_s": 0.0}
    clips.append(clip)
    return clip


def find_clip(clips: list[dict[str, Any]], ref: str) -> dict[str, Any]:
    key = f"c{ref}" if re.fullmatch(r"\d+", ref) else ref
    for c in clips:
        if c["id"] == key:
            return c
    raise EditError(f"找不到片段 `{ref}`（目前片段：{', '.join(c['id'] for c in clips) or '無'}）")


def clip_end(c: dict[str, Any]) -> float:
    return float(c["start"]) + float(c["length_s"])


def _st(c: dict[str, Any]) -> float:
    return float(c.get("stretch", 1.0))


def _clamp_fades(c: dict[str, Any]) -> None:
    c["fade_in_s"] = min(float(c["fade_in_s"]), float(c["length_s"]))
    c["fade_out_s"] = min(float(c["fade_out_s"]), float(c["length_s"]) - float(c["fade_in_s"]))


def move_clip(c: dict[str, Any], start: float) -> None:
    if start < 0:
        raise EditError("片段起點不可為負")
    c["start"] = float(start)


def trim_clip_start(c: dict[str, Any], new_start: float) -> None:
    d = new_start - float(c["start"])
    off = float(c["src_offset_s"]) + d / _st(c)
    if new_start < 0 or d >= float(c["length_s"]) - _EPS or off < -_EPS:
        raise EditError("起點必須在片段內，且不能往左超出來源檔開頭")
    c["start"], c["src_offset_s"], c["length_s"] = float(new_start), max(0.0, off), float(c["length_s"]) - d
    _clamp_fades(c)


def trim_clip_end(c: dict[str, Any], new_end: float, src_len_s: float) -> None:
    length = new_end - float(c["start"])
    if length <= _EPS or float(c["src_offset_s"]) + length / _st(c) > src_len_s + _EPS:
        raise EditError("終點必須晚於片段起點，且不能超出來源檔結尾")
    c["length_s"] = float(length)
    _clamp_fades(c)


def split_clip(clips: list[dict[str, Any]], c: dict[str, Any], at: float) -> dict[str, Any]:
    d = at - float(c["start"])
    if d <= _EPS or d >= float(c["length_s"]) - _EPS:
        raise EditError("切割點必須在片段內部")
    right = new_clip(clips, c["file"], at, float(c["length_s"]) - d, float(c["src_offset_s"]) + d / _st(c))
    right.update({k: copy.deepcopy(c[k]) for k in ("stretch", "semitones", "tune", "take") if k in c})
    right["gain_db"] = c["gain_db"]
    right["fade_out_s"] = c["fade_out_s"]  # 右半保留原淡出，左半保留原淡入
    clips.pop()
    clips.insert(clips.index(c) + 1, right)
    c["length_s"] = float(d)
    c["fade_out_s"] = 0.0
    _clamp_fades(c)
    _clamp_fades(right)
    return right


def set_clip_gain(c: dict[str, Any], db: float) -> None:
    if not -96.0 <= db <= 24.0:
        raise EditError("片段增益必須在 -96..24 dB")
    c["gain_db"] = float(db)


def set_clip_fade(c: dict[str, Any], side: str, seconds: float) -> None:
    key = {"in": "fade_in_s", "out": "fade_out_s"}.get(side)
    if key is None:
        raise EditError("淡化方向請寫 in 或 out")
    other = "fade_out_s" if side == "in" else "fade_in_s"
    if seconds < 0 or seconds + float(c[other]) > float(c["length_s"]) + _EPS:
        raise EditError("淡入加淡出的總長不可超過片段長度")
    c[key] = float(seconds)


def carve(clips: list[dict[str, Any]], a: float, b: float) -> None:
    """把 [a, b) 從主軌挖空（跨越的片段切開或修短）。"""
    for c in list(clips):
        s, e = float(c["start"]), clip_end(c)
        if e <= a + _EPS or s >= b - _EPS:
            continue
        if s < a - _EPS and e > b + _EPS:
            split_clip(clips, c, b)
            trim_clip_end(c, a, float("inf"))
        elif s < a - _EPS:
            trim_clip_end(c, a, float("inf"))
        elif e > b + _EPS:
            trim_clip_start(c, b)
        else:
            clips.remove(c)


def comp_take(clips: list[dict[str, Any]], take: dict[str, Any], a: float, b: float) -> dict[str, Any]:
    """主軌 [a, b) 改用某次錄音；和相鄰片段接起來的地方各做 10 ms 交叉淡化（素材夠長才做）。"""
    ts = float(take["start"])
    left = any(float(c["start"]) < a - XFADE_S and clip_end(c) >= a - _EPS for c in clips) and float(take["src_offset_s"]) + a - XFADE_S / 2 >= ts
    right = any(clip_end(c) > b + XFADE_S and float(c["start"]) <= b + _EPS for c in clips)
    h = XFADE_S / 2
    a2, b2 = a - h if left else a, b + h if right else b
    carve(clips, a + h if left else a, b - h if right else b)
    for c in list(clips):  # 緊貼兩端、不到 10 ms 的舊片段碎屑不留
        s, e = float(c["start"]), clip_end(c)
        if (s >= a - XFADE_S and e <= a + h + _EPS) or (s >= b - h - _EPS and e <= b + XFADE_S):
            clips.remove(c)
    for c in clips:
        if left and abs(clip_end(c) - (a + h)) < 1e-4:
            c["fade_out_s"] = XFADE_S
            _clamp_fades(c)
        if right and abs(float(c["start"]) - (b - h)) < 1e-4:
            c["fade_in_s"] = XFADE_S
            _clamp_fades(c)
    n = new_clip(clips, take["file"], a2, b2 - a2, float(take["src_offset_s"]) + a2 - ts)
    n["take"] = take["id"]
    n["fade_in_s"], n["fade_out_s"] = (XFADE_S if left else 0.0), (XFADE_S if right else 0.0)
    clips.sort(key=lambda c: float(c["start"]))
    return n


def copy_clip(clips: list[dict[str, Any]], c: dict[str, Any], start: float) -> dict[str, Any]:
    twin = new_clip(clips, c["file"], start, c["length_s"], c["src_offset_s"])
    twin.update({k: copy.deepcopy(v) for k, v in c.items() if k not in ("id", "start")})
    return twin


def crossfade(clips: list[dict[str, Any]], c: dict[str, Any], seconds: float) -> None:
    """和下一個片段交叉淡化。已經重疊就用重疊的長度，剛好相接就把後面那個往前拉出一點。"""
    after = min((x for x in clips if x is not c and float(x["start"]) > float(c["start"])), key=lambda x: float(x["start"]), default=None)
    if after is None or float(after["start"]) > clip_end(c) + _EPS:
        raise EditError("後面沒有緊接著的片段，沒辦法交叉淡化")
    overlap = clip_end(c) - float(after["start"])
    if overlap < 0.002:
        room = float(after["src_offset_s"]) * _st(after)
        overlap = min(seconds, room, float(c["length_s"]) / 2)
        if overlap < 0.002:
            raise EditError("後面那個片段的開頭前面沒有多的聲音可以重疊，請先讓兩個片段疊在一起")
        trim_clip_start(after, float(after["start"]) - overlap)
    overlap = min(overlap, float(c["length_s"]), float(after["length_s"]))
    c["fade_out_s"], after["fade_in_s"] = overlap, overlap
    _clamp_fades(c)
    _clamp_fades(after)


def reverse_clip(c: dict[str, Any], project_dir: Path) -> None:
    """倒著播。把來源檔反過來另外存一份，再指到對應的位置。"""
    src = Path(project_dir) / c["file"]
    back = src.with_name(f"{src.stem}_{tr('倒放')}.wav")
    x, sr = sf.read(str(src), always_2d=True, dtype="float32")
    if not back.exists():
        sf.write(str(back), x[::-1], sr, subtype="FLOAT")
    c["src_offset_s"] = max(0.0, len(x) / sr - float(c["src_offset_s"]) - float(c["length_s"]) / _st(c))
    c["file"] = f"{AUDIO_DIR}/{back.name}"
    c["fade_in_s"], c["fade_out_s"] = c["fade_out_s"], c["fade_in_s"]
    (c.get("tune") or {}).pop("skip", None)


def normalize_clip(c: dict[str, Any], project_dir: Path, sr: int, peak_db: float) -> None:
    """調整片段音量，讓最大的地方剛好是 peak_db。"""
    x = load_clip_source(c, Path(project_dir) / c["file"], sr)
    o = int(round(float(c["src_offset_s"]) * _st(c) * sr))
    top = float(np.abs(x[:, o:o + int(round(float(c["length_s"]) * sr))]).max(initial=0.0))
    if top < 1e-5:
        raise EditError("這個片段沒有聲音")
    set_clip_gain(c, max(-96.0, min(24.0, round(peak_db - 20 * float(np.log10(top)), 2))))


def set_clip_stretch(c: dict[str, Any], ratio: float) -> None:
    if not 0.25 <= ratio <= 4.0:
        raise EditError("伸縮倍率必須在 0.25..4（2＝兩倍長）")
    k = ratio / _st(c)
    for f in ("length_s", "fade_in_s", "fade_out_s"):
        c[f] = float(c[f]) * k
    c["stretch"] = float(ratio)
    if ratio == 1.0:
        c.pop("stretch")


def set_clip_pitch(c: dict[str, Any], semitones: float) -> None:
    if not -24.0 <= semitones <= 24.0:
        raise EditError("移調必須在 -24..24 半音")
    c["semitones"] = float(semitones)
    if semitones == 0.0:
        c.pop("semitones")


# ───────────── 讀檔與渲染 ─────────────
def source_duration_s(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / float(info.samplerate)


@lru_cache(maxsize=16)
def _load_cached(path: str, mtime_ns: int, sr: int) -> np.ndarray:
    arr, a_sr = sf.read(path, always_2d=True, dtype="float32")
    x = arr.T
    x = np.vstack([x, x]) if x.shape[0] == 1 else x[:2]
    if int(a_sr) != sr:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:  # pragma: no cover
            raise EditError(f"音訊取樣率 {a_sr} 與專案 {sr} 不同，需要安裝 scipy 才能重新取樣") from exc
        g = gcd(int(a_sr), sr)
        x = resample_poly(x, sr // g, int(a_sr) // g, axis=1).astype(np.float32)
    return np.ascontiguousarray(x)


def load_audio(path: Path, sr: int) -> np.ndarray:
    """(2, n) float32，已轉成專案取樣率。"""
    return _load_cached(str(path), path.stat().st_mtime_ns, int(sr))


@lru_cache(maxsize=4)
def _transformed_cached(path: str, mtime_ns: int, sr: int, stretch: float, semitones: float, tune_json: str) -> np.ndarray:
    from .tune import scale_pcs, transform

    t = json.loads(tune_json)
    tune = {"strength": float(t["strength"]) / 100.0, "scale": scale_pcs(t.get("scale")), "skip": t.get("skip")} if t else None
    return transform(_load_cached(path, mtime_ns, sr), sr, stretch, semitones, tune)


@lru_cache(maxsize=8)
def _notes_cached(path: str, mtime_ns: int, sr: int) -> tuple[dict[str, float], ...]:
    from .tune import analyse

    return tuple(analyse(_load_cached(path, mtime_ns, sr), sr))


def clip_notes(c: dict[str, Any], project_dir: Path, sr: int) -> list[dict[str, Any]]:
    """片段範圍內偵測到的音（n＝整個來源檔的音序號，從 1 起；t0／t1＝原檔秒數；skip＝不修）。"""
    from .tune import is_skipped

    p = Path(project_dir) / c["file"]
    a = float(c["src_offset_s"])
    b = a + float(c["length_s"]) / _st(c)
    skip = (c.get("tune") or {}).get("skip") or []
    return [{"n": i, **nt, "skip": is_skipped(nt, skip)} for i, nt in enumerate(_notes_cached(str(p), p.stat().st_mtime_ns, int(sr)), 1)
            if nt["t1"] > a and nt["t0"] < b]


def load_clip_source(c: dict[str, Any], path: Path, sr: int) -> np.ndarray:
    """整個來源檔套用伸縮／移調／修音之後的樣子；都沒設定時就是原檔。"""
    if not (c.get("stretch") or c.get("semitones") or c.get("tune")):
        return load_audio(path, sr)
    return _transformed_cached(str(path), path.stat().st_mtime_ns, int(sr), _st(c), float(c.get("semitones", 0.0)),
                               json.dumps(c.get("tune"), sort_keys=True))


def render_audio_track(track: dict[str, Any], project_dir: Path, sr: int, n_samples: int) -> np.ndarray:
    """把軌上所有片段擺進 (2, n_samples) float32 緩衝（重疊相加；超出專案長度的部分截掉）。"""
    out = np.zeros((2, n_samples), dtype=np.float32)
    for c in track.get("clips") or []:
        path = Path(project_dir) / c["file"]
        if not path.is_file():
            raise EditError(f"找不到音訊檔：{c['file']}（專案資料夾 {project_dir}）")
        src = load_clip_source(c, path, sr)
        o = int(round(float(c["src_offset_s"]) * _st(c) * sr))
        n = int(round(float(c["length_s"]) * sr))
        seg = src[:, o : o + n].copy()
        n = seg.shape[1]
        if n == 0:
            continue
        seg *= np.float32(10.0 ** (float(c["gain_db"]) / 20.0))
        fi = min(n, int(round(float(c["fade_in_s"]) * sr)))
        fo = min(n, int(round(float(c["fade_out_s"]) * sr)))
        if fi > 0:
            seg[:, :fi] *= np.linspace(0.0, 1.0, fi, endpoint=False, dtype=np.float32)
        if fo > 0:
            seg[:, n - fo :] *= np.linspace(1.0, 0.0, fo, endpoint=False, dtype=np.float32)
        s0 = int(round(float(c["start"]) * sr))
        e0 = min(n_samples, s0 + n)
        if e0 > s0:
            out[:, s0:e0] += seg[:, : e0 - s0]
    return out


# ───────────── 波形峰值（給介面畫圖） ─────────────
@lru_cache(maxsize=64)
def _peaks_cached(path: str, mtime_ns: int, samples_per_bin: int) -> np.ndarray:
    arr, _ = sf.read(path, always_2d=True, dtype="float32")
    mono = arr.mean(axis=1)
    n_bins = -(-mono.size // samples_per_bin)
    pad = n_bins * samples_per_bin - mono.size
    if pad:
        mono = np.concatenate([mono, np.repeat(mono[-1:], pad)])
    m = mono.reshape(n_bins, samples_per_bin)
    out = np.stack([m.min(axis=1), m.max(axis=1)], axis=1)
    out.setflags(write=False)
    return out


def waveform_peaks(path: str | Path, samples_per_bin: int = 512) -> np.ndarray:
    """回傳 shape (bins, 2) 的 float32（每格 [min, max]，聲道平均後、來源檔原取樣率）；依 (路徑, 修改時間, 格寬) 快取，唯讀。"""
    p = Path(path)
    return _peaks_cached(str(p), p.stat().st_mtime_ns, max(1, int(samples_per_bin)))
