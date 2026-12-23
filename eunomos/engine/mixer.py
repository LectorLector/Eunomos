"""混音匯流排引擎。

不做頻譜匹配 EQ，不在單軌上加淡入；音量＝原生相對平衡＋群組增益＋單軌增益。
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .dsp import (
    apply_ms_widen,
    compute_auto_center_pan,
    corr,
    high_shelf,
    low_shelf,
    pan_stereo,
    peq,
)
from .measure import lufs
from .fxchain import FxContext, audible_map, process_track, render_buses, track_uses_u3, with_keys
from .plugin_host import PluginHost


def _fast_lr_and_corr(
    x: np.ndarray,
    gain_l: float = 1.0,
    gain_r: float = 1.0,
) -> tuple[float, float | None]:
    """單次分塊掃描同時計算（含聲道增益後）有聲區間 L-R (dB) 與立體聲相位相關係數。"""
    l_ch = x[0]
    r_ch = x[1]
    n = l_ch.shape[0]
    gl = abs(float(gain_l))
    gr = abs(float(gain_r))
    thr_cl = np.float32(1e-5 / max(gl, 1e-12))
    thr_cr = np.float32(1e-5 / max(gr, 1e-12))
    thr_ll = np.float32(1e-4 / max(gl, 1e-12))
    thr_lr = np.float32(1e-4 / max(gr, 1e-12))

    cnt_lr = 0
    sum_ll_lr = 0.0
    sum_rr_lr = 0.0
    cnt_c = 0
    sum_l = 0.0
    sum_r = 0.0
    sum_ll = 0.0
    sum_rr = 0.0
    sum_lr = 0.0
    chunk = 262144
    for i in range(0, n, chunk):
        la = l_ch[i : i + chunk]
        ra = r_ch[i : i + chunk]
        m_len = la.shape[0]
        ala = np.abs(la)
        ara = np.abs(ra)

        m_c = (ala > thr_cl) | (ara > thr_cr)
        c_c = int(m_c.sum())
        if c_c == m_len:
            cnt_c += c_c
            sum_l += float(la.sum(dtype=np.float64))
            sum_r += float(ra.sum(dtype=np.float64))
            ll_v = float(np.dot(la, la))
            rr_v = float(np.dot(ra, ra))
            sum_ll += ll_v
            sum_rr += rr_v
            sum_lr += float(np.dot(la, ra))
        elif c_c > 0:
            lv = la[m_c]
            rv = ra[m_c]
            cnt_c += c_c
            sum_l += float(lv.sum(dtype=np.float64))
            sum_r += float(rv.sum(dtype=np.float64))
            sum_ll += float(np.dot(lv, lv))
            sum_rr += float(np.dot(rv, rv))
            sum_lr += float(np.dot(lv, rv))

        m_lr = (ala > thr_ll) | (ara > thr_lr)
        c_lr = int(m_lr.sum())
        if c_lr == m_len:
            cnt_lr += c_lr
            if c_c == m_len:
                sum_ll_lr += ll_v
                sum_rr_lr += rr_v
            else:
                sum_ll_lr += float(np.dot(la, la))
                sum_rr_lr += float(np.dot(ra, ra))
        elif c_lr > 0:
            lv2 = la[m_lr]
            rv2 = ra[m_lr]
            cnt_lr += c_lr
            sum_ll_lr += float(np.dot(lv2, lv2))
            sum_rr_lr += float(np.dot(rv2, rv2))

    if cnt_lr > 0:
        l_pow = (sum_ll_lr / cnt_lr) * (gl * gl)
        r_pow = (sum_rr_lr / cnt_lr) * (gr * gr)
        lr = round(float(10.0 * np.log10(max(l_pow, 1e-20) / max(r_pow, 1e-20))), 2)
    else:
        lr = 0.0

    c_val: float | None = None
    if cnt_c > 10:
        num = cnt_c * sum_lr - sum_l * sum_r
        den_l = max(cnt_c * sum_ll - sum_l * sum_l, 0.0)
        den_r = max(cnt_c * sum_rr - sum_r * sum_r, 0.0)
        den = float(np.sqrt(den_l * den_r))
        if den > 1e-30:
            sign = 1.0 if (gain_l * gain_r) >= 0.0 else -1.0
            c_val = round(float(np.clip(sign * num / den, -1.0, 1.0)), 3)

    return lr, c_val


def _track_balance_sig(tr: dict[str, Any], g_db: float, auto_blocks: list[dict[str, Any]]) -> str:
    """為單軌的平衡/相關度快取產生確定性簽章。"""
    tid = tr["id"]
    tmix = tr["mix"]
    auto_for_t = [
        {
            "w": b.get("window_s"),
            "g": (b.get("gain_db") or {}).get(tid),
            "s": (b.get("low_shelf") or {}).get(tid),
        }
        for b in auto_blocks
        if tid in (b.get("gain_db") or {}) or tid in (b.get("low_shelf") or {})
    ]
    payload = {
        "eq": tmix.get("eq"),
        "pan": tmix.get("pan"),
        "pac": tmix.get("pan_after_center"),
        "side": tmix.get("side_db"),
        "smc": tmix.get("side_min_corr"),
        "fx": tr.get("fx"),
        "lanes": tr.get("lanes"),
        "g": round(g_db, 4),
        "auto": auto_for_t,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _apply_eq_chain(x: np.ndarray, eq_list: list[dict[str, Any]], sr: int) -> np.ndarray:
    out = x
    for eq_band in eq_list:
        etype = eq_band["type"]
        if etype == "peak":
            out = peq(out, eq_band["freq_hz"], eq_band["gain_db"], eq_band["q"], sr)
        elif etype == "low_shelf":
            out = low_shelf(out, eq_band["freq_hz"], eq_band["gain_db"], eq_band["q"], sr)
        elif etype == "high_shelf":
            out = high_shelf(out, eq_band["freq_hz"], eq_band["gain_db"], eq_band["q"], sr)
    return out


def _apply_auto_slice(
    x: np.ndarray,
    sr: int,
    win: tuple[float, float, float, float],
    sh_cfg: dict[str, Any] | None,
    gdb_auto: float | None,
) -> np.ndarray:
    """只在自動化視窗 [a0, b1] 內套用低架濾波與增益包絡（視窗外完全為 0 變動）。"""
    n = x.shape[1]
    a0, a1, b0, b1 = win
    i0 = max(0, int(np.floor(a0 * sr)))
    i1 = min(n, int(np.ceil(b1 * sr)) + 1)
    if i1 <= i0:
        return x

    out = x.copy()
    tt = np.arange(i0, i1, dtype=np.float64) / float(sr)
    env = np.clip(np.minimum((tt - a0) / (a1 - a0), (b1 - tt) / (b1 - b0)), 0.0, 1.0)
    env_f32 = (0.5 - 0.5 * np.cos(np.pi * env)).astype(np.float32)

    if sh_cfg is not None:
        pre = max(0, i0 - int(0.25 * sr))
        sh_full = low_shelf(
            out[:, pre:i1],
            sh_cfg["freq_hz"],
            sh_cfg["gain_db"],
            sh_cfg.get("q", 0.707),
            sr,
        )
        sh_seg = sh_full[:, i0 - pre :]
        out[:, i0:i1] = out[:, i0:i1] + env_f32 * (sh_seg - out[:, i0:i1])

    if gdb_auto is not None:
        gain_env = np.power(np.float32(10.0), env_f32 * np.float32(float(gdb_auto) / 20.0))
        out[:, i0:i1] *= gain_env

    return out


def mix_stems(
    stems: dict[str, np.ndarray],
    recipe: dict[str, Any],
    reverb_host: PluginHost,
    sr: int,
    n_samples: int,
    stem_lufs_cache: dict[str, tuple[str, float, float]] | None = None,
    stem_balance_cache: dict[str, tuple[str, float, float | None]] | None = None,
    stem_eq_cache: dict[str, tuple[str, np.ndarray]] | None = None,
    fx_ctx: FxContext | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """執行完整混音層並回傳 (mix_stereo, mix_log_dict)。

    結合平行 EQ 處理＋快取、自動化視窗切片處理、預配置緩衝雙聲道平行 BLAS 匯流排加總，
    確保 3 分鐘 20 軌重混低記憶體且高速完成，同時維持殘差遠優於 -90 dBFS。
    """
    track_cfg = {t["id"]: t for t in recipe["tracks"]}
    aud = audible_map(recipe)  # U3：靜音／獨奏（舊專案全為 True）
    group_gains = recipe["mix"]["group_gains_db"]
    log: dict[str, Any] = {
        "stems": {},
        "stem_balance": {},
    }

    auto_blocks = recipe.get("automation") or []
    auto_logs: list[dict[str, Any]] = []
    for blk in auto_blocks:
        win = tuple(float(v) for v in blk["window_s"])
        auto_logs.append(
            {
                "id": blk.get("id", "auto"),
                "window_s": list(win),
                "gain_dB": blk.get("gain_db") or {},
                "low_shelf": blk.get("low_shelf") or {},
                "curve": "升餘弦",
            }
        )
    if auto_logs:
        log["automation"] = auto_logs[0] if len(auto_logs) == 1 else auto_logs

    fx_ctx = with_keys(fx_ctx, stems)
    # 預先標準化各軌輸入並平行執行需要計算的靜態 EQ
    prepared: dict[str, np.ndarray] = {}
    eq_jobs: list[tuple[str, str, np.ndarray, list[dict[str, Any]]]] = []
    for tid, tr in track_cfg.items():
        if tid not in stems or not aud.get(tid, True):
            continue
        x = np.asarray(stems[tid], dtype=np.float32)
        if x.shape[1] < n_samples:
            x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
        elif x.shape[1] > n_samples:
            x = x[:, :n_samples]

        eq_list = tr["mix"].get("eq") or []
        if eq_list:
            eq_sig = json.dumps(eq_list, sort_keys=True) + f":{n_samples}:{sr}"
            if stem_eq_cache is not None and tid in stem_eq_cache and stem_eq_cache[tid][0] == eq_sig:
                prepared[tid] = stem_eq_cache[tid][1]
            else:
                eq_jobs.append((tid, eq_sig, x, eq_list))
        else:
            prepared[tid] = x

    if eq_jobs:
        if len(eq_jobs) >= 2 and n_samples >= 262144:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    (tid, eq_sig, pool.submit(_apply_eq_chain, x_in, eq_list, sr))
                    for tid, eq_sig, x_in, eq_list in eq_jobs
                ]
                for tid, eq_sig, fut in futs:
                    x_eq = fut.result()
                    prepared[tid] = x_eq
                    if stem_eq_cache is not None:
                        stem_eq_cache[tid] = (eq_sig, x_eq)
        else:
            for tid, eq_sig, x_in, eq_list in eq_jobs:
                x_eq = _apply_eq_chain(x_in, eq_list, sr)
                prepared[tid] = x_eq
                if stem_eq_cache is not None:
                    stem_eq_cache[tid] = (eq_sig, x_eq)

    bus_items: list[tuple[np.ndarray, float, float, float, float]] = []
    wet_per_track: dict[str, float] = {}
    pending_bal: list[tuple[str, str, np.ndarray, float, float]] = []
    bus_sources: list[tuple[dict[str, Any], np.ndarray, np.ndarray, float]] = []

    for tid, tr in track_cfg.items():
        if tid not in prepared:
            continue
        x = prepared[tid]
        tmix = tr["mix"]

        pan_spec = tmix.get("pan", 0.0)
        if pan_spec == "center":
            offset = float(tmix.get("pan_after_center", 0.0))
            pan_val, lr_db = compute_auto_center_pan(x, after_center=offset)
            log.setdefault("auto_pan", {})[tid] = {
                "stem_L_minus_R_dB": lr_db,
                "pan": round(pan_val, 3),
                "after_center_offset": offset,
            }
        else:
            pan_val = float(pan_spec)
        new_feat = track_uses_u3(tr)
        if "pan" in (tr.get("lanes") or {}):
            pan_val = 0.0  # U3：聲像車道取代靜態 pan

        side_db = tmix.get("side_db")
        has_auto = any(
            tid in (b.get("low_shelf") or {}) or tid in (b.get("gain_db") or {})
            for b in auto_blocks
        )
        need_materialize_pan = (side_db is not None) or has_auto or new_feat

        if need_materialize_pan:
            x = pan_stereo(x, pan_val)
            pan_l, pan_r = 1.0, 1.0
        else:
            if pan_val == 0.0:
                pan_l, pan_r = 1.0, 1.0
            else:
                ang = (pan_val + 1.0) * np.pi / 4.0
                pan_l = float(np.cos(ang) * np.sqrt(2.0))
                pan_r = float(np.sin(ang) * np.sqrt(2.0))

        if side_db is not None:
            min_corr = float(tmix.get("side_min_corr", 0.5))
            x, ms_info = apply_ms_widen(x, float(side_db), min_corr=min_corr)
            log.setdefault("ms_widen", {})[tid] = ms_info

        if has_auto:
            for blk in auto_blocks:
                sh_cfg = (blk.get("low_shelf") or {}).get(tid)
                gdb_auto = (blk.get("gain_db") or {}).get(tid)
                if sh_cfg is not None or gdb_auto is not None:
                    win = tuple(float(v) for v in blk["window_s"])
                    x = _apply_auto_slice(x, sr, win, sh_cfg, gdb_auto)  # type: ignore[arg-type]

        x_pre = x
        if new_feat:
            x, x_pre = process_track(x, tr, sr, fx_ctx)

        grp = tr.get("group", "orchestra")
        g_db = float(group_gains.get(grp, 0.0)) + float(tmix.get("extra_db", 0.0))
        g_lin = float(10.0 ** (g_db / 20.0))
        w = float(tmix.get("wet", 0.0))
        wet_per_track[tid] = w

        gl = pan_l * g_lin
        gr = pan_r * g_lin
        dry = 0.0 if tr.get("out") else 1.0 - w  # 有 out 的軌：乾聲走匯流排
        bus_items.append((x, dry * gl, dry * gr, w * gl, w * gr))
        if tr.get("sends") or tr.get("out"):
            bus_sources.append((tr, x, x_pre, g_lin))

        lufs_sig = f"{_track_balance_sig(tr, 0.0, auto_blocks)}:{n_samples}"
        cached = (stem_lufs_cache or {}).get(tid)
        if cached is not None and cached[0] == lufs_sig:
            _, raw_lufs, raw_peak = cached
        else:
            x_for_lufs = pan_stereo(x, pan_val) if (not need_materialize_pan and pan_val != 0.0) else x
            raw_lufs = round(float(lufs(x_for_lufs, sr)), 2)
            raw_peak = round(float(20.0 * np.log10(float(np.max(np.abs(x_for_lufs), initial=0.0)) + 1e-12)), 2)
            if stem_lufs_cache is not None:
                stem_lufs_cache[tid] = (lufs_sig, raw_lufs, raw_peak)

        log["stems"][tid] = {
            "stem_LUFS_raw": raw_lufs,
            "stem_peak_dBFS_raw": raw_peak,
            "gain_dB": round(g_db, 2),
            "wet": w,
            "pan": tmix.get("pan", 0.0),
            "side_dB": tmix.get("side_db"),
            "eq": tmix.get("eq") or None,
        }

        bal_sig = _track_balance_sig(tr, g_db, auto_blocks)
        if stem_balance_cache is not None and tid in stem_balance_cache and stem_balance_cache[tid][0] == bal_sig:
            _, lr, c_val = stem_balance_cache[tid]
            log["stem_balance"][tid] = {"L_minus_R_dB": lr, "corr": c_val}
        else:
            pending_bal.append((tid, bal_sig, x, gl, gr))

    # 預配置緩衝雙聲道平行 BLAS SGEMM 匯流排加總（零重複 np.stack 配置）
    dry_sum = np.zeros((2, n_samples), dtype=np.float32)
    send = np.zeros((2, n_samples), dtype=np.float32)
    if bus_items:
        k_tracks = len(bus_items)
        chunk = 131072

        def _sum_channel(ch: int, weights: np.ndarray) -> None:
            mat = np.empty((k_tracks, min(chunk, max(1, n_samples))), dtype=np.float32)
            for i in range(0, n_samples, chunk):
                j = min(n_samples, i + chunk)
                m = j - i
                view = mat[:, :m]
                for idx, it in enumerate(bus_items):
                    view[idx] = it[0][ch, i:j]
                res = weights @ view
                dry_sum[ch, i:j] = res[0]
                send[ch, i:j] = res[1]

        w_l = np.array([[it[1], it[3]] for it in bus_items], dtype=np.float32).T
        w_r = np.array([[it[2], it[4]] for it in bus_items], dtype=np.float32).T
        if n_samples >= 262144:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fl = pool.submit(_sum_channel, 0, w_l)
                fr = pool.submit(_sum_channel, 1, w_r)
                fl.result()
                fr.result()
        else:
            _sum_channel(0, w_l)
            _sum_channel(1, w_r)

    if pending_bal:
        if len(pending_bal) >= 4 and n_samples >= 262144:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    (tid, bal_sig, pool.submit(_fast_lr_and_corr, x_arr, gl_v, gr_v))
                    for tid, bal_sig, x_arr, gl_v, gr_v in pending_bal
                ]
                for tid, bal_sig, fut in futs:
                    lr, c_val = fut.result()
                    if stem_balance_cache is not None:
                        stem_balance_cache[tid] = (bal_sig, lr, c_val)
                    log["stem_balance"][tid] = {"L_minus_R_dB": lr, "corr": c_val}
        else:
            for tid, bal_sig, x_arr, gl_v, gr_v in pending_bal:
                lr, c_val = _fast_lr_and_corr(x_arr, gain_l=gl_v, gain_r=gr_v)
                if stem_balance_cache is not None:
                    stem_balance_cache[tid] = (bal_sig, lr, c_val)
                log["stem_balance"][tid] = {"L_minus_R_dB": lr, "corr": c_val}

    rev_cfg = recipe["reverb"]
    wet, rt_measured = reverb_host.render_reverb(
        send,
        sample_rate=sr,
        rt60_s=float(rev_cfg["rt60_s"]),
        predelay_ms=float(rev_cfg["predelay_ms"]),
        lowcut_hz=float(rev_cfg["lowcut_hz"]),
        highcut_hz=float(rev_cfg["highcut_hz"]),
    )
    wet_f32 = wet if wet.dtype == np.float32 else wet.astype(np.float32)
    if rev_cfg.get("energy_match_send", True):
        def _mean_sq_f64(arr: np.ndarray) -> float:
            acc = 0.0
            step = 262144
            for i in range(0, arr.shape[1], step):
                blk = arr[:, i : i + step].astype(np.float64)
                acc += float(np.sum(blk * blk))
            return acc / max(arr.size, 1)

        send_energy = _mean_sq_f64(send)
        wet_energy = _mean_sq_f64(wet_f32)
        scale = np.float32(np.sqrt(send_energy / max(wet_energy, 1e-20)))
        wet_f32 *= scale

    log["shared_reverb"] = {
        "reverb": "內建空間（全部軌共用）",
        "rt60_s": rt_measured,
        "wet_per_track": wet_per_track,
        "wet_corr": corr(wet_f32),
    }
    dry_sum += wet_f32
    bus_out = render_buses(recipe, bus_sources, sr, fx_ctx) if bus_sources else None
    if bus_out is not None:
        dry_sum += bus_out
    return dry_sum, log


def track_loudness(stems_log: dict[str, dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """每軌推桿後（母帶增益前）的響度與峰值；`est_vs_rest_LU`＝該軌響度減其餘各軌能量相加，是估計值（不計遮蔽與相位）。靜音軌為 null。"""
    lin = {t: 10.0 ** ((s["stem_LUFS_raw"] + s["gain_dB"]) / 10.0) for t, s in stems_log.items() if np.isfinite(s["stem_LUFS_raw"])}
    out: dict[str, dict[str, float | None]] = {}
    for t, s in stems_log.items():
        rest = sum(v for k, v in lin.items() if k != t)
        out[t] = {
            "LUFS": round(s["stem_LUFS_raw"] + s["gain_dB"], 2) if t in lin else None,
            "peak_dBFS": round(s["stem_peak_dBFS_raw"] + s["gain_dB"], 2) if s["stem_peak_dBFS_raw"] > -200.0 else None,
            "est_vs_rest_LU": round(float(10.0 * np.log10(lin[t] / rest)), 2) if t in lin and rest > 0 else None,
        }
    return out
