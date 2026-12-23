"""無頭渲染與混音管線（Headless Engine Pipeline）。

串接 MIDI 讀取、拆軌、快取與子行程分軌渲染、混音總線、母帶處理、量測與掉音檢查。
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from eunomos.files import NO_WINDOW, safe_name
from eunomos.speak import tr
from eunomos.recipe import validate_recipe

from .cache import StemCache, compute_stem_cache_key, hash_file_or_label
from .master import apply_linear_gain_master
from .measure import check_dropouts, ebur128, measure_sections, verify_rendered_stem
from .midi_io import Control, NoteTuple, build_midi_events, check_pitch_range, held_by_pedal, load_midi, split_long
from .mixer import mix_stems
from .fxchain import FxContext
from .plugin_host import FakePluginHost, PedalboardPluginHost, PluginHost
from .sampler import SAMPLER_VERSION, render_sampler, sample_files
from .soundfont import SOUNDFONT_VERSION, SoundFontError, render_soundfont
from .synth import SYNTH_VERSION, render_synth
from .worker import WorkerResult, render_stem_in_subprocess
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.assets.config import get_soundfont, get_tool, resolve_vst3_plugin


def resolve_state_file(state_file: str | None, project_dir: Path, presets_dir: str | Path | None) -> Path | None:
    """VST3 狀態檔：絕對路徑直接用；相對路徑先找專案資料夾，再找共用預設目錄。"""
    if not state_file:
        return None
    p = Path(state_file)
    if p.is_absolute():
        return p if p.is_file() else None
    for base in (project_dir, Path(presets_dir) if presets_dir else None):
        if base is not None and (base / p).is_file():
            return base / p
    return None


@dataclass
class RenderPlanItem:
    """一條 VST3 樂器軌。"""

    track_id: str
    plugin: str
    notes: list[NoteTuple]
    cc1: list[tuple[float, int]] | None
    transpose: int
    params: dict[str, Any]
    state_file: str | None = None
    probe_note: int | None = None
    ctrl: list[Control] = field(default_factory=list)


def _read_stem_wav(path: Path, n_samples: int) -> np.ndarray:
    arr, _ = sf.read(str(path), always_2d=True, dtype="float32")
    x = arr.T
    if x.shape[1] < n_samples:
        x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
    return x[:, :n_samples]


def read_audio(path: Path, sr: int, n_samples: int) -> np.ndarray:
    """使用者的音訊檔：轉成雙聲道、專案取樣率、整首長度。"""
    arr, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
    x = arr.T[:2] if arr.shape[1] > 1 else np.vstack([arr.T, arr.T])
    if int(file_sr) != sr:
        g = gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g, axis=1)
    if x.shape[1] < n_samples:
        x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
    return x[:, :n_samples]


def track_notes(tr: dict[str, Any], midi_tracks: dict[str, dict[str, Any]]) -> list[NoteTuple]:
    return sorted(n for name in tr["source_tracks"] if name in midi_tracks for n in midi_tracks[name]["notes"])


def _track_cc1(tr: dict[str, Any], midi_tracks: dict[str, dict[str, Any]]) -> list[tuple[float, int]] | None:
    source = midi_tracks.get(tr["source_tracks"][0])
    return source["cc1"] if tr.get("use_cc1") and source else None


def _track_ctrl(tr: dict[str, Any], midi_tracks: dict[str, dict[str, Any]]) -> list[Control]:
    """這一軌的控制器事件。CC1 已經當作漸強漸弱用的時候就不重複送。"""
    out = [c for name in tr["source_tracks"] if name in midi_tracks for c in midi_tracks[name].get("ctrl", [])]
    return sorted((c for c in out if not (tr.get("use_cc1") and c[1] == 1)), key=lambda c: c[0])


def build_render_plan(recipe: dict[str, Any], midi_tracks: dict[str, dict[str, Any]]) -> list[RenderPlanItem]:
    """要用插件渲染的軌。"""
    items: list[RenderPlanItem] = []
    for tr in recipe["tracks"]:
        notes = track_notes(tr, midi_tracks) if tr["instrument_type"] == "vst3" else []
        if not notes:
            continue
        v = tr.get("vst3") or {}
        items.append(RenderPlanItem(
            track_id=tr["id"], plugin=str(v.get("plugin") or ""), notes=notes, cc1=_track_cc1(tr, midi_tracks), ctrl=_track_ctrl(tr, midi_tracks),
            transpose=int(v.get("transpose", 0)), params=dict(v.get("params") or {}),
            state_file=str(v["state_file"]) if v.get("state_file") else None,
            probe_note=int(v["probe_note"]) if v.get("probe_note") is not None else None,
        ))
    return items


def out_of_range(recipe: dict[str, Any], midi_tracks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """內附樂器彈到音域以外的音。"""
    out: list[dict[str, Any]] = []
    for tr in recipe["tracks"]:
        inst = INSTRUMENTS.get(str(tr.get("sound") or "")) if tr["instrument_type"] == "sound" else None
        if inst is not None:
            out += [{"track": tr["id"], "sound": inst.key, **v}
                    for v in check_pitch_range(track_notes(tr, midi_tracks), (inst.low, inst.high))]
    return out


def _render_sound(
    tr: dict[str, Any], notes: list[NoteTuple], cc1: list[tuple[float, int]] | None, ctrl: list[Control], dur: float, sr: int, host_kind: str
) -> np.ndarray:
    inst = INSTRUMENTS.get(str(tr.get("sound") or ""))
    if inst is None:
        raise SoundFontError(f"沒有「{tr.get('sound')}」這個內附樂器（軌道 {tr['id']}）")
    if host_kind == "fake":
        return FakePluginHost().render_instrument(inst.key, build_midi_events(notes, cc1=cc1, end_time_s=dur, ctrl=ctrl), dur, sr)
    cc = sorted([(t, 11, v) for t, v in cc1 or []] + ctrl, key=lambda c: c[0])  # 內附音源用 CC11 控制漸強漸弱
    return render_soundfont(
        [(n[0], n[1], n[2], n[3]) for n in notes], inst.program, dur, sr,
        get_tool("fluidsynth") or Path("fluidsynth"), get_soundfont(), cc,
    )


def render_stems_cached(
    recipe: dict[str, Any],
    midi_path: str | Path,
    cache_dir: str | Path,
    work_dir: str | Path,
    presets_dir: str | Path | None = None,
    host_kind: str = "fake",
    fail_preset_names: list[str] | None = None,
    max_retries: int = 4,
    enable_split_long: bool = True,
    verify_stems: bool = True,
    verify_retries: int = 2,
    silent_preset_names: list[str] | None = None,
    silent_once_preset_names: list[str] | None = None,
    progress_cb: Any | None = None,
    cancel_event: Any | None = None,
    vst3_instruments: dict[str, str] | None = None,
    project_dir: str | Path | None = None,
) -> dict[str, Any]:
    """第一層：執行含快取與子行程隔離的乾聲分軌渲染。"""
    validate_recipe(recipe)
    sr = int(recipe["project"]["sample_rate"])
    tail_s = float(recipe["project"]["tail_s"])
    midi_tracks, length_s, tmap = load_midi(midi_path)
    clip_end_s = max((float(c["start"]) + float(c["length_s"]) for t in recipe["tracks"] for c in t.get("clips") or []), default=0.0)
    dur = float(np.ceil(max(length_s, clip_end_s) + tail_s))  # 音訊片段超出 MIDI 長度時以片段結尾為準
    n_samples = int(dur * sr)

    cache = StemCache(cache_dir)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    plugin_ver = FakePluginHost.host_version if host_kind == "fake" else PedalboardPluginHost.host_version
    plan_items = build_render_plan(recipe, midi_tracks)
    worker_results: list[WorkerResult] = []
    substem_paths: dict[str, Path] = {}
    substem_notes: dict[str, list[NoteTuple]] = {}
    rendered_count = 0
    cache_hits = 0

    # 1. 內附音源：每軌是獨立的播放行程，可以同時做
    jobs = []
    for tr in recipe["tracks"]:
        notes = track_notes(tr, midi_tracks) if tr["instrument_type"] == "sound" else []
        if not notes:
            continue
        cc1, ctrl = _track_cc1(tr, midi_tracks), _track_ctrl(tr, midi_tracks)
        key = compute_stem_cache_key(
            build_midi_events(notes, cc1=cc1, end_time_s=length_s + 0.01, ctrl=ctrl), str(tr.get("sound")),
            SOUNDFONT_VERSION if host_kind != "fake" else FakePluginHost.host_version, {}, sr, dur,
        )
        substem_notes[tr["id"]] = notes
        hit = cache.lookup(tr["id"], key)
        if hit is not None:
            substem_paths[tr["id"]] = hit
            cache_hits += 1
        else:
            jobs.append((tr, notes, cc1, ctrl, cache.path_for(tr["id"], key)))
    total_items = len(plan_items) + len(jobs)
    done_items = 0
    with ThreadPoolExecutor(3) as pool:
        waiting = {pool.submit(_render_sound, tr, notes, cc1, ctrl, dur, sr, host_kind): (tr, out) for tr, notes, cc1, ctrl, out in jobs}
        for fut in as_completed(waiting):
            if cancel_event is not None and cancel_event.is_set():
                pool.shutdown(cancel_futures=True)
                raise RuntimeError("使用者已取消渲染作業。")
            tr, out = waiting[fut]
            sf.write(str(out), fut.result().T, sr, subtype="FLOAT")
            substem_paths[tr["id"]] = out
            rendered_count += 1
            done_items += 1
            if progress_cb is not None:
                progress_cb(done_items, total_items, f"「{tr['id']}」的聲音好了")

    # 2. 內建取樣器與合成器（本行程渲染）
    sampler_paths: dict[str, Path] = {}
    pdir = Path(project_dir) if project_dir is not None else Path(midi_path).parent
    for tr in recipe["tracks"]:
        kind = tr["instrument_type"]
        if kind not in ("sampler", "synth"):
            continue
        ctrl = _track_ctrl(tr, midi_tracks)
        s_notes = held_by_pedal(track_notes(tr, midi_tracks), ctrl)
        if not s_notes:
            continue
        cfg = tr.get(kind) or {}
        files = {f: hash_file_or_label(pdir / f) for f in sample_files(cfg)} if kind == "sampler" else {}
        s_key = compute_stem_cache_key(
            build_midi_events(s_notes, end_time_s=length_s + 0.01, ctrl=ctrl),
            kind, SAMPLER_VERSION if kind == "sampler" else SYNTH_VERSION, {"cfg": cfg, "files": files}, sr, dur,
        )
        cached = cache.lookup(tr["id"], s_key)
        if cached is None:
            cached = cache.path_for(tr["id"], s_key)
            audio = render_sampler(cfg, s_notes, pdir, sr, dur) if kind == "sampler" else render_synth(cfg, s_notes, sr, dur, ctrl)
            sf.write(str(cached), audio.T, sr, subtype="FLOAT")
            rendered_count += 1
        else:
            cache_hits += 1
        sampler_paths[tr["id"]] = cached

    # 3. VST3 樂器（各自獨立子行程 + 渲染後靜音／掉音驗證 + 自動重試 + 快取命中驗證）
    silent_set = set(silent_preset_names or [])
    silent_once_set = set(silent_once_preset_names or [])
    for item in plan_items:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("使用者已取消渲染作業。")
        done_items += 1
        if progress_cb is not None:
            progress_cb(done_items, max(1, total_items), f"正在處理分軌 {item.track_id}（{done_items}/{total_items}）")

        # 解析插件路徑與狀態檔（狀態檔相對專案資料夾，其次自己存的音色）
        preset_file = resolve_state_file(item.state_file, Path(midi_path).parent, presets_dir)
        if item.state_file and preset_file is None:
            raise FileNotFoundError(f"找不到軌道 {item.track_id} 的 VST3 狀態檔：{item.state_file}")
        plugin_path: Path | str | None = item.plugin if host_kind == "fake" else resolve_vst3_plugin(item.plugin, vst3_instruments)
        if plugin_path is None:
            raise FileNotFoundError(f"找不到軌道 {item.track_id} 的 VST3 樂器「{item.plugin}」：請在設定裡掃描或指定插件資料夾")
        preset_hash = "|".join(
            (hash_file_or_label(preset_file or f"vst3:{item.plugin}"), hash_file_or_label(f"plugin:{Path(str(plugin_path)).name}"))
        )

        lanes: list[tuple[str, list[NoteTuple]]]
        if enable_split_long and any((nt[1] - nt[0]) > 12.0 for nt in item.notes):
            ev_lane, od_lane = split_long(item.notes)
            lanes = [(f"{item.track_id}_even", ev_lane)]
            if od_lane:
                lanes.append((f"{item.track_id}_odd", od_lane))
        else:
            lanes = [(item.track_id, item.notes)]

        lane_paths: list[Path] = []
        all_lanes_ok = True
        for lane_name, lane_notes in lanes:
            if not lane_notes:
                continue
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("使用者已取消渲染作業。")
            ev = build_midi_events(lane_notes, cc1=item.cc1, ctrl=item.ctrl, transpose=item.transpose, end_time_s=length_s + 0.01)
            ckey = compute_stem_cache_key(ev, preset_hash, plugin_ver, item.params, sr, dur)
            cached = cache.lookup(lane_name, ckey)
            if cached is not None and verify_stems:
                v_ok, _v_reason, _ = verify_rendered_stem(cached, lane_notes, stem_name=lane_name, sr=sr)
                if not v_ok:
                    # 快取檔已損毀或為靜音：刪除後強制重渲
                    cached.unlink(missing_ok=True)
                    cached = None

            if cached is not None:
                lane_paths.append(cached)
                cache_hits += 1
                worker_results.append(
                    WorkerResult(stem_name=lane_name, ok=True, out_path=cached, attempts=0, from_cache=True)
                )
            else:
                target_out = cache.path_for(lane_name, ckey)
                probe_note = (
                    int(item.probe_note)
                    if item.probe_note is not None
                    else int(np.median([n[2] for n in lane_notes])) + item.transpose
                )
                max_verify_attempts = max(1, 1 + int(verify_retries))
                final_res: WorkerResult | None = None
                for v_try in range(1, max_verify_attempts + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("使用者已取消渲染作業。")
                    staging_out = work / f"_staging_{lane_name}_{ckey}_try{v_try}.wav"
                    staging_out.unlink(missing_ok=True)
                    force_silent = (
                        item.plugin in silent_set
                        or lane_name in silent_set
                        or (v_try == 1 and (item.plugin in silent_once_set or lane_name in silent_once_set))
                    )
                    res = render_stem_in_subprocess(
                        stem_name=lane_name,
                        out_path=staging_out,
                        work_dir=work,
                        events=ev,
                        duration_s=dur,
                        sample_rate=sr,
                        preset_path=preset_file or (item.plugin if host_kind == "fake" else None),
                        params=item.params,
                        probe_note=probe_note,
                        host_kind=host_kind,
                        vst3_path="::".join(x for x in (str(plugin_path), item.plugin.partition("::")[2]) if x),
                        fail_preset_names=fail_preset_names,
                        max_retries=max_retries,
                        force_silent=force_silent,
                        cancel_event=cancel_event,
                    )
                    if not res.ok or res.out_path is None:
                        staging_out.unlink(missing_ok=True)
                        final_res = res
                        break
                    if verify_stems:
                        v_ok, v_reason, _ = verify_rendered_stem(staging_out, lane_notes, stem_name=lane_name, sr=sr)
                        if not v_ok:
                            staging_out.unlink(missing_ok=True)
                            final_res = WorkerResult(
                                stem_name=lane_name,
                                ok=False,
                                out_path=None,
                                attempts=v_try,
                                error=f"渲染後分軌驗證失敗（第 {v_try}/{max_verify_attempts} 次）：{v_reason}",
                            )
                            continue
                    # 驗證通過才寫入正式快取路徑
                    target_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(staging_out), str(target_out))
                    final_res = WorkerResult(
                        stem_name=lane_name,
                        ok=True,
                        out_path=target_out,
                        attempts=v_try,
                        from_cache=False,
                    )
                    break

                assert final_res is not None
                worker_results.append(final_res)
                if final_res.ok and final_res.out_path is not None:
                    lane_paths.append(final_res.out_path)
                    rendered_count += 1
                else:
                    all_lanes_ok = False

        if all_lanes_ok and lane_paths:
            if len(lane_paths) == 1:
                substem_paths[item.track_id] = lane_paths[0]
            else:
                merged = sum(_read_stem_wav(p, n_samples) for p in lane_paths)
                merged_path = work / f"{item.track_id}_merged.wav"
                sf.write(str(merged_path), merged.T.astype(np.float32), sr, subtype="FLOAT")
                substem_paths[item.track_id] = merged_path
            substem_notes[item.track_id] = item.notes

    # 4. 每軌一條乾聲
    grouped_stems = {tid: _read_stem_wav(path, n_samples) for tid, path in {**substem_paths, **sampler_paths}.items()}
    for tr in recipe["tracks"]:
        if tr["instrument_type"] == "audio" and tr.get("audio_path") and Path(tr["audio_path"]).is_file():
            path = Path(tr["audio_path"])
            grouped_stems[tr["id"]] = read_audio(path, sr, n_samples)
            substem_paths[tr["id"]] = path
    substem_paths.update(sampler_paths)

    failed_stems = [r for r in worker_results if not r.ok]
    return {
        "stems": grouped_stems,
        "substem_paths": substem_paths,
        "substem_notes": substem_notes,
        "dur_s": dur,
        "n_samples": n_samples,
        "sample_rate": sr,
        "midi_len_s": length_s,
        "midi_sha1": hashlib.sha1(Path(midi_path).read_bytes()).hexdigest(),
        "tempo_map": tmap,
        "rendered_count": rendered_count,
        "cache_hits": cache_hits,
        "worker_results": worker_results,
        "failed_stems": failed_stems,
        "range_warnings": out_of_range(recipe, midi_tracks),
    }


def run_mix_and_master(
    stems: dict[str, np.ndarray],
    recipe: dict[str, Any],
    reverb_host: PluginHost,
    out_dir: str | Path,
    tempo_map: Any = None,
    export_wav: bool = True,
    export_mp3: bool = False,
    ffmpeg: str = "ffmpeg",
    fx_ctx: FxContext | None = None,
) -> dict[str, Any]:
    """第二層：執行混音、母帶、輸出檔案與量測。"""
    validate_recipe(recipe)
    sr = int(recipe["project"]["sample_rate"])
    n_samples = max((arr.shape[1] for arr in stems.values()), default=0)
    mix, mix_log = mix_stems(stems, recipe, reverb_host, sr, n_samples, fx_ctx=fx_ctx)

    mcfg = recipe["master"]
    mode = mcfg.get("mode", "linear_gain")
    if mode == "linear_gain":
        mastered, master_info = apply_linear_gain_master(
            mix,
            sr=sr,
            tp_target_dbtp=float(mcfg["tp_target_dbtp"]),
            tp_ceiling_dbtp=float(mcfg["tp_ceiling_dbtp"]),
            tail_trim_threshold_db=float(mcfg["tail_trim_threshold_db"]),
            tail_pad_s=float(mcfg["tail_pad_s"]),
            tail_fade_out_s=float(mcfg["tail_fade_out_s"]),
        )
    elif mode == "tp_limiter":
        from .tp_limiter import apply_tp_ceiling_mode

        mastered, master_info = apply_tp_ceiling_mode(
            mix,
            sr=sr,
            ceiling_dbtp=float(mcfg["tp_ceiling_dbtp"]),
            tail_trim_threshold_db=float(mcfg["tail_trim_threshold_db"]),
            tail_pad_s=float(mcfg["tail_pad_s"]),
            tail_fade_out_s=float(mcfg["tail_fade_out_s"]),
            target_lufs=mcfg.get("target_lufs"),
        )
    else:
        raise ValueError(f"不支援的母帶模式：{mode}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    name = safe_name(recipe["project"]["name"])
    wav_path: Path | None = None
    mp3_path: Path | None = None

    if export_wav:
        wav_path = out_path / f"{name}_{tr('母帶')}.wav"
        subtype = mcfg["exports"].get("wav_subtype", "PCM_24")
        sf.write(str(wav_path), mastered.T, sr, subtype=subtype)
        master_info["wav_ebur128"] = ebur128(wav_path, ffmpeg=ffmpeg)

    if export_mp3 and wav_path is not None:
        mp3_path = out_path / f"{name}_{tr('試聽')}.mp3"
        bitrate = mcfg["exports"].get("mp3_bitrate", "320k")
        subprocess.run(
            [
                str(ffmpeg),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                "-ar",
                str(sr),
                str(mp3_path),
            ],
            check=True,
            **NO_WINDOW,
        )
        master_info["mp3_ebur128"] = ebur128(mp3_path, ffmpeg=ffmpeg)

    sec_report = None
    if tempo_map is not None and recipe.get("sections"):
        max_bar = max(int(s["bar_end"]) for s in recipe["sections"])
        bt = tempo_map.bar_times(max_bar)
        sec_report = measure_sections(mastered, sr, bt, recipe["sections"])

    return {
        "mix": mix,
        "mastered": mastered,
        "mix_log": mix_log,
        "master_info": master_info,
        "sections_report": sec_report,
        "wav_path": wav_path,
        "mp3_path": mp3_path,
    }


def run_full_pipeline(
    recipe: dict[str, Any],
    midi_path: str | Path,
    cache_dir: str | Path,
    work_dir: str | Path,
    out_dir: str | Path,
    presets_dir: str | Path | None = None,
    host_kind: str = "fake",
    fail_preset_names: list[str] | None = None,
    max_retries: int = 4,
    export_wav: bool = True,
    export_mp3: bool = False,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """端到端執行第一層分軌渲染＋第二層混音母帶＋掉音檢查。"""
    reverb_host: PluginHost = FakePluginHost() if host_kind == "fake" else PedalboardPluginHost()
    stem_res = render_stems_cached(
        recipe=recipe,
        midi_path=midi_path,
        cache_dir=cache_dir,
        work_dir=work_dir,
        presets_dir=presets_dir,
        host_kind=host_kind,
        fail_preset_names=fail_preset_names,
        max_retries=max_retries,
    )
    mix_res = run_mix_and_master(
        stems=stem_res["stems"],
        recipe=recipe,
        reverb_host=reverb_host,
        out_dir=out_dir,
        tempo_map=stem_res["tempo_map"],
        fx_ctx=FxContext(
            project_dir=Path(midi_path).parent,
            presets_dir=Path(presets_dir) if presets_dir else None,
        ),
        export_wav=export_wav,
        export_mp3=export_mp3,
        ffmpeg=ffmpeg,
    )
    dropout_res = check_dropouts(
        stem_res["substem_notes"],
        stem_res["substem_paths"],
        sr=stem_res["sample_rate"],
    )
    return {
        **stem_res,
        **mix_res,
        "dropout_report": dropout_res,
    }
