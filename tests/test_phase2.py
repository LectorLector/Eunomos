"""Phase 2 驗收門自動化測試（G2.1、G2.2、G2.3）。"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import mido
import numpy as np
import pytest

from eunomos.assets import LicenseBlockedError
from eunomos.console import (
    CommandSyntaxError,
    ConsoleExecutionError,
    ConsoleSession,
    replay_history,
)
from eunomos.recipe import RecipeValidationError, load_recipe, validate_recipe_v1

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_RECIPE_PATH = REPO_ROOT / "fixtures" / "demo.recipe.json"


def _hash_dir(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _make_handoff_project(base_dir: Path, recipe_override: dict | None = None, out_of_range: bool = False) -> Path:
    proj = base_dir / "handoff_pkg"
    proj.mkdir(parents=True, exist_ok=True)
    recipe = copy.deepcopy(recipe_override or load_recipe(DEMO_RECIPE_PATH))
    (proj / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")

    mid = mido.MidiFile(ticks_per_beat=480)
    t_tempo = mido.MidiTrack()
    t_tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mid.tracks.append(t_tempo)

    def _add(name: str, notes: list[tuple[int, int, int, int]]) -> None:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        prev = 0
        evs: list[tuple[int, mido.Message]] = []
        for s, d, p, v in notes:
            evs.append((s, mido.Message("note_on", note=p, velocity=v, time=0)))
            evs.append((s + d, mido.Message("note_off", note=p, velocity=0, time=0)))
        evs.sort(key=lambda x: x[0])
        for tk, msg in evs:
            msg.time = tk - prev
            prev = tk
            tr.append(msg)
        mid.tracks.append(tr)

    _add("Piano_RH_Main", [(0, 480, 72, 95)])
    _add("Piano_LH_Main", [(0, 480, 48, 85)])
    _add("Chime_Celesta", [(240, 240, 84, 80)])
    _add("Strings_Pizz", [(0, 240, 48, 70), (240, 240, 67, 75)])
    _add("Strings_Spiccato", [(0, 240, 50, 85), (240, 240, 64, 90)])
    _add("Strings_Tremolo", [(0, 480, 48, 80), (0, 480, 62, 80)])
    _add("Violin_Lead_Long", [(240, 480, 30 if out_of_range else 76, 100)])
    _add("Strings_Pad_Long", [(0, 480, 48, 85), (0, 480, 55, 85), (0, 480, 64, 85)])
    _add("Horn_Epic", [(0, 480, 60, 95)])
    _add("Timpani_Pulse", [(0, 240, 48, 127)])
    _add("Flute_Echo", [(240, 480, 79, 90)])

    mid.save(str(proj / "arrangement.mid"))
    return proj


def test_g2_1_console_workflow_version_immutability_and_3min_20track_remix_speed(tmp_path: Path) -> None:
    """G2.1：多行指令產 Mix_1 → 增量指令 remix 產 Mix_2；Mix_1 雜湊不變；3 分鐘 20 軌 remix ≤ 5 秒。"""
    proj = _make_handoff_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")

    # 1. 模擬 Gemini 多行指令產出 Mix_1
    script_1 = f"""
    # 首輪渲染
    load "{proj}"
    set group orchestra -0.5
    set extra_db Violin_Lead_Long 10.0
    run
    """
    res1 = session.execute_script(script_1)
    assert all(r.ok for r in res1)
    mix1_dir = Path(res1[-1].data["version_dir"])
    assert mix1_dir.name == "Mix_1"
    mix1_hashes_before = _hash_dir(mix1_dir)
    assert {p.name for p in (mix1_dir / "細節").iterdir()} == {"recipe.json", "render_log.json", "measure_summary.json"}

    # 2. 注入 3 分鐘（180 秒）、20 軌合成乾聲素材，實測增量指令 + remix 耗時 ≤ 5.0 秒
    sr = 48000
    n_samples = 180 * sr  # 3 分鐘
    recipe_20 = copy.deepcopy(session.recipe)
    assert recipe_20 is not None
    base_track = copy.deepcopy(recipe_20["tracks"][1])
    while len(recipe_20["tracks"]) < 20:
        idx = len(recipe_20["tracks"]) + 1
        nt = copy.deepcopy(base_track)
        nt["id"] = f"Extra_Track_{idx:02d}"
        nt["source_tracks"] = [nt["id"]]
        recipe_20["tracks"].append(nt)
    session.recipe = recipe_20

    t_axis = np.arange(n_samples, dtype=np.float32) / sr
    base_tone = 0.05 * np.sin(2.0 * np.pi * 220.0 * t_axis)
    stems_20 = {
        tr["id"]: np.stack([base_tone, base_tone * 0.9], axis=0)
        for tr in recipe_20["tracks"]
    }
    session._stem_state = {
        "stems": stems_20,
        "substem_paths": {},
        "substem_notes": {},
        "n_samples": n_samples,
        "sample_rate": sr,
        "midi_sha1": "0" * 40,
        "tempo_map": None,
        "rendered_count": 0,
        "cache_hits": 20,
    }
    # 先執行首輪 20 軌混音建立基準版本（Mix_2），再計時增量指令 remix（Mix_3）
    base_res = session.execute_script("remix")
    assert all(r.ok for r in base_res)
    mix2_dir = Path(base_res[-1].data["version_dir"])
    assert mix2_dir.name == "Mix_2"
    mix2_hashes_before = _hash_dir(mix2_dir)

    t_start = time.perf_counter()
    res3 = session.execute_script(
        """
        set extra_db Violin_Lead_Long 11.5
        set wet Flute_Echo 0.22
        set pan Horn_Epic 0.15
        remix
        """
    )
    elapsed_remix = time.perf_counter() - t_start
    print(f"G2.1 3min 20-track incremental remix elapsed={elapsed_remix:.3f}s (limit <= 5.0s)")
    assert all(r.ok for r in res3)
    mix3_dir = Path(res3[-1].data["version_dir"])
    assert mix3_dir.name == "Mix_3"
    assert elapsed_remix <= 5.0

    # 3. 驗證既有舊版 Mix_1 與 Mix_2 檔案完全未被修改（雜湊一致）
    assert _hash_dir(mix1_dir) == mix1_hashes_before
    assert _hash_dir(mix2_dir) == mix2_hashes_before

    # 4. 驗證 export review 產出 160k MP3，量測和設定放在「細節」裡
    # 用短素材測 export review / master
    short_stems = {k: v[:, : sr * 3] for k, v in stems_20.items()}
    session._stem_state["stems"] = short_stems
    session._stem_state["n_samples"] = sr * 3
    rev_res = session.execute_script("export review")[0]
    rev_dir = Path(rev_res.data["version_dir"])
    assert rev_dir.name == "Mix_4"
    assert Path(rev_res.data["mp3_path"]).is_file()
    assert (rev_dir / "細節" / "recipe.json").is_file()
    assert (rev_dir / "細節" / "measure_summary.json").is_file()


def test_g2_2_error_handling_and_license_blocking(tmp_path: Path) -> None:
    """G2.2：缺檔、音域超出、未登記／待確認授權擋下 export master、壞語法、配方欄位錯誤皆有可讀訊息。"""
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")

    # (a) 缺檔
    with pytest.raises(ConsoleExecutionError, match="找不到配方檔"):
        session.execute_script(f'load "{tmp_path / "nonexistent.json"}"')

    # (b) 壞語法
    with pytest.raises(CommandSyntaxError, match="未知指令"):
        session.execute_script("foobar 123")
    with pytest.raises(CommandSyntaxError, match="只接受"):
        session.execute_script("export invalid_target")

    # (c) 配方驗證器明確指出欄位與原因
    bad_rec = load_recipe(DEMO_RECIPE_PATH)
    bad_rec["master"]["tp_target_dbtp"] = -0.5
    with pytest.raises(RecipeValidationError) as exc_info:
        validate_recipe_v1(bad_rec)
    assert "master.tp_target_dbtp" in str(exc_info.value)

    # (d) 音域超出（check 回報可讀警告）
    oor_proj = _make_handoff_project(tmp_path / "oor", out_of_range=True)
    session.execute_script(f'load "{oor_proj}"')
    chk = session.execute_script("check")[0]
    assert chk.ok is False
    assert len(chk.data["range_warnings"]) >= 1
    assert chk.data["range_warnings"][0]["pitch"] == 30

    # (e) 「待確認」的授權：允許 export review，但 export master 必須擋下
    unreg_rec = load_recipe(DEMO_RECIPE_PATH)
    unreg_rec["tracks"][1]["license_ref"] = "ultimate_rock_guitar_free"  # 狀態為「待確認」
    unreg_proj = _make_handoff_project(tmp_path / "unreg", recipe_override=unreg_rec)
    s2 = ConsoleSession(workspace_dir=tmp_path / "ws2", host_kind="fake")
    s2.registry.entries["ultimate_rock_guitar_free"] = {"id": "ultimate_rock_guitar_free", "status": "待確認", "license": "未說明"}
    s2.execute_script(f'load "{unreg_proj}"')
    s2.execute_script("run")
    # export review 允許（附帶授權警告）
    rev = s2.execute_script("export review")[0]
    assert rev.ok is True
    assert len(rev.data["license_warnings"]) >= 1
    # export master 必須擋下
    with pytest.raises(LicenseBlockedError, match="ultimate_rock_guitar_free"):
        s2.execute_script("export master")

    # Eunomos 不認得的只提醒，不擋
    s2.recipe["tracks"][1]["license_ref"] = "mystery_unregistered_synth"
    out = s2.execute_script("export master")[0]
    assert out.ok and "mystery_unregistered_synth" in out.message and Path(out.data["wav_path"]).is_file()


def test_g2_3_history_replay_reproduces_exact_recipe(tmp_path: Path) -> None:
    """G2.3：從初始 recipe 重播 history（含 set、auto 與 undo 後）得到的 recipe 與目前 recipe 完全相同。"""
    proj = _make_handoff_project(tmp_path)
    session = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    session.execute_script(f'load "{proj}"')

    session.execute_script(
        """
        set group orchestra -1.0
        set extra_db Violin_Lead_Long 8.5
        set wet Flute_Echo 0.19
        set pan Flute_Echo center
        set pan_after_center Flute_Echo -0.12
        set eq Violin_Lead_Long peak 3400 -2.0 1.5
        set reverb rt60 2.0
        set master tp_target -1.8
        auto add swell2 10.0 11.0 20.0 21.0 gain Violin_Lead_Long 3.0 shelf Strings_Pad_Long 150 1.5 0.707
        set extra_db Chime_Celesta 9.0
        undo
        """
    )

    hist_res = session.execute_script("history")[0]
    hist_lines = hist_res.data["history"]
    assert "set extra_db Chime_Celesta 9.0" not in hist_lines
    assert len(hist_lines) == 9

    replayed = replay_history(session.initial_recipe, hist_lines, tmp_path / "replay_ws")
    assert replayed == session.recipe


