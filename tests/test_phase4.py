"""Phase 4 驗收測試（G4.1 凍結建置與自我子行程渲染、G4.2 靜態規範檢查、資產精靈與設定隔離）。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import mido
import pytest
import soundfile as sf

from eunomos.assets.config import get_assets_config_path, load_assets_config, save_assets_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = REPO_ROOT / "packaging"


def _make_mini_project(base_dir: Path) -> Path:
    """建立含中文與 '&' 路徑的迷你測試專案，驗證凍結執行檔完整路徑處理。"""
    proj_dir = base_dir / "測試_微光&混音"
    proj_dir.mkdir(parents=True, exist_ok=True)

    recipe_src = REPO_ROOT / "fixtures" / "demo.recipe.json"
    recipe = json.loads(recipe_src.read_text(encoding="utf-8"))
    recipe["tracks"] = recipe["tracks"][:3]
    recipe["automation"] = []
    (proj_dir / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")

    mid = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t0)

    for src_name, pitch in [("Piano", 60), ("Celesta", 72), ("Strings_Pizz", 55)]:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=src_name, time=0))
        tr.append(mido.Message("note_on", note=pitch, velocity=92, time=0))
        tr.append(mido.Message("note_off", note=pitch, velocity=0, time=960))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    mid.save(str(proj_dir / "arrangement.mid"))
    return proj_dir


def test_g4_1_linux_frozen_onedir_worker_and_export_master(tmp_path: Path) -> None:
    """G4.1：以同一份 packaging/Eunomos.spec 在 Linux 凍結建置，並用凍結執行檔驗證 --help 與 --worker-render 完成 export master。"""
    exe_name = "Eunomos.exe" if sys.platform.startswith("win") else "Eunomos"
    prebuilt = os.environ.get("EUNOMOS_FROZEN_EXE")
    if prebuilt and Path(prebuilt).is_file():
        frozen_exe = Path(prebuilt).resolve()
    else:
        build_root = tmp_path / "pyi_build"
        dist_root = tmp_path / "pyi_dist"
        proc_build = subprocess.run(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                "--noconfirm",
                "--clean",
                "--workpath",
                str(build_root),
                "--distpath",
                str(dist_root),
                str(PACKAGING_DIR / "Eunomos.spec"),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc_build.returncode == 0, f"PyInstaller 凍結建置失敗：\n{proc_build.stderr[-1500:]}"
        frozen_exe = dist_root / "Eunomos" / exe_name

    assert frozen_exe.is_file(), f"找不到凍結執行檔：{frozen_exe}"
    # 確認為 --onedir 結構（旁邊有 _internal 或隨包資料）
    assert (frozen_exe.parent / "_internal").is_dir() or len(list(frozen_exe.parent.iterdir())) > 2

    if sys.platform.startswith("win"):
        sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
        clean_env = {
            "USERPROFILE": str(tmp_path),
            "HOMEDRIVE": str(tmp_path.drive),
            "HOMEPATH": str(tmp_path)[len(tmp_path.drive):],
            "APPDATA": str(tmp_path / "AppData" / "Roaming"),
            "LOCALAPPDATA": str(tmp_path / "AppData" / "Local"),
            "TEMP": str(tmp_path / "tmp"),
            "TMP": str(tmp_path / "tmp"),
            "SYSTEMROOT": sysroot,
            "PATH": os.pathsep.join([str(frozen_exe.parent), str(Path(sysroot) / "System32"), sysroot]),
        }
        (tmp_path / "tmp").mkdir(exist_ok=True)
    else:
        clean_env = {
            "HOME": str(tmp_path),
            "PATH": os.pathsep.join([str(frozen_exe.parent), "/usr/bin", "/bin"]),
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }

    # P4 r3 必修驗證：凍結執行檔執行 --help 在 Python 3.14 下必須退出碼 0（不得觸發 argparse ValueError）
    proc_help = subprocess.run(
        [str(frozen_exe), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc_help.returncode == 0, (
        f"凍結執行檔 --help 失敗（rc={proc_help.returncode}）：\n"
        f"STDOUT:\n{proc_help.stdout}\nSTDERR:\n{proc_help.stderr}"
    )
    assert "--batch" in proc_help.stdout

    # 建立含中文與 '&' 的測試專案，於移除 Python 環境的乾淨 PATH 執行凍結版
    proj_dir = _make_mini_project(tmp_path)
    ws_dir = tmp_path / "工作區_凍結&輸出"
    cfg_path = tmp_path / "assets_config.json"
    save_assets_config({"output_dir": str(tmp_path / "輸出")}, cfg_path)

    batch_cmd = f'load "{proj_dir}"; run; set extra_db Chime_Celesta 4.0; remix; export master'
    proc_run = subprocess.run(
        [
            str(frozen_exe),
            "--workspace",
            str(ws_dir),
            "--assets-config",
            str(cfg_path),
            "--host-kind",
            "fake",
            "--batch",
            batch_cmd,
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc_run.returncode == 0, f"凍結執行檔執行失敗：\nSTDOUT:\n{proc_run.stdout}\nSTDERR:\n{proc_run.stderr}"

    wavs = sorted((tmp_path / "輸出").rglob("*母帶.wav"))
    assert len(wavs) >= 1, f"未產出母帶 WAV：{list(ws_dir.rglob('*'))}"

    info = sf.info(str(wavs[-1]))
    assert info.samplerate == 48000
    assert info.subtype == "PCM_24"
    print(f"G4.1 frozen_exe={frozen_exe}, master_wav={wavs[-1].name} ({info.samplerate}Hz {info.subtype})")
