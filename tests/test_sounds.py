"""內附音源、內建殘響，以及「只看自己的資料夾」。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.assets import config
from eunomos.engine.room import render_room
from eunomos.engine.soundfont import render_soundfont

HOME = Path(os.environ.get("EUNOMOS_TEST_HOME", ".home"))
SF = HOME / "sounds" / "MuseScore_General.sf3"
FS = next(iter((HOME / "bin").rglob("fluidsynth.exe")), None) if (HOME / "bin").is_dir() else None


def test_room_is_repeatable_and_decays() -> None:
    sr = 48000
    x = np.zeros((2, sr * 3), dtype=np.float32)
    x[:, 0] = 1.0
    a = render_room(x, sr, 1.8, 20.0, 200.0, 7000.0)
    assert np.array_equal(a, render_room(x, sr, 1.8, 20.0, 200.0, 7000.0))
    assert a.shape == x.shape and not np.any(a[:, : int(0.02 * sr)])
    level = [10 * np.log10(np.mean(a[:, int(t * sr): int((t + 0.2) * sr)] ** 2)) for t in (0.2, 1.1)]
    assert 22 < level[0] - level[1] < 45  # 1.8 秒掉 60 dB，0.9 秒大約掉 30 dB


@pytest.mark.skipif(FS is None or not SF.is_file(), reason="這台電腦沒有內附音源")
def test_every_instrument_sounds_over_its_range() -> None:
    silent = []
    for inst in INSTRUMENTS.values():
        pitches = [36, 38, 42, 49] if inst.key == "drums" else [inst.low, (inst.low + inst.high) // 2, inst.high]
        x = render_soundfont([(i, i + 0.7, p, 90) for i, p in enumerate(pitches)], inst.program, len(pitches), 44100, FS, SF)
        for i, p in enumerate(pitches):
            if np.abs(x[:, i * 44100: (i + 1) * 44100]).max() < 0.003:
                silent.append((inst.key, p))
    assert silent == []


def test_defaults_stay_inside_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EUNOMOS_HOME", str(tmp_path / "Eunomos"))
    monkeypatch.delenv("EUNOMOS_CONFIG_DIR")
    monkeypatch.delenv("EUNOMOS_DATA_DIR")
    cfg = config.load_assets_config()
    for key in ("presets_dir", "workspace_dir", "projects_dir", "output_dir"):
        assert Path(cfg[key]).is_relative_to(tmp_path / "Eunomos")
    assert config.get_vst3_search_dirs() == [tmp_path / "Eunomos" / "plugins"]  # 沒按掃描就不看系統

    cfg.update(scan_system_vst3=True, output_dir=str(tmp_path / "別處"))
    config.save_assets_config(cfg)
    again = config.load_assets_config()
    assert again["output_dir"] == str(tmp_path / "別處")
    assert len(config.get_vst3_search_dirs()) > 1

    # 整個資料夾搬家之後，設定仍然指向裡面
    (tmp_path / "Eunomos").rename(tmp_path / "搬家後")
    monkeypatch.setenv("EUNOMOS_HOME", str(tmp_path / "搬家後"))
    assert Path(config.load_assets_config()["projects_dir"]) == tmp_path / "搬家後" / "projects"
