"""本機維護輪 M1：PC 1503 四個小問題的回歸測試。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from eunomos.app import is_headless_argv
from eunomos.assets.config import get_assets_config_path, get_config_dir, get_local_data_dir


def test_m1_user_dirs_are_isolated_during_tests() -> None:
    tmp_root = Path(tempfile.gettempdir()).resolve()
    for d in (get_config_dir(), get_local_data_dir(), get_assets_config_path().parent):
        assert tmp_root in d.resolve().parents or "pytest" in str(d), d
    real_appdata = os.environ.get("APPDATA")
    if real_appdata:
        assert Path(real_appdata) / "Eunomos" != get_config_dir()


def test_m1_headless_argv_detection() -> None:
    assert is_headless_argv(["--batch", "run"])
    assert is_headless_argv(["--run-script", "x.txt"])
    assert is_headless_argv(["--worker-render", "job.json"])
    assert is_headless_argv(["--help"])
    assert not is_headless_argv(["--gui"])
    assert not is_headless_argv([])


def test_m1_section_table_one_decimal(qtbot) -> None:
    from eunomos.gui.widgets.master_meter_panel import MasterMeterPanelWidget

    panel = MasterMeterPanelWidget()
    qtbot.addWidget(panel)
    panel.populate_sections([{"段落": "A", "時間": "0:00–0:10", "RMS_dB": -20.234, "Peak_dB": -3.456}])
    assert panel.sections_table.item(0, 2).text() == "-20.2"
    assert panel.sections_table.item(0, 3).text() == "-3.5"


def _make_vst3_project(tmp_path: Path) -> Path:
    import json

    from tests.test_phase3 import _make_mini_project

    proj = _make_mini_project(tmp_path)
    rp = proj / "recipe.json"
    recipe = json.loads(rp.read_text(encoding="utf-8"))
    chime = next(t for t in recipe["tracks"] if t["id"] == "Chime_Celesta")
    chime["instrument_type"] = "vst3"
    chime.pop("sound", None)
    chime["license_ref"] = "my_downloaded_synth"
    chime["vst3"] = {"plugin": "MyDownloadedSynth", "state_file": "my_patch.bin", "params": {}, "transpose": 0}
    (proj / "my_patch.bin").write_bytes(b"fake-state")
    rp.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    return proj


def test_m1_generic_vst3_track_renders_and_license_user_override(tmp_path: Path) -> None:
    import json

    from eunomos.assets.config import get_config_dir
    from eunomos.console import ConsoleSession

    proj = _make_vst3_project(tmp_path)
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    r = s.execute_script(f'load "{proj}"\nrun')
    assert all(x.ok for x in r), [x.message for x in r]
    assert "Chime_Celesta" in s._stem_state["stems"]
    assert float(abs(s._stem_state["stems"]["Chime_Celesta"]).max()) > 1e-4

    # 未登記的新音源：check 報授權違規、export master 被擋
    chk = s.execute_script("check")[0]
    assert not chk.ok and any("my_downloaded_synth" in v for v in chk.data["license_violations"])

    # 使用者在自己的 licenses.json 登記後，新 session 就通過
    cfg_dir = get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "licenses.json").write_text(
        json.dumps(
            {"entries": [{"id": "my_downloaded_synth", "name": "My Synth", "commercial_allowed": True, "status": "已確認"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    s2 = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    s2.execute_script(f'load "{proj}"')
    chk2 = s2.execute_script("check")[0]
    assert not any("my_downloaded_synth" in v for v in chk2.data["license_violations"])


def test_m1_resolve_vst3_plugin(tmp_path: Path) -> None:
    from eunomos.assets.config import resolve_vst3_plugin

    root = tmp_path / "VST3"
    bundle = root / "Vendor" / "Cool Synth.vst3"
    inner = bundle / "Contents" / "x86_64-win" / "Cool Synth.vst3"
    inner.parent.mkdir(parents=True)
    inner.write_bytes(b"x")
    assert resolve_vst3_plugin("cool synth", search_dirs=[root]) == inner
    assert resolve_vst3_plugin("Cool Synth.vst3", search_dirs=[root]) == inner
    assert resolve_vst3_plugin("mine", registry={"mine": str(bundle)}, search_dirs=[]) == inner
    assert resolve_vst3_plugin("nope", search_dirs=[root]) is None


def test_scan_vst3_plugins_and_stale_registry(tmp_path):
    from eunomos.assets.config import resolve_vst3_plugin, scan_vst3_plugins

    sysdir = tmp_path / "sys"
    extra = tmp_path / "extra"
    bundle = sysdir / "Vendor" / "Strings Pro.vst3"
    (bundle / "Contents" / "x86_64-win").mkdir(parents=True)
    (bundle / "Contents" / "x86_64-win" / "Strings Pro.vst3").write_bytes(b"x")
    extra.mkdir()
    (extra / "Tiny Synth.vst3").write_bytes(b"x")
    found = scan_vst3_plugins(search_dirs=[sysdir], extra_dirs=[extra])
    assert [e["name"] for e in found] == ["Strings Pro", "Tiny Synth"]
    # 登記路徑失效時退回用名稱搜尋
    got = resolve_vst3_plugin("Strings Pro", registry={"Strings Pro": str(tmp_path / "gone.vst3")}, search_dirs=[sysdir])
    assert got is not None and got.name == "Strings Pro.vst3"


def test_section_peak_is_measured_not_rms():
    import numpy as np
    from eunomos.engine.measure import measure_sections

    sr = 1000
    x = np.zeros((2, 4000), dtype=np.float32)
    x[:, 100] = 0.5  # 單一尖峰：Peak 約 -6 dB，RMS 遠低於此
    rep = measure_sections(x, sr, [0.0, 2.0, 4.0], [{"name": "A", "bar_start": 1, "bar_end": 2}])
    sec = rep["sections"][0]
    assert abs(sec["Peak_dB"] - (-6.02)) < 0.05
    assert sec["RMS_dB"] < sec["Peak_dB"] - 20
