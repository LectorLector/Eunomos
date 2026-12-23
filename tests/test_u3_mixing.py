"""U3 混音：效果槽、匯流排／送出、靜音／獨奏、自動化車道（指令 undo／重播、離線＝即時、授權白名單）。"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from eunomos.assets import LicenseBlockedError
from eunomos.console.executor import replay_history
from eunomos.engine import FakePluginHost, mix_stems
from eunomos.engine.fxchain import audible_map, lane_values, list_buses
from eunomos.gui import NullAudioBackend, RealtimeMixerEngine
from eunomos.recipe import load_recipe
from eunomos.recipe.validator import RecipeValidationError, validate_recipe_v1
from tests.test_phase3 import DEMO_RECIPE_PATH, _make_synthetic_stems
from tests.test_u2_core import _session

VIOLIN = "Violin_Lead_Long"
FLUTE = "Flute_Echo"
HORN = "Horn_Epic"


def test_u3_commands_undo_replay_and_validation(tmp_path: Path) -> None:
    s, _ = _session(tmp_path)
    seen: list[str] = []
    s.on_edit_changed.append(lambda kind, raw: seen.append(kind))
    script = [
        "bus add Verb -2",
        "fx add Violin_Lead_Long eq",
        "fx add Violin_Lead_Long comp 1",
        "fx set Violin_Lead_Long 1 threshold_db=-24 ratio=4",
        "fx bypass Violin_Lead_Long 2",
        "fx move Violin_Lead_Long 2 1",
        "fx add bus:Verb reverb",
        "send Violin_Lead_Long Verb -6 pre",
        "mute Flute_Echo",
        "solo Violin_Lead_Long",
        "solosafe Horn_Epic",
        "auto pt Violin_Lead_Long volume 0 0",
        "auto pt Violin_Lead_Long volume 1 -6 scurve",
        "auto pt Violin_Lead_Long send.Verb 0.5 -12",
        "auto pt Violin_Lead_Long fx.2.threshold_db 0 -10",
        "auto ptdel Violin_Lead_Long volume 0",
        "send Violin_Lead_Long Verb -3",
    ]
    snaps = [copy.deepcopy(s.recipe)]
    for line in script:
        assert s.execute_script(line)[0].ok, line
        snaps.append(copy.deepcopy(s.recipe))
    assert len(seen) == len(script)

    v = next(t for t in s.recipe["tracks"] if t["id"] == VIOLIN)
    assert [x["kind"] for x in v["fx"]] == ["eq", "comp"]  # comp 先插在第 1 槽，再 move 2→1 換回
    assert v["fx"][1]["params"]["threshold_db"] == -24 and v["fx"][0]["bypass"] is True
    assert v["sends"] == [{"bus": "Verb", "db": -3.0, "pos": "pre"}]
    assert list(v["lanes"]) == ["volume", "send.Verb", "fx.fx2.threshold_db"]  # 槽號 2 轉成穩定 id
    assert s.mix_state()["audible"][VIOLIN] and not s.mix_state()["audible"][FLUTE] and s.mix_state()["audible"][HORN]
    assert not s.mix_state()["audible"]["Piano"]  # 有人獨奏時其餘靜默
    assert [b["id"] for b in s.buses if b["kind"] == "aux"] == ["Verb"] and any(b["kind"] == "group" for b in s.buses)
    assert len(s.fx_slots("bus:Verb")) == 1 and len(s.sends(VIOLIN)) == 1

    replayed = replay_history(s.initial_recipe, s.history, tmp_path / "replay_ws")
    assert replayed == s.recipe

    for prev in reversed(snaps[:-1]):
        s.execute_script("undo")
        assert s.recipe == prev

    # 錯誤輸入被擋下且不改專案
    for bad in ("fx add Violin_Lead_Long eq 9", "fx set Violin_Lead_Long 1 nope=1", "send Violin_Lead_Long Nope -3",
                "auto pt Violin_Lead_Long volume 0 99", "bus add Verb"):
        if bad == "bus add Verb":
            s.execute_script("bus add Verb")
        with pytest.raises(Exception):
            s.execute_script(bad)
    for _ in range(8):
        s.execute_script("fx add Violin_Lead_Long delay")
    with pytest.raises(Exception, match="已滿"):
        s.execute_script("fx add Violin_Lead_Long delay")


def test_u3_lane_curves_and_audible_map() -> None:
    pts = [{"t": 1.0, "v": 0.0, "curve": "linear"}, {"t": 2.0, "v": 10.0, "curve": "scurve"}, {"t": 3.0, "v": 0.0}]
    got = lane_values(pts, np.array([0.0, 1.5, 2.0, 2.5, 9.0]))
    assert got[0] == 0.0 and abs(got[1] - 5.0) < 1e-12 and got[2] == 10.0 and abs(got[3] - 5.0) < 1e-12 and got[4] == 0.0
    s_mid = lane_values([{"t": 0, "v": 0, "curve": "scurve"}, {"t": 1, "v": 1}], np.array([0.25]))[0]
    assert s_mid < 0.25  # S 曲線起段比線性慢
    rec = {"tracks": [{"id": i, "mix": m} for i, m in
                      (("a", {"solo": True}), ("b", {}), ("c", {"solo_safe": True}), ("d", {"solo": True, "mute": True}))]}
    assert audible_map(rec) == {"a": True, "b": False, "c": True, "d": False}
    assert audible_map({"tracks": [{"id": "x", "mix": {}}]}, rt_mute={"x": True}) == {"x": False}
    assert list_buses({"tracks": [], "mix": {"group_gains_db": {"piano": -1.0}}})[0]["id"] == "group:piano"


def _u3_recipe() -> dict:
    recipe = copy.deepcopy(load_recipe(DEMO_RECIPE_PATH))
    tr = {t["id"]: t for t in recipe["tracks"]}
    tr[VIOLIN]["fx"] = [
        {"id": "fx1", "kind": "eq", "params": {"mid_gain_db": 4.0, "mid_freq_hz": 900.0}, "bypass": False},
        {"id": "fx2", "kind": "comp", "params": {"threshold_db": -30.0, "ratio": 4.0}, "bypass": False},
        {"id": "fx3", "kind": "delay", "params": {"delay_s": 0.12, "feedback": 0.3, "mix": 0.2}, "bypass": False},
        {"id": "fx4", "kind": "reverb", "params": {}, "bypass": True},
    ]
    tr[VIOLIN]["sends"] = [{"bus": "Verb", "db": -6.0, "pos": "post"}]
    tr[VIOLIN]["lanes"] = {
        "volume": [{"t": 0.0, "v": 0.0}, {"t": 0.8, "v": -9.0, "curve": "scurve"}],
        "pan": [{"t": 0.0, "v": -0.6}, {"t": 0.9, "v": 0.5}],
        "send.Verb": [{"t": 0.0, "v": -12.0}, {"t": 0.6, "v": -3.0, "curve": "scurve"}],
        "fx.fx1.mid_gain_db": [{"t": 0.0, "v": 0.0}, {"t": 0.5, "v": 8.0, "curve": "scurve"}],
    }
    tr[HORN]["sends"] = [{"bus": "Verb", "db": -3.0, "pos": "pre"}]
    tr[FLUTE]["mix"]["mute"] = True
    recipe["buses"] = [{"id": "Verb", "gain_db": -2.0, "fx": [
        {"id": "fx1", "kind": "reverb", "params": {"room_size": 0.7, "wet_level": 0.5}, "bypass": False}]}]
    validate_recipe_v1(recipe)
    return recipe


def test_u3_offline_equals_realtime_within_1e4() -> None:
    """效果槽＋送出＋自動化（含 FX 參數車道）＋靜音，離線 mix_stems 與即時層最大絕對差 ≤ 1e-4。"""
    recipe = _u3_recipe()
    base = copy.deepcopy(load_recipe(DEMO_RECIPE_PATH))
    sr = int(recipe["project"]["sample_rate"])
    stems = _make_synthetic_stems(recipe, sr=sr, dur_s=1.0)
    host = FakePluginHost()

    offline, _ = mix_stems(stems, recipe, host, sr, sr)
    plain, _ = mix_stems(stems, base, host, sr, sr)
    assert float(np.max(np.abs(offline - plain))) > 1e-3  # 確認 U3 功能真的有改變聲音

    backend = NullAudioBackend()
    eng = RealtimeMixerEngine(sample_rate=sr, block_size=512, backend=backend)
    eng.load_project_stems(stems, recipe, host)
    eng.play()
    for _ in range(-(-sr // 512)):
        backend.pull_block(512)
    rt = backend.get_collected_audio()[:, :sr]
    diff = float(np.max(np.abs(rt.astype(np.float64) - offline.astype(np.float64))))
    print(f"U3 offline-vs-realtime max abs diff = {diff:.3e}")
    assert diff <= 1e-4

    # 執行期靜音：即時層與「recipe 寫 mute」的離線結果一致
    eng.set_mute(VIOLIN, True)
    recipe2 = copy.deepcopy(recipe)
    next(t for t in recipe2["tracks"] if t["id"] == VIOLIN)["mix"]["mute"] = True
    off2, _ = mix_stems(stems, recipe2, host, sr, sr)
    eng.render_block_at(8192, 512)  # 第一塊是參數變動（平滑過渡）區塊
    blk = eng.render_block_at(8192, 512)  # 穩態區塊
    assert float(np.max(np.abs(blk.astype(np.float64) - off2[:, 8192:8704]))) <= 1e-4


def test_u3_unknown_vst3_fx_warns_and_refused_one_blocks(tmp_path: Path) -> None:
    s, _ = _session(tmp_path)
    s.execute_script("fx add Violin_Lead_Long eq")  # 內建效果免登記
    before = {v.license_ref for v in s.registry.check_recipe(s.recipe)}
    s.execute_script("fx add Violin_Lead_Long MyUnlistedEQ")
    after = s.registry.check_recipe(s.recipe)
    assert {v.license_ref for v in after} - before == {"MyUnlistedEQ"}
    assert "MyUnlistedEQ" in s.registry.enforce_master_export(s.recipe)
    s.registry.entries["MyUnlistedEQ"] = {"id": "MyUnlistedEQ", "status": "已確認", "commercial_allowed": False, "license": "test"}
    with pytest.raises(LicenseBlockedError, match="MyUnlistedEQ"):
        s.execute_script("export master")
    s.registry.entries["MyUnlistedEQ"] = {"id": "MyUnlistedEQ", "status": "已確認", "commercial_allowed": True, "license": "test"}
    assert "MyUnlistedEQ" not in {v.license_ref for v in s.registry.check_recipe(s.recipe)}


def test_u3_schema_rejects_bad_mix_fields() -> None:
    rec = _u3_recipe()
    rec["tracks"][0].setdefault("sends", []).append({"bus": "Missing", "db": 0})
    with pytest.raises(RecipeValidationError):
        validate_recipe_v1(rec)
    rec = _u3_recipe()
    next(t for t in rec["tracks"] if t["id"] == VIOLIN)["lanes"]["volume"][1]["t"] = 0.0
    with pytest.raises(RecipeValidationError):
        validate_recipe_v1(rec)
