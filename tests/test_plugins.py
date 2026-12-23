"""掃描電腦上的插件，拿來當樂器或效果。"""

from __future__ import annotations

from pathlib import Path

import pytest

from eunomos.ai.listen import Action, Scene, understand
from eunomos.assets.config import resolve_vst3_plugin
from eunomos.console.parser import parse_command_line
from eunomos.engine import plugin_scan
from eunomos.engine.plugin_host import PedalboardPluginHost
from eunomos.engine.plugin_scan import Plugin
from tests.test_tools import s  # noqa: F401


def do(s, line: str):  # noqa: ANN001, ANN201, F811
    return s.execute_command(parse_command_line(line))


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("EUNOMOS_CONFIG_DIR", str(tmp_path / "settings"))
    d = tmp_path / "我的插件"
    d.mkdir()
    for n in ("Keys", "Verb", "Shell", "Bad"):
        (d / f"{n}.vst3").write_text(n)
    looked: list[str] = []

    def look(path: str, name: str, stop):  # noqa: ANN001
        looked.append(name)
        return {"Keys": [Plugin("Keys", path, "instrument", "某廠")], "Verb": [Plugin("Verb", path, "effect")],
                "Shell": [Plugin("Shell::Comp A", path, "effect"), Plugin("Shell::Organ", path, "instrument")],
                "Bad": [Plugin("Bad", path, "broken", "", "插件打開時當掉了")]}[name]

    monkeypatch.setattr(plugin_scan, "_look", look)
    monkeypatch.setattr(plugin_scan, "looked", looked, raising=False)
    return d


def test_scan_remembers_and_only_opens_changed_files(folder: Path) -> None:
    assert {p.kind for p in plugin_scan.known(None, [folder])} == {""}
    found = plugin_scan.scan([folder])
    assert {p.name: p.kind for p in found} == {"Keys": "instrument", "Verb": "effect", "Shell::Comp A": "effect", "Shell::Organ": "instrument", "Bad": "broken"}
    plugin_scan.looked.clear()  # type: ignore[attr-defined]
    plugin_scan.scan([folder])
    assert plugin_scan.looked == []  # type: ignore[attr-defined]
    (folder / "Verb.vst3").write_text("new version")
    plugin_scan.scan([folder])
    assert plugin_scan.looked == ["Verb"]  # type: ignore[attr-defined]


def test_one_file_with_many_plugins(folder: Path) -> None:
    assert resolve_vst3_plugin("Shell::Organ", {}, [folder]) == folder / "Shell.vst3"
    host = PedalboardPluginHost(f"{folder / 'Shell.vst3'}::Organ")
    assert (host.instrument_vst3_path, host.instrument_name) == (folder / "Shell.vst3", "Organ")


def test_commands_scan_list_and_use(s, folder: Path) -> None:  # noqa: F811
    r = do(s, f'plugins scan "{folder}"')
    assert "樂器：Keys" in r.message and "打不開：Bad（插件打開時當掉了）" in r.message
    assert "Verb" not in do(s, "plugins 樂器").message
    tid = next(t["id"] for t in s.recipe["tracks"] if t["instrument_type"] == "sound")
    do(s, f"track sound {tid} vst3 Shell::Organ")
    tr = next(t for t in s.recipe["tracks"] if t["id"] == tid)
    assert tr["instrument_type"] == "vst3" and tr["vst3"]["plugin"] == "Shell::Organ"
    do(s, f"track state {tid} fx_states/a.vstate")
    assert next(t for t in s.recipe["tracks"] if t["id"] == tid)["vst3"]["state_file"] == "fx_states/a.vstate"
    do(s, "undo")
    do(s, "undo")
    assert next(t for t in s.recipe["tracks"] if t["id"] == tid)["instrument_type"] == "sound"
    # 說話也用得到自己的插件
    lines, _ = s._plan_commands([Action("swap", None, tid, "vst3:Keys", 0, ""), Action("plugin", None, tid, "vst3:Verb", 0, "")], "")
    assert lines[:2] == [f'track sound {tid} vst3 "Keys"', f'fx add {tid} vst3 "Verb"']
    assert all(parse_command_line(x) for x in lines)


def test_model_only_sees_plugins_that_exist() -> None:
    seen = {}

    class Lm:
        def ask(self, q, schema, seed, temperature):  # noqa: ANN001
            item = schema["properties"]["actions"]["items"]["properties"]
            seen.update(q=q, sounds=item["sound"]["enum"], does=item["do"]["enum"])
            return {"actions": [{"do": "swap", "section": "全部", "track": "Piano", "sound": "插件：Keys", "how": "無", "amount": 0, "text": ""}], "say": "好"}

    acts, _ = understand(Lm(), "鋼琴換成 Keys", Scene("歌", ["一"], {"Piano": "鋼琴"}, 90, ["Keys"], []))
    assert acts[0].sound == "vst3:Keys" and "插件：Keys" in seen["sounds"] and "plugin" not in seen["does"]
