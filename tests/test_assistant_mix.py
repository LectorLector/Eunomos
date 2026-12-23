"""助手的混音、音色和彈法：量測後決定、指令、從動作變成指令，以及介面上的入口。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eunomos.ai.listen import HOWS, SOUNDS, Action
from eunomos.console.executor import ConsoleExecutionError
from eunomos.engine import auto_mix, tone
from eunomos.engine.auto_mix import Part, decide
from eunomos.engine.dsp import pan_stereo
from tests.test_tools import _do, _notes, s  # noqa: F401

SR = 48000


def _tone(notes, amp, sr=SR, seconds=8.0):
    y = np.zeros(int(seconds * sr))
    for t, d, p, v in notes:
        i, n = int(t * sr), int(d * sr)
        x = np.arange(n) / sr
        f = 440 * 2 ** ((p - 69) / 12)
        env = np.minimum(1, x / 0.01) * np.minimum(1, (d - x) / 0.02) * np.exp(-1.5 * x)
        y[i:i + n] += amp * v / 100 * env * sum(np.sin(2 * np.pi * f * k * x) / k for k in range(1, 7))
    return np.stack([y, y]).astype(np.float32)


def _band():
    lead = [(i * 0.5, 0.45, 72 + (i * 5) % 9, 90) for i in range(15)]
    pad = [(i * 2.0, 1.95, p, 70) for i in range(4) for p in (60, 64, 67, 72)]
    bass = [(i * 1.0, 0.9, 36 + 5 * (i % 2), 90) for i in range(8)]
    keys = [(i * 0.5, 0.4, 62 + (i * 3) % 7, 75) for i in range(15)]
    return [Part("Lead", _tone(lead, 0.01), lead, lead_share=0.9), Part("Pad", _tone(pad, 0.08), pad), Part("Bass", _tone(bass, 0.05), bass),
            Part("Keys", _tone(keys, 0.05), keys)]


def test_balance_puts_the_melody_in_front() -> None:
    parts = _band()
    plan, did = decide(parts, SR)
    level = {p.id: p.level + plan[p.id]["gain"] for p in parts}
    assert {k: v["role"] for k, v in plan.items()} == {"Lead": "lead", "Pad": "held", "Bass": "bass", "Keys": "inner"}
    assert level["Lead"] > level["Bass"] > level["Keys"] > level["Pad"]
    assert plan["Lead"]["pan"] == plan["Bass"]["pan"] == 0 and plan["Pad"]["pan"] * plan["Keys"]["pan"] < 0
    assert "eq" not in plan["Bass"] and plan["Pad"]["eq"]["hp_hz"] > 100  # 低音不能被切掉
    assert plan["Pad"]["wet"] > plan["Lead"]["wet"] > plan["Bass"]["wet"]
    assert did and "Lead" in did[0]


def test_balance_guesses_roles_without_a_song_plan() -> None:
    parts = _band()
    parts[0].lead_share = None
    assert decide(parts, SR)[0]["Lead"]["role"] == "lead"


def _lean(parts, plan, a, b):
    """這幾秒左邊比右邊大聲幾 dB。"""
    e = sum((pan_stereo(p.audio[:, int(a * SR):int(b * SR)], plan[p.id]["pan"]) * 10 ** (plan[p.id]["gain"] / 20)) ** 2 for p in parts).sum(axis=1)
    return 10 * np.log10(e[0] / e[1])


def _keys_alone():
    """前 8 秒只有 Keys，後 8 秒大家一起。"""
    late = lambda notes: [(t + 8, d, p, v) for t, d, p, v in notes]  # noqa: E731
    band = _band()
    parts = [Part(p.id, _tone(n, a, seconds=17.0), n, lead_share=p.lead_share, seat=p.seat) for p, a, n in
             ((p, a, p.notes + late(p.notes) if p.id == "Keys" else late(p.notes)) for p, a in zip(band, (0.01, 0.08, 0.05, 0.05)))]
    return parts, [("前奏", 0.0, 8.0), ("主歌", 8.0, 16.0)]


def test_one_instrument_alone_is_pulled_to_the_middle() -> None:
    parts, spans = _keys_alone()
    plan, did = decide(parts, SR, spans)
    assert all(abs(_lean(parts, plan, a, b)) <= auto_mix.LEAN + 0.05 for _, a, b in spans)
    assert 0 < abs(plan["Keys"]["pan"]) < 0.25 and any("「前奏」偏" in d and "把 Keys 往中間拉" in d for d in did)
    even = [("前奏", 8.0, 12.0), ("主歌", 12.0, 16.0)]  # 大家都在的時候不偏，就不用動
    assert "往中間拉" not in "".join(decide(parts, SR, even)[1])


def test_side_set_by_the_user_is_left_alone() -> None:
    parts, spans = _keys_alone()
    next(p for p in parts if p.id == "Keys").placed = -0.8
    plan, did = decide(parts, SR, spans)
    assert not any("把 Keys" in d for d in did)
    assert plan["Pad"]["pan"] > 0  # 別人站到另一邊去平衡
    line = np.linspace(-1, 1, parts[0].audio.shape[1])
    next(p for p in parts if p.id == "Keys").placed = line
    decide(parts, SR, spans)


def test_balance_keeps_the_side_the_user_set(s) -> None:  # noqa: F811
    mix = lambda: next(t for t in s.recipe["tracks"] if t["id"] == "T")["mix"]  # noqa: E731
    _do(s, "set pan T -0.6")
    _do(s, "balance")
    assert mix()["pan"] == -0.6
    _do(s, "set pan T center")
    _do(s, "balance")
    assert mix()["pan"] == "center"
    _do(s, "set pan T auto")
    _do(s, "balance")
    assert mix()["pan"] not in (-0.6, "center") and "pan_set" not in mix()


def test_balance_command_can_be_repeated_and_undone(s) -> None:  # noqa: F811
    before = [t["mix"].copy() for t in s.recipe["tracks"]]
    assert _do(s, "balance").ok
    first = [(t["mix"].copy(), t.get("fx")) for t in s.recipe["tracks"]]
    _do(s, "balance")
    assert [(t["mix"], t.get("fx")) for t in s.recipe["tracks"]] == first
    assert _do(s, "remix").ok
    _do(s, "undo"), _do(s, "undo")
    assert [t["mix"] for t in s.recipe["tracks"]] == before


def test_tone_words_stack_on_one_equaliser(s) -> None:  # noqa: F811
    track = next(t for t in s.recipe["tracks"] if t["id"] == "T")
    _do(s, "tone T 暖 3")
    _do(s, "tone T 亮一點 3")
    track = next(t for t in s.recipe["tracks"] if t["id"] == "T")
    assert [x["id"] for x in track["fx"]] == [tone.EQ_SLOT] and track["fx"][0]["params"]["high_gain_db"] == pytest.approx(1.2)
    for key in tone.TONES:
        _do(s, f"tone T {key} 5")
        _do(s, "undo")
    _do(s, "tone all 回音")
    assert all(any(x["kind"] == "delay" for x in t["fx"]) for t in s.recipe["tracks"])
    _do(s, "tone all off")
    assert not any(t.get("fx") for t in s.recipe["tracks"])
    with pytest.raises(ConsoleExecutionError):
        _do(s, "tone T 好吃")


def test_accent_breathe_gate(s) -> None:  # noqa: F811
    _do(s, "note ramp T all 60 90")
    _do(s, "note accent T all 3")
    v = [n[3] for n in _notes(s)]
    assert v[-1] - v[0] > 40 - 5
    _do(s, "note accent T all -5")
    v = [n[3] for n in _notes(s)]
    assert max(v) - min(v) < 15
    _do(s, "note gate T all 50")
    assert [n[1] for n in _notes(s)] == [1.0] * 4
    _do(s, "track add Long other violin")
    for bar in range(1, 9):
        _do(s, f"note add Long {bar}.1 A4 4 80")
    assert _do(s, "note breathe Long all").data["count"] >= 2
    short = [n for n in _notes(s, "Long") if n[1] < 4]
    assert short and all(n[1] == 3.5 and n[3] < 80 for n in short)


def _act(do, track="T", sound=None, amount=0, how="", section=None):
    return Action(do, section, track, sound, amount, "", how)


def test_spoken_actions_become_commands(s) -> None:  # noqa: F811
    lines = lambda *a: s._plan_commands(list(a), "")[0]  # noqa: E731
    assert lines(_act("mix", None)) == ["balance", "run"]
    assert lines(_act("tone", how="warm", amount=3)) == ["tone T warm 3", "run"]
    assert lines(_act("tone", None, how="off")) == ["tone all off", "run"]
    assert lines(_act("swap", sound="synth:soft_pad")) == ["synth T soft_pad", "run"]
    assert lines(_act("pan", amount=-40)) == ["set pan T -0.40"]
    assert lines(_act("play_style", how="accent", amount=3))[0] == "note accent T all 3"
    assert lines(_act("loud", None, amount=2))[1].startswith("set master target_lufs ")
    everyone = lines(_act("play_style", None, how="human"))
    assert everyone[-1] == "run" and any(x.startswith("note humanize T all") for x in everyone)
    for how in HOWS.values():
        do = "tone" if how in (*tone.TONES, "off") else "play_style"
        for line in lines(_act(do, how=how))[:-1]:
            assert _do(s, line).ok, line
            _do(s, "undo")
    assert "synth:pluck" in SOUNDS.values() and "violin" in SOUNDS.values()


# ───────────── 介面 ─────────────
@pytest.fixture
def win(qtbot, tmp_path: Path):
    from eunomos.gui import EunomosMainWindow, NullAudioBackend
    from tests.test_u2_core import _session

    session, proj = _session(tmp_path)
    w = EunomosMainWindow(session=session, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(w)
    w.show()
    w.execute_console_text(f'load "{proj}"')
    return w


def _texts(menu) -> dict:
    out = {}
    for a in menu.actions():
        out[a.text()] = a
        if a.menu():
            out.update({f"{a.text()}/{k}": v for k, v in _texts(a.menu()).items()})
    return out


def test_play_renders_edited_notes_first(win, qtbot) -> None:
    tid = win.session.recipe["tracks"][0]["id"]
    win.play_btn.click()
    qtbot.waitUntil(lambda: not win.is_task_running() and win.realtime_engine.is_playing, timeout=90000)
    win._on_pause()
    win.execute_console_text(f"note add {tid} 1.1 C5 1 100")
    assert win.session._stem_state is None
    win.play_btn.click()
    qtbot.waitUntil(lambda: not win.is_task_running() and win.realtime_engine.is_playing, timeout=90000)
    assert win.session._stem_state is not None


def test_mixer_menu_and_balance_button(win, qtbot, monkeypatch) -> None:
    strip = next(iter(win.mixer_panel.track_strips.values()))
    menu = _texts(strip.build_add_menu(0))
    assert "調音色/暖一點" in menu and "等化與濾波/七段等化" in menu and "破壞與變音/破音" in menu
    menu["調音色/暖一點"].trigger()
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)
    assert win.session.fx_slots(strip.track_id)[0]["id"] == tone.EQ_SLOT
    monkeypatch.setattr("eunomos.gui.widgets.fx_dialogs.ask_text", lambda *a, **k: "我的")
    strip = win.mixer_panel.track_strips[strip.track_id]
    strip.store_chain()
    assert "我的" in win.session.own_chains() and "效果鏈/我的" in _texts(strip.build_add_menu(1))
    win.mixer_panel.balance_btn.click()
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=90000)
    assert any(x["id"] == auto_mix.EQ_SLOT for t in win.session.recipe["tracks"] for x in t.get("fx") or [])


def test_arrangement_menus(win, qtbot) -> None:
    from PySide6.QtCore import QPointF

    av, c = win.arrangement_view, win.arrangement_view.canvas
    ruler = _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, 5)))
    bars = len(c._bar_ts)
    ruler["整段處理（第 1 小節）/往後重複一次"].trigger()
    assert len(win.arrangement_view.canvas._bar_ts) >= bars
    first = c._lanes[0].track_id
    lane = _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, c._ys[0] + 30)))
    lane["複製這一軌"].trigger()
    assert c._lanes[1].track_id == f"{first}_2" and f"{first}_2" in win.mixer_panel.track_strips
    _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, c._ys[0] + 30)))["往下移"].trigger()
    assert [x.track_id for x in c._lanes[:2]] == [f"{first}_2", first] == list(win.mixer_panel.track_strips)[:2]
    _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, c._ys[0] + 30)))["顏色/雨藍"].trigger()
    assert c._lanes[0].color == "#6f8fb0"
    _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, c._ys[0] + 30)))["改用合成器/柔軟鋪底"].trigger()
    menu = _texts(av.build_context_menu(QPointF(c.HEADER_W + 5, c._ys[0] + 30)))
    assert "調整合成器…" in menu
    dlg = av.open_synth(c._lanes[0].track_id)
    dlg.inputs["cutoff"].setValue(900)
    assert win.session.recipe["tracks"][0]["synth"]["cutoff"] == 900
    dlg.close()


def test_export_dialog_tap_tempo_and_midi(win, qtbot, tmp_path, monkeypatch) -> None:
    from eunomos.gui.widgets.fx_dialogs import ExportDialog
    from eunomos.gui.widgets.transport_bar import tapped_bpm

    dlg = ExportDialog(20)
    qtbot.addWidget(dlg)
    assert dlg.command() == "export wav 24 48000"
    dlg.whole.setChecked(False)
    dlg.first.setValue(3), dlg.last.setValue(6), dlg.kind.setCurrentIndex(2)
    assert dlg.command() == "export mp3 3-6 320k 48000"
    dlg.first.setValue(9)
    assert not dlg.ok.isEnabled()
    assert tapped_bpm([0, 0.5, 1.0, 1.5, 2.1]) == 120 and tapped_bpm([1.0]) is None
    win._on_tempo_tapped(93)
    assert win.session.edit_model.tempo_events()[0][1] == pytest.approx(93, abs=0.01)
    path = tmp_path / "外來.mid"
    win.session.edit_model.to_midi(path)
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getOpenFileName", lambda *a, **k: (str(path), ""))
    n = len(win.session.recipe["tracks"])
    win._on_midi_dialog(False)
    assert len(win.session.recipe["tracks"]) > n
    win._on_midi_dialog(True)
    assert win.session.recipe["project"]["name"].startswith("外來") and win.arrangement_view.canvas._lanes


def test_spectrum_reads_the_right_place() -> None:
    from eunomos.gui.widgets.spectrum import HIGH, LOW, bands

    t = np.arange(SR) / SR
    y = np.stack([0.5 * np.sin(2 * np.pi * 1000 * t)] * 2).astype(np.float32)
    db = bands(y, SR)
    peak = LOW * (HIGH / LOW) ** ((db.argmax() + 0.5) / db.size)
    assert 900 < peak < 1100 and -14 < db.max() < -4
