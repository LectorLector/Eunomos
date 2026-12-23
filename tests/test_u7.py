"""U7：取樣器引擎、step／sampler 指令、步進音序器介面（合成資料）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from eunomos.console import ConsoleSession
from eunomos.engine.sampler import render_sampler

SR = 48000


def _new(tmp_path: Path) -> tuple[ConsoleSession, Path]:
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    s.execute_script(f'new beat rock "{tmp_path}"')
    return s, tmp_path / "beat"


def test_sampler_engine_velocity_and_choke(tmp_path: Path) -> None:
    sf.write(str(tmp_path / "a.wav"), np.full(SR, 0.5, np.float32), SR, subtype="FLOAT")
    cfg = {"pads": {"42": {"file": "a.wav", "choke": 1}, "46": {"file": "a.wav", "choke": 1}}}
    soft = render_sampler(cfg, [(0.0, 0.1, 42, 60)], tmp_path, SR, 2.0)
    loud = render_sampler(cfg, [(0.0, 0.1, 42, 127)], tmp_path, SR, 2.0)
    assert loud.shape == (2, 2 * SR) and 0 < soft.max() < loud.max() == 0.5
    cut = render_sampler(cfg, [(0.0, 0.1, 46, 127), (0.5, 0.6, 42, 127)], tmp_path, SR, 2.0)
    assert np.isclose(cut[0, SR // 2 + 300], 0.5) and cut[0, SR // 2 + 100] > 0.5  # 5 ms 淡出後只剩新的一下


def test_step_commands_swing_fill_undo_and_cache(tmp_path: Path) -> None:
    s, proj = _new(tmp_path)
    base = s.edit_model.content_hash()
    s.execute_script("step set Drums 1 36 xXo-.--- swing=66")
    notes = [(n.start, n.vel) for n in s.notes("Drums")]
    assert notes == [(0, 90), (317, 115), (480, 60)]  # 8 格＝一對 480 tick，第二格延到 66%
    s.execute_script("step fill Drums 1 to 2-3")
    assert len(s.notes("Drums")) == 9
    s.execute_script("step clear Drums 2-3\nundo\nundo\nundo")
    assert s.edit_model.content_hash() == base

    s.execute_script("step set Drums 1 38 x---x---x---x---\nrun")
    first = s._stem_state["substem_paths"]["Drums"]
    assert np.abs(s._stem_state["stems"]["Drums"]).max() > 0.1
    s.execute_script("run")
    assert s._stem_state["substem_paths"]["Drums"] == first
    sf.write(str(proj / "audio" / "kit" / "snare.wav"), np.full(4800, 0.3, np.float32), SR, subtype="FLOAT")
    s.execute_script("run")
    assert s._stem_state["substem_paths"]["Drums"] != first


def test_sampler_pad_commands(tmp_path: Path) -> None:
    s, proj = _new(tmp_path)
    src = tmp_path / "my clap.wav"
    sf.write(str(src), np.zeros(480, np.float32), SR)
    pads = lambda: next(t for t in s.recipe["tracks"] if t["id"] == "Drums")["sampler"]["pads"]  # noqa: E731
    s.execute_script(f'sampler pad Drums 60 "{src}" "name=My Clap" gain=-3 choke=2\nsampler pad Drums 60 pan=0.5\nsampler unpad Drums 37')
    assert pads()["60"] == {"file": "audio/my clap.wav", "name": "My Clap", "gain_db": -3.0, "choke": 2, "pan": 0.5}
    assert "37" not in pads() and (proj / "audio" / "my clap.wav").is_file()
    s.execute_script(f'sampler melodic Drums "{src}" root=C3\nundo')
    assert "60" in pads()


def test_step_seq_gui_emits_commands(tmp_path: Path, qtbot) -> None:
    from PySide6.QtCore import QPoint, Qt

    from eunomos.gui.widgets.piano_roll import PianoRollDialog

    s, _ = _new(tmp_path)
    sent: list[str] = []

    def run(text: str):
        sent.append(text)
        return s.execute_script(text)

    dlg = PianoRollDialog("Drums", [], length_s=8.0, session=s, executor=run)
    qtbot.addWidget(dlg)
    dlg.show()
    seq = dlg.step_seq
    assert seq is not None and dlg.stack.currentWidget() is seq and seq.rows[0] == 36
    c = seq.canvas
    at = lambda col: c.cell_rect(0, col).center().toPoint()  # noqa: E731
    qtbot.mouseClick(c, Qt.MouseButton.LeftButton, pos=at(0))
    qtbot.mouseClick(c, Qt.MouseButton.RightButton, pos=at(0))
    assert sent == ["step set Drums 1 36 x---------------", "step set Drums 1 36 X---------------"]
    qtbot.mouseClick(c, Qt.MouseButton.LeftButton, pos=at(1))
    seq.apply_swing(66)
    assert sent[-1].endswith("Xx-------------- swing=66") and seq.patterns[36][:2] == ["X", "x"]
    seq.fill_spin.setValue(3)
    seq.fill_btn.click()
    assert sent[-1] == "step fill Drums 1 to 1-3"
    seq.roll_btn.click()
    assert dlg.stack.currentWidget() is dlg.piano_roll
    dlg.piano_roll.seq_btn.click()
    assert dlg.stack.currentWidget() is seq
    dlg.close()
