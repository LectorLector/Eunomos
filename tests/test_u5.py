"""U5：重做、節拍器、跨軌搬片段、分軌／MIDI 輸出、範本、步進輸入（合成資料）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from eunomos.console import ConsoleSession
from eunomos.engine.metronome import click_positions
from eunomos.engine.midi_edit import EditModel
from eunomos.engine.midi_io import load_midi
from eunomos.gui import NullAudioBackend, RealtimeMixerEngine
from tests.test_u2_core import _session
from tests.test_u4_audio import _setup

VIOLIN = "Violin_Lead_Long"


def test_redo_and_new_edit_clears_it(tmp_path: Path) -> None:
    s, _ = _session(tmp_path)
    s.execute_script(f"note add {VIOLIN} 2.1 C5 1\nmute {VIOLIN} on")
    after = (s.recipe, s.edit_model.content_hash())
    s.execute_script("undo\nundo")
    assert len(s.redo_entries) == 2
    s.execute_script("redo\nredo")
    assert (s.recipe, s.edit_model.content_hash()) == after and not s.redo_entries
    s.execute_script("undo\nloop 1-2")
    assert not s.redo_entries


def test_metronome_accents_and_not_in_offline(tmp_path: Path) -> None:
    sr = 48000  # 預設 120 BPM：一拍 24000 樣本
    m = EditModel(480)
    clicks, bars = click_positions(m, sr, 4 * sr)
    assert [p for p, a in clicks if a] == [0, 96000] and clicks[1] == (24000, False) and bars[:2] == [0, 96000]
    m.set_timesig(0, 3, 4)
    clicks, _ = click_positions(m, sr, 3 * sr)
    assert [p for p, a in clicks if a] == [0, 72000] and len(clicks) == 6

    eng = RealtimeMixerEngine(sample_rate=sr, backend=NullAudioBackend())
    eng._n_samples = sr  # 沒有任何軌：離線區塊必為靜音
    click = np.zeros(sr, np.float32)
    click[0] = 0.5
    eng.set_metronome(click, [0, sr // 2, sr], True, 1)
    eng.play()
    pre = np.concatenate([eng.backend.pull_block(512) for _ in range(47)], axis=1)
    assert pre[0, 0] == 0.5 and pre[0, sr // 2] == 0.5 and eng._playhead == 47 * 512 - sr // 2
    assert not eng.render_block_at(0, 512).any()


def test_clip_cross_track_move_and_undo(tmp_path: Path) -> None:
    s, _, _ = _setup(tmp_path)
    s.execute_script("audio add Vox2\nclip move Vox c1 3.0s to Vox2")
    assert not s.audio_clips("Vox") and s.audio_clips("Vox2")[0]["start"] == 3.0
    s.execute_script("undo")
    assert s.audio_clips("Vox")[0]["start"] == 1.0 and not s.audio_clips("Vox2")


def test_export_stems_and_midi(tmp_path: Path) -> None:
    s, _, _ = _setup(tmp_path)
    s.execute_script(f"note add {VIOLIN} 2.1 C5 1\nfx add {VIOLIN} eq")
    r = s.execute_script("export stems")[0]
    paths = r.data["stem_paths"]
    assert len(paths) == len(s.recipe["tracks"])
    assert len({sf.info(p).frames for p in paths}) == 1
    assert all(np.abs(sf.read(p)[0]).max() > 0 for p in paths if p.endswith("Vox.wav"))
    mid = s.execute_script("export midi")[0].data["midi_path"]
    got, _, _ = load_midi(mid)
    want = [(n.start, n.dur, n.pitch, n.vel) for n in s.edit_model.notes(VIOLIN)]
    back = EditModel.from_midi(mid)
    assert [(n.start, n.dur, n.pitch, n.vel) for n in back.notes(VIOLIN)] == want and VIOLIN in got


def test_templates_create_loadable_projects(tmp_path: Path) -> None:
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    for tpl in ("classical", "rock", "orchestral", "folk"):
        r = s.execute_script(f'new demo_{tpl} {tpl} "{tmp_path}"')[0]
        assert r.ok and (tmp_path / f"demo_{tpl}" / "recipe.json").is_file()
        if tpl == "rock":
            drums = next(t for t in s.recipe["tracks"] if t["id"] == "Drums")
            assert drums["instrument_type"] == "sampler"
        s.execute_script(f'load "{tmp_path / ("demo_" + tpl)}"')
    s.execute_script(f'load "{tmp_path / "demo_classical"}"\nnote add Violin1 1.1 A4 1\nrun')
    assert s._last_mix_result["wav_path"].is_file()


def test_step_input_adds_and_advances(tmp_path: Path, qtbot) -> None:
    from PySide6.QtCore import Qt

    from eunomos.gui.widgets.piano_roll import PianoRollWidget

    s, _ = _session(tmp_path)
    w = PianoRollWidget(session=None, executor=s.execute_script)
    qtbot.addWidget(w)
    w.bind_session(s, VIOLIN)
    n0 = len(s.notes(VIOLIN))
    w.step_btn.setChecked(True)
    t0 = w.canvas.step_tick
    qtbot.keyClick(w.canvas, Qt.Key.Key_Z)
    qtbot.keyClick(w.canvas, Qt.Key.Key_Q)
    new = [n for n in s.notes(VIOLIN) if n.pitch in (60, 72) and n.start in (t0, t0 + 240)]
    assert len(s.notes(VIOLIN)) == n0 + 2 and len(new) == 2 and w.canvas.step_tick == t0 + 480
    w.detach()
