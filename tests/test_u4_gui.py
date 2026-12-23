"""U4 音訊軌介面：匯入、拖曳移動／修剪／淡化、右鍵切割、新軌即時可播、片段超出 MIDI 長度（合成正弦波）。"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from eunomos.gui.widgets import arrangement_view as av
from tests.test_phase3 import _make_mini_project

SR = 48000


def _mouse(c, kind, x, y):
    p, btn = QPointF(float(x), float(y)), Qt.MouseButton.LeftButton
    nb = Qt.MouseButton.NoButton
    ev = QMouseEvent(kind, p, c.mapToGlobal(p), nb if kind == QEvent.Type.MouseMove else btn, btn if kind != QEvent.Type.MouseButtonRelease else nb, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(c, ev)


def _drag(c, x0, x1, y):
    _mouse(c, QEvent.Type.MouseButtonPress, x0, y)
    for i in range(1, 5):
        _mouse(c, QEvent.Type.MouseMove, x0 + (x1 - x0) * i / 4, y)
    _mouse(c, QEvent.Type.MouseButtonRelease, x1, y)


@pytest.fixture()
def env(qtbot, tmp_path):
    proj = _make_mini_project(tmp_path)
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    win = EunomosMainWindow(session=s, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.resize(1440, 900)
    win.show()
    win.execute_console_text(f'load "{proj}"')
    t = np.arange(3 * SR) / SR
    wav = tmp_path / "take.wav"
    sf.write(str(wav), np.stack([0.5 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1), SR, subtype="FLOAT")
    QApplication.processEvents()
    return win, s, win.arrangement_view, win.arrangement_view.canvas, wav


def _lane_y(c, tid="Vox"):
    i = [ln.track_id for ln in c._lanes].index(tid)
    return i, c._ys[i] + 22


def _act(menu, text):
    return next(a for a in menu.actions() if a.text().startswith(text))


def test_import_via_menu_then_drag_move_trim_fade_split(env, monkeypatch):
    win, s, arr, c, wav = env
    win.execute_console_text("audio add Vox")
    i, y = _lane_y(c)
    monkeypatch.setattr(av, "_pick_audio_file", lambda parent=None: str(wav))
    _act(arr.build_context_menu(QPointF(c._time_to_x(2.0), y)), "匯入音訊").trigger()
    (clip,) = s.audio_clips("Vox")
    assert clip["start"] == 2.0 and len(c._lanes[i].clips) == 1 and c.grab().toImage().width() > 0  # 含波形繪製
    pps, h0 = c._px_per_sec, len(s.history)

    _drag(c, c._time_to_x(3.5), c._time_to_x(3.5) + pps, y)  # 移動 +1 秒（吸附拍線）
    assert s.history[h0:] == ["clip move Vox c1 3s"] and s.audio_clips("Vox")[0]["start"] == 3.0
    x1 = c._time_to_x(6.0)  # 終點
    _drag(c, x1 - 2, x1 - 2 - pps, y)
    assert s.history[-1] == "clip trim Vox c1 end 5s" and abs(s.audio_clips("Vox")[0]["length_s"] - 2.0) < 1e-9
    x0 = c._time_to_x(3.0)
    _drag(c, x0 + 1, x0 + 1 + pps / 2, y)  # 起點：4 px 內是修剪邊緣
    assert s.history[-1] == "clip trim Vox c1 start 3.5s"
    r = c._clip_rect(i, s.audio_clips("Vox")[0])
    _drag(c, r.left(), r.left() + pps / 2, r.top() + 3)  # 左上角淡入把手
    assert s.history[-1] == "clip fade Vox c1 in 0.5" and s.audio_clips("Vox")[0]["fade_in_s"] == 0.5
    assert len(s.history) - h0 == 4 and len(win._open_piano_rolls) == 0
    _act(arr.build_context_menu(QPointF(c._time_to_x(4.2), y)), "在此切割").trigger()
    assert [(k["id"], k["start"]) for k in s.audio_clips("Vox")] == [("c1", 3.5), ("c2", 4.0)]
    assert s.history[-1] == "clip split Vox c1 4s" and "# 滑鼠 › clip split Vox c1 4s" in win.command_console.console_log.toPlainText()


def test_new_audio_track_plays_without_reload_and_clip_past_midi_end(env):
    win, s, arr, c, wav = env
    win.execute_console_text("run")
    eng = win.realtime_engine
    n0 = eng.n_samples
    assert n0 > 0
    calls: list[int] = []
    orig = win._reload_realtime_if_stems_ready
    win._reload_realtime_if_stems_ready = lambda: (calls.append(1), orig())[1]
    short = wav.with_name("short.wav")
    sf.write(str(short), sf.read(str(wav), dtype="float32")[0][: SR // 2], SR, subtype="FLOAT")
    win.execute_console_text("audio add Vox", source="mouse")
    win.execute_console_text(f'clip import Vox "{short}" at 0.5s', source="mouse")
    assert "Vox" in eng.track_ids and not calls and eng.n_samples == n0  # 新軌直接加槽，不重載
    assert float(np.abs(eng._raw_stems["Vox"]).max()) > 0.4
    win.execute_console_text("clip move Vox c1 30s", source="mouse")  # 超出 MIDI 長度：全部分軌延長
    st = s._stem_state
    assert st["n_samples"] >= 31 * SR and eng.n_samples == st["n_samples"] and len(calls) == 1
    assert float(np.abs(st["stems"]["Vox"][:, 30 * SR : 31 * SR]).max()) > 0.4
    assert all(v.shape[1] == st["n_samples"] for v in st["stems"].values())
    win.execute_console_text("undo", source="mouse")  # 回到 0.5s：即時層的乾聲跟著回來
    assert float(np.abs(eng._raw_stems["Vox"][:, SR // 2 : SR]).max()) > 0.4 and not eng._raw_stems["Vox"][:, 30 * SR :].any()
