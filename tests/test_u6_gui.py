"""U6 錄音介面：錄音鈕流程、循環鈕、備錄鈕、錄音層拖曳發出的指令（假輸入，不開任何音訊裝置）。"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.gui import EunomosMainWindow, NullAudioBackend
from tests.test_u4_gui import _drag, _mouse

SR = 48000


class FakeInput:
    overflows = 0
    last: "FakeInput | None" = None

    def __init__(self, sr, cb, device):
        self.cb, self.closed = cb, False
        FakeInput.last = self

    def close(self):
        self.closed = True


@pytest.fixture()
def env(qtbot, tmp_path):
    s = ConsoleSession(workspace_dir=tmp_path / "ws", host_kind="fake")
    s.execute_script(f'new song rock "{tmp_path}"\naudio add V')
    win = EunomosMainWindow(session=s, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json", audio_input=FakeInput)
    qtbot.addWidget(win)
    win.resize(1440, 900)
    win.show()
    win.sync_ui_from_recipe(rebuild_strips=True)
    QApplication.processEvents()
    return win, s


def _record(win, seconds):
    be = win.audio_backend
    for i in range(int(seconds * SR / 512)):
        be.t_heard = 50.0 + i * 512 / SR
        be.pull_block(512)
        FakeInput.last.cb(be.t_heard, np.full((2, 512), 0.25, np.float32))


def test_record_button_arms_records_and_renders(env, qtbot):
    win, s = env
    bar = win.transport_bar
    assert bar.rec_btn.isEnabled() and win.act_record.shortcut().toString() == "R"
    errors = []
    win.user_error_occurred.connect(errors.append)
    canvas = win.arrangement_view.canvas
    canvas._selected_lane_idx = [ln.track_id for ln in canvas._lanes].index("V")
    bar.rec_btn.click()  # 沒備錄：自動備錄編曲畫面選取的軌
    assert not errors
    assert s.rec_state["arm"] == "V" and win.is_recording and win.stop_btn.isEnabled()
    _record(win, 1.0)
    win._refresh_transport_and_peaks()
    assert bar.rec_btn.property("recording") and bar.rec_info.isVisible() and bar.rec_time.text() != "00:00.0"
    assert win.realtime_engine.playhead_s > 0.9 and max(bar.input_meter.levels_db) > -20
    assert not win.execute_console_text("undo")[0].ok
    win.stop_btn.click()
    assert not win.is_recording and FakeInput.last.closed and len(s.takes("V")) == 1
    assert not bar.rec_info.isVisible()
    qtbot.waitUntil(lambda: not win.is_task_running(), timeout=60000)
    assert win.realtime_engine.n_samples > 0  # 自動 run


def test_arm_button_and_loop_button(env):
    win, s = env
    drums = next(t["id"] for t in s.recipe["tracks"] if t["instrument_type"] == "sampler")
    win.track_strips[drums].rec_btn.click()
    assert s.rec_state["arm"] == drums and s.history[-1] == f"rec arm {drums}"
    win.track_strips["V"].rec_btn.click()
    assert [t for t, st in win.track_strips.items() if st.rec_btn.isChecked()] == ["V"]
    win.track_strips["V"].rec_btn.click()
    assert s.rec_state["arm"] is None and s.history[-1] == "rec arm off"

    loop = win.transport_bar.loop_btn
    loop.click()
    assert s.loop_range == (1, 4) and loop.isChecked()
    end = win.realtime_engine.loop[1]
    assert end == pytest.approx(win._bar_start_s(5) * win.realtime_engine.sample_rate, abs=1)
    win.execute_console_text("loop 1-2")
    assert win.realtime_engine.loop[1] < end
    loop.click()
    assert win.realtime_engine.loop is None and s.loop_range == (1, 2)


def test_take_lane_drag_and_double_click(env):
    win, s = env
    win.track_strips["V"].rec_btn.click()
    for _ in range(2):
        win.toggle_record()
        _record(win, 8.0)
        win.toggle_record()
        win.realtime_engine.seek(0.0)
        if win._active_worker is not None:
            win._active_worker.wait()
            QApplication.processEvents()
    assert len(s.takes("V")) == 2
    c = win.arrangement_view.canvas
    i = [ln.track_id for ln in c._lanes].index("V")
    r = c.take_toggle_rect(i).center()
    h = c.height()
    _mouse(c, QEvent.Type.MouseButtonPress, r.x(), r.y())
    _mouse(c, QEvent.Type.MouseButtonRelease, r.x(), r.y())
    assert "V" in c._open_takes and c.height() >= h and c.grab().width() > 0
    row = c.take_row_rect(i, 0)
    _drag(c, c._time_to_x(2.0), c._time_to_x(4.0), row.center().y())
    assert s.history[-1] == "take use V 1 2s 4s"
    p = QPointF(c._time_to_x(5.0), row.center().y())
    for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease):
        _mouse(c, kind, p.x(), p.y())
    assert s.history[-1] == "take use V 1"
    acts = [a.text() for a in win.arrangement_view.build_context_menu(p).actions()]
    assert "刪除第 1 次錄音" in acts
    assert any(a.text().startswith("試彈") for a in win.build_rec_menu().actions())


def test_failed_alignment_keeps_raw_audio(env, monkeypatch):
    win, s = env
    errors = []
    win.user_error_occurred.connect(errors.append)
    s.execute_script("rec arm V")
    win.toggle_record()
    _record(win, 0.5)
    monkeypatch.setattr(s, "finish_audio_recording", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    win.stop_recording()
    raw = list((s._project_dir() / "audio").glob("rec_V_raw_*.wav"))
    assert not win.is_recording and len(raw) == 1 and raw[0].name in errors[-1]


def test_preset_dialog_opens_from_menu_and_saves_plugin_state(env, qtbot, tmp_path, monkeypatch):
    from pathlib import Path

    from eunomos.gui import preset_dialog

    class Proc:
        def is_alive(self):
            return False

    win, s = env
    opened = []
    monkeypatch.setattr(preset_dialog.PresetCaptureDialog, "exec", lambda self: opened.append(self) or 0)
    s.presets_dir = tmp_path / "pre"
    win._on_preset_dialog()
    dlg = opened[0]
    vst = tmp_path / "X.vst3"
    vst.write_bytes(b"x")
    dlg.host_kind = "pedalboard"
    monkeypatch.setattr(preset_dialog, "launch_native_editor", lambda p, i, out: Path(out).write_bytes(b"state") and Proc())
    dlg.name_edit.setText("a")
    dlg.vst_edit.setText(str(vst))
    dlg.capture_btn.click()
    qtbot.waitUntil(lambda: dlg.saved_path is not None, timeout=3000)
    assert (tmp_path / "pre" / "a.bin").read_bytes() == b"state"


def test_vst3_bundle_resolves_to_inner_binary(tmp_path):
    from eunomos.engine.plugin_host import stage_ascii_path

    inner = tmp_path / "P.vst3" / "Contents" / "x86_64-win" / "P.vst3"
    inner.parent.mkdir(parents=True)
    inner.write_bytes(b"x")
    assert stage_ascii_path(tmp_path / "P.vst3") == inner


def test_new_project_from_start_page(qtbot, tmp_path):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLineEdit

    s = ConsoleSession(workspace_dir=tmp_path / "w s", host_kind="fake")
    win = EunomosMainWindow(session=s, audio_backend=NullAudioBackend(), config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    win.show()

    def fill():
        dlg = QApplication.activeModalWidget()
        assert isinstance(dlg, QDialog)
        ok = dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        name = dlg.findChildren(QLineEdit)[0]
        assert ok.isEnabled() and name.text()  # 什麼都不填也能直接建立
        name.clear()
        assert not ok.isEnabled()
        name.setText("我的 歌")
        ok.click()

    QTimer.singleShot(200, fill)
    win.empty_new_btn.click()
    assert s.recipe is not None and s.recipe["tracks"]
    assert not win.empty_new_btn.isVisible()
