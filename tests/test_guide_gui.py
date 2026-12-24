"""選項格、彈旋律的視窗與「帶我做」。"""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from eunomos.console import ConsoleSession
from eunomos.console.parser import parse_script
from eunomos.gui.widgets import keys
from eunomos.gui.widgets.chat_panel import HELLO, ChatPanel
from eunomos.gui.widgets.guide_dialog import GuideDialog
from eunomos.gui.widgets.hum_dialog import HumDialog


@pytest.fixture
def session(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    for name in ("warm", "_open"):
        monkeypatch.setattr(keys.KeySound, name, lambda self: None)  # 測試時不發聲
    monkeypatch.setattr(keys.KeySound, "phrase", lambda self, notes, bpm, key="piano", tag=None: self.__dict__.setdefault("heard", []).append((notes, key)))
    monkeypatch.setattr(keys, "input_names", lambda: [])
    return ConsoleSession(workspace_dir=tmp_path / "ws", projects_dir=tmp_path / "projects", host_kind="fake")


def test_options_are_chosen_or_typed_and_stay_in_step_with_commands(session):
    chat = ChatPanel(session)
    chat.options_btn.setChecked(True)
    card = chat.options
    assert not card.isHidden()
    card.bpm.lineEdit().setText("93")
    card.bpm.lineEdit().editingFinished.emit()
    card.style.lineEdit().setText("八〇年代的城市流行")
    card.style.lineEdit().editingFinished.emit()
    card.mode.setCurrentIndex(card.mode.findData("dorian"))
    card.mode.activated.emit(card.mode.currentIndex())
    card.picker.boxes["piano"].setChecked(True)
    card.picker.boxes["cello"].setChecked(True)
    w = session.wish
    assert (w.bpm, w.style, w.mode, w.root, w.players) == (93, "八〇年代的城市流行", "dorian", "", ["piano", "cello"])
    assert "93" in chat.wish_label.toolTip()
    card.length.lineEdit().setText("很久")
    card.length.lineEdit().editingFinished.emit()
    assert not card.error.isHidden() and w.seconds is None and card.length.currentText() == "交給 Eunomos"
    session.execute_script("song want bpm slow\nsong want beats 3")
    chat.sync()
    assert card.bpm.currentText() == "慢慢走" and card.beats.currentData() == "3"
    card.clear_btn.click()
    assert not session.wish and card.bpm.currentText() == "交給 Eunomos" and not card.picker.chosen()


def test_typing_is_the_first_thing_the_chat_offers(session):
    chat = ChatPanel(session)
    sent = []
    chat.command_requested.connect(sent.append)
    assert "打字" in chat.input.placeholderText() and "例如" not in HELLO and chat.mode.buttons["talk"].text() == "打字"
    QTest.keyClicks(chat.input, "a slow song")
    QTest.keyClick(chat.input, Qt.Key.Key_Return)
    assert sent == ['ai "a slow song"']


def test_notes_from_the_computer_keyboard(session):
    d = HumDialog(session, lambda s: None)
    d.set_way("step")
    for k in ("Z", "C"):
        QTest.keyClick(d.keys, getattr(Qt.Key, f"Key_{k}"))
    d.length.setCurrentIndex(d.length.findData(0.5))
    d.rest_btn.click()
    QTest.keyClick(d.keys, Qt.Key.Key_Q)
    assert [(n.start, n.dur, n.pitch) for n in session.hummed.notes] == [(0, 1, 60), (1, 1, 64), (2.5, .5, 72)]
    d.back_btn.click()
    d.back_btn.click()
    assert [n.pitch for n in session.hummed.notes] == [60, 64]
    d.bpm.setValue(120)
    assert session.hummed.bpm == 120 and [n.start for n in session.hummed.notes] == [0, 1]
    d.again_btn.click()
    assert session.hummed is None

    d.set_way("play")
    session.execute_script("song want bpm 60\nsong want key C major")
    t = 100.0
    for p, a, b in ((60, 0, .45), (62, .52, .95), (64, 1.0, 1.9), (67, 12.0, 12.9)):  # 停下來想了十秒
        d._key_down(p, t + a)
        d._key_up(p, t + b)
    assert [n.pitch for n in session.hummed.notes] == [60, 62, 64, 67]
    assert session.hummed.notes[-1].start <= 4.5
    d.close()


def _until(ok, seconds=5.0):
    end = time.monotonic() + seconds
    while not ok() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert ok()


def test_walking_through_every_step(session, monkeypatch):
    wrote = []
    monkeypatch.setattr(type(session.runtime), "missing", staticmethod(lambda: []))
    monkeypatch.setattr(session.runtime, "language", lambda: None)
    monkeypatch.setattr("eunomos.ai.idea.wonder", lambda lm, text, seed: {"question": "門簾後面是誰？", "voices": ["clarinet", "koto", "cello", "flute", "harp"]})
    d = GuideDialog(session, lambda pic, script: wrote.append((pic, script)) or True)
    assert not d.next_btn.isEnabled()
    d.place.setPlainText('外婆家的後門，風把"門簾"吹起來。')
    d.next_btn.click()
    for i in range(6):
        d._tap(i * 0.75)
    d.beats_pick.buttons["3"].click()
    assert d.bpm == 80 and d.beats == 3
    _until(lambda: d.question == "門簾後面是誰？")
    d.next_btn.click()
    assert d.title.text() == "門簾後面是誰？"
    d.answer.setPlainText("她在剝豆子")
    d.next_btn.click()
    d.colour_cards["dorian"].click()
    assert "多利安" in d.note.text()
    d.next_btn.click()
    for i, k in enumerate("ADFS"):
        p = d.pads.pitch_of(k)
        d._pad_down(p, 10 + i * 0.75)
        d._pad_up(p, 10 + i * 0.75 + 0.6)
    seed = [n.pitch for n in d.seed]
    assert seed == [d.pads.pitches[i] for i in (0, 2, 3, 1)]
    d.next_btn.click()
    for how in ("higher", "slow", "home"):
        d.grow_cards[how].click()
        d.keep_btn.click()
    assert len(d.lines) == 4 and not d.grow_cards["again"].isEnabled()
    d.next_btn.click()
    assert d.voices[0] == "clarinet"
    d.voice_cards["0"].click()
    assert d.voice == "clarinet" and d.sound.heard[-1][1] == "clarinet"
    d.next_btn.click()
    assert d.next_btn.text() == "寫成歌" and not d.next_btn.isEnabled()
    d.curve.line = [0.1] * 24 + [0.5] * 24 + [0.95] * 24 + [0.3] * 24
    d.curve._at = (0, 0.1)
    d.curve.mouseReleaseEvent(None)
    d.curve.turn = 3
    d.next_btn.click()
    pic, script = wrote[0]
    assert pic == "外婆家的後門，風把”門簾”吹起來，她在剝豆子"
    ops = [c.args[:2] for c in parse_script(script) if c.op in ("song", "hum")]
    assert ("want", "lead") in ops and ("want", "turn") in ops and ("mine", pic) in ops
    # 音符和節拍真的能照著指令放回去
    session.execute_script("\n".join(script.splitlines()[:4]))
    assert [n.pitch for n in session.hummed.notes][:4] == seed and (session.hummed.bpm, session.hummed.beats, session.hummed.mode) == (80, 3, "dorian")


def test_every_step_can_be_left_to_eunomos(session):
    wrote = []
    d = GuideDialog(session, lambda pic, script: wrote.append(script) or True)
    for _ in range(8):
        if not wrote:
            d.skip_btn.click()
    assert "song auto" in wrote[0].splitlines() and 'mine' not in wrote[0]


def test_every_step_after_the_first_can_be_left_to_eunomos(session):
    wrote = []
    d = GuideDialog(session, lambda pic, script: wrote.append(script) or True)
    d.place.setPlainText("夜裡的渡船")
    d.next_btn.click()
    while not wrote:
        d.skip_btn.click()
    assert 'song mine "夜裡的渡船"' in wrote[0] and "hum" not in wrote[0]


def test_drawing_a_line_makes_a_seed(session):
    d = GuideDialog(session, lambda *_: True)
    d.bpm, d.mode = 90.0, "lydian"
    d.seed_way.buttons["draw"].click()
    d._drawn([(i / 50, i / 50) for i in range(50)])
    assert len(d.seed) >= 3 and d.seed[0].pitch < d.seed[-1].pitch
