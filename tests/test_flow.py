"""做新歌的流程：聊想法 → 三條主旋律 → 段落 → 初稿。用假模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication, QPushButton

from eunomos.ai import tunes
from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.talk import SLOTS
from eunomos.console import ConsoleSession, flow_commands
from eunomos.console.executor import ConsoleExecutionError
from eunomos.gui.widgets import keys
from eunomos.gui.widgets.chat_panel import ChatPanel
from eunomos.gui.widgets.flow_cards import PageCard, PlanCard, TuneCard

from .test_song import do, session, snap  # noqa: F401


@pytest.fixture(autouse=True)
def fast(request, tmp_path, monkeypatch):
    """每條旋律只寫一批；試聽檔每次要幾秒，只有一個測試真的做。"""
    monkeypatch.setattr(tunes, "BATCHES", 1)
    monkeypatch.setattr(flow_commands, "MUSIC_SLOTS", 2)
    if "real_sound" not in request.fixturenames:
        wav = tmp_path / "a" / "b" / "c" / "d" / "tune.wav"
        wav.parent.mkdir(parents=True)
        sf.write(str(wav), np.zeros((48000, 2)), 48000)
        monkeypatch.setattr(ConsoleSession, "_listen_to", lambda self, t: setattr(t, "audio", str(wav)))


@pytest.fixture
def real_sound():
    return True


def talked(s, *page):
    do(s, "song start 下雨天的便利商店")
    for k, v in page or (("題材", "下雨天的便利商店"), ("速度", "慢慢的")):
        do(s, f'song page {k} "{v}"')


def planned(s, *page):
    talked(s, *page)
    do(s, "song tunes")
    do(s, "song tune 2")


def test_talk_keeps_his_own_words_and_asks_one_thing(session):  # noqa: F811
    r = do(session, "song start 下雨天的便利商店")
    flow = session.flow
    assert any("下雨天的便利商店" in x for v in flow.talk.page.values() for x in v)  # 原話，一個字都沒改
    assert flow.step == ("ask" if r.data["ask"] else "page")
    while flow.step == "ask":
        r = do(session, "song talk 不知道")
        flow = session.flow
    assert sum(who == "你" for who, _ in flow.talk.log) <= 6
    do(session, 'song page 氣氛 "安靜；有點冷"')
    assert flow.talk.page["氣氛"] == ["安靜", "有點冷"]
    do(session, "song page 氣氛")
    assert not flow.talk.page["氣氛"]
    with pytest.raises(ConsoleExecutionError, match="沒有「顏色」"):
        do(session, "song page 顏色 藍")


def test_preview_sounds_and_old_ones_are_cleaned(session, real_sound):  # noqa: F811
    talked(session)
    do(session, "song tunes")
    do(session, "song tune 1 bpm 77")
    do(session, "song tune 1 bpm 90")
    x, sr = sf.read(session.flow.tunes[0].audio)
    assert len(x) / sr > 5 and np.abs(x).max() > 0.01
    assert len(list((Path(session.workspace_dir) / "tunes").glob("t*"))) <= 5
    assert session.recipe is None


def test_three_tunes_are_changed_and_rewritten(session):  # noqa: F811
    talked(session)
    do(session, "song tunes")
    ts = session.flow.tunes
    assert len(ts) == 3 and session.flow.step == "tunes" and all(Path(t.audio).is_file() and t.line() for t in ts)
    assert session.recipe is None  # 還沒選，不會多出專案
    do(session, "song tune 1 bpm 77")
    assert session.flow.tunes[0].bpm == 77 and Path(session.flow.tunes[0].audio).is_file()
    new = next(k for k in ("clarinet", "violin", "flute") if k not in (ts[1].lead, ts[1].back))
    before = [n.pitch % 12 for n in ts[1].line()]
    do(session, f"song tune 2 lead {new}")
    t = session.flow.tunes[1]
    assert t.lead == new and {n.program for n in t.line()} == {INSTRUMENTS[new].program}
    assert [n.pitch % 12 for n in t.line()] == before  # 音不變，只移八度
    keep = session.flow.tunes[0].notes
    do(session, "song tunes 3")
    assert session.flow.tunes[0].notes == keep and len(session.flow.tunes) == 3


def test_plan_is_changed_by_hand_before_and_after_writing(session):  # noqa: F811
    planned(session)
    song, state = session.song, session.recipe["ui"]["song"]
    assert state["theme"] and not state["versions"] and session.flow.step == "plan"
    count = len(song.sections)
    do(session, "song set 1 bars 6")
    assert session.song.sections[0].bars == 6
    assert session.recipe["sections"][1]["bar_start"] == 7  # 後面的段落跟著往後
    free = next(i for i, x in enumerate(song.sections, 1) if x.relation != "theme")
    do(session, f"song cut {free}")
    assert len(session.song.sections) == count - 1
    theme = next(i for i, x in enumerate(session.song.sections, 1) if x.relation == "theme")
    with pytest.raises(ConsoleExecutionError, match="主旋律"):
        do(session, f"song cut {theme}")
    do(session, "song write")
    full = snap(session)
    assert any(full.values()) and not session.stale()
    with pytest.raises(ConsoleExecutionError, match="bars"):
        do(session, "song set 1 bars 8")
    e = session.song.sections[0].energy
    do(session, f"song set 1 energy {e - 1 if e > 1 else 2}")
    assert session.stale() == [0]
    end = session.song.sections[0].bars * session.song.beats * 480
    do(session, "song write changed")
    now = snap(session)
    assert not session.stale()
    assert {k: [n for n in v if n[0] >= end] for k, v in now.items()} == {k: [n for n in v if n[0] >= end] for k, v in full.items()}
    with pytest.raises(ConsoleExecutionError, match="沒有改過"):
        do(session, "song write changed")


def test_the_chosen_tune_is_sung_in_the_song(session):  # noqa: F811
    planned(session)
    t = session.flow.tunes[1]
    line = [n.pitch % 12 for n in t.line()]
    do(session, "song write")
    song = session.song
    i = next(k for k, x in enumerate(song.sections) if x.relation == "theme")
    a = song.start_bar(i) * song.beats * 480
    lead = [tr["id"] for tr in session.recipe["tracks"] if INSTRUMENTS[song.sections[i].lead].program == tr.get("program")]
    sung = [n[1] % 12 for k in (lead or snap(session)) for n in snap(session)[k] if a <= n[0] < a + t.bars * song.beats * 480]
    assert sung[:4] == line[:4] or set(line[:6]) <= set(sung)


def test_going_back_keeps_the_song_and_survives_a_restart(session, tmp_path):  # noqa: F811
    planned(session)
    first = Path(session.recipe_path)
    do(session, "song write")
    do(session, "save")
    do(session, "song back")
    assert session.flow.step == "tunes" and session.recipe_path == first
    do(session, "song tune 1")
    assert Path(session.recipe_path) != first and first.is_file()  # 重選會另外開一首
    again = ConsoleSession(workspace_dir=tmp_path / "ws2", projects_dir=tmp_path / "projects", host_kind="fake")
    assert again.flow is not None and [t.notes for t in again.flow.tunes] == [t.notes for t in session.flow.tunes]
    again._flow_path().write_text("{壞掉", encoding="utf-8")
    assert ConsoleSession(workspace_dir=tmp_path / "ws3", projects_dir=tmp_path / "projects", host_kind="fake").flow is None


def test_a_hummed_tune_joins_the_flow(session):  # noqa: F811
    talked(session)
    do(session, "song tunes")
    do(session, "hum notes 60:1 62:1 64:1 67:1 64:1 62:1 60:2")
    do(session, "hum tune")
    t = session.flow.tunes[-1]
    assert t.own and len(session.flow.tunes) == 4 and [n.pitch % 12 for n in t.line()] == [0, 2, 4, 7, 4, 2, 0]
    do(session, "song tunes")
    assert session.flow.tunes[-1].own and len(session.flow.tunes) == 4  # 重寫三條，自己的留著
    do(session, "song tune 4")
    assert session.recipe["ui"]["song"]["hum"]
    do(session, "song write")
    assert any(snap(session).values())


def test_what_he_says_about_the_tunes_is_done(session):  # noqa: F811
    talked(session)
    do(session, "song tunes")
    was = session.flow.tunes[1].bpm
    line = session.flow.tunes[1].notes
    do(session, "song say 第二條慢一點")
    assert session.flow.tunes[1].bpm < was and session.flow.tunes[1].notes == line
    do(session, "song say 就用第三條")
    assert session.flow.chosen == 3 and session.recipe is not None


@pytest.fixture
def quiet(monkeypatch):
    QApplication.instance() or QApplication([])
    for name in ("warm", "_open"):
        monkeypatch.setattr(keys.KeySound, name, lambda self: None)


def test_cards_follow_the_flow(session, quiet):  # noqa: F811
    chat = ChatPanel(session)
    sent: list[str] = []

    def go(line):
        chat.show_results([do(session, line)])

    chat.command_requested.connect(sent.append)
    go("song start 下雨天的便利商店")
    if chat._step == "ask":
        chat.input.setPlainText('大概"兩分鐘"')
        chat._send()
        assert sent[-1].startswith("song talk ")
    go("song page")
    card = chat._cards[0]
    assert isinstance(card, PageCard) and list(card.fields) == list(SLOTS)
    card.fields["氣氛"].setPlainText("安靜，有點冷")
    card.fields["氣氛"].left.emit()
    assert session.flow.talk.page["氣氛"] == ["安靜，有點冷"]
    card.go.click()
    assert sent[-1] == "song auto\nsong write\nbalance\nrun"
    card.hear.click()
    assert sent[-1] == "song tunes"
    go(sent[-1])
    cards = chat._cards
    assert [type(c) for c in cards] == [TuneCard] * 3 and not card.isEnabled()
    cards[1].play_btn.click()
    assert chat._tunes.isActive() and chat._tunes.sound.playing
    cards[1].play_btn.click()
    assert not chat._tunes.isActive()
    cards[0].bpm.setValue(77)
    cards[0].bpm.editingFinished.emit()
    assert sent[-1] == "song tune 1 bpm 77"
    chat.input.setPlainText("第二條慢一點")
    chat._send()
    assert sent[-1] == 'song say "第二條慢一點"'
    cards[2].use.click()
    go(sent[-1])
    plan = chat._cards[0]
    assert isinstance(plan, PlanCard) and chat._step == ""
    plan.rows[0]["power"].choose(5 if plan.song.sections[0].energy != 5 else 4)
    assert session.song.sections[0].energy == plan.rows[0]["power"].value
    plan.go.click()
    assert sent[-1].splitlines() == ["song write", "balance", "run"]
    do(session, "song write")
    chat._plan()
    plan = chat._cards[0]
    assert not plan.go.isEnabled() and not plan.rows[0]["bars"].isEnabled()
    plan.rows[0]["power"].choose(plan.rows[0]["power"].value - 1)
    assert plan.go.isEnabled() and session.stale() == [0]


def test_half_done_song_is_offered_on_opening(session, quiet):  # noqa: F811
    talked(session)
    chat = ChatPanel(session)
    sent: list[str] = []
    chat.command_requested.connect(sent.append)
    next(b for b in chat.findChildren(QPushButton) if b.text() == "接著做").click()
    assert sent == ["song resume"]
    chat.show_results([do(session, "song resume")])
    assert isinstance(chat._cards[0], PageCard)


def test_plain_words_are_not_left_to_the_model():
    from eunomos.console.flow_commands import FlowCommandsMixin as F

    said = {"第二條快一點": "這一條快一點", "第三條太快了": "這一條慢一點", "第一條換成單簧管": "這一條換樂器", "就用第三條": "就用這一條",
            "第一條重寫": "這一條重寫，要不一樣的", "三條都不喜歡": "全部重寫", "第二條有點悶": ""}
    assert {k: F._plainly(k) for k in said} == said


def test_what_he_named_is_kept(session):  # noqa: F811
    assert tunes.named("電鋼琴和大提琴") == ["electric_piano", "cello"]  # 電鋼琴不是鋼琴
    assert tunes.paces("慢慢的") == ["still", "slow"] and "running" not in tunes.paces("不要太快") and len(tunes.paces("")) == 5
    strings = set(tunes.FAMILIES["弦樂"])
    for _ in range(3):
        planned(session, ("題材", "空空的教室"), ("用途", "放在影片最後，兩分鐘"), ("聲音", "鋼琴跟弦樂就好"), ("速度", "慢慢的"), ("不要", "不要太吵"))
        band = set(session.song.palette)
        assert "piano" in band and band & strings and band <= {"piano", *strings}
        assert all(t.bpm <= 80 and "兩分鐘" not in t.source for t in session.flow.tunes)
        planned(session, ("題材", "空空的教室"), ("聲音", "吉他"), ("不要", "不要弦樂"))
        band = set(session.song.palette)
        assert band & set(tunes.FAMILIES["吉他"]) and not band & strings


def test_no_drums_is_never_an_answer_about_speed():
    from eunomos.ai.talk import Talk

    class Wrong:
        def ask(self, *a, **k):
            return {"kind": "速度"}

    for said, slot in (("不要鼓", "不要"), ("不要太快", "速度"), ("弦樂就好", "聲音")):
        t = Talk(now="速度")
        t.hear(Wrong(), said)
        assert t.page[slot] == [said]
