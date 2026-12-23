"""使用者自己說的話再長，也要整句看得到。"""

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from tests.test_u2_pianoroll import env  # noqa: F401


@pytest.mark.parametrize("text", ["好", "想寫一首颱風天停電，全家點著蠟燭聊天的歌", "a song about a stormy night when the power goes out and the family talks by candlelight" * 2])
def test_long_message_is_not_cut(env, text):  # noqa: F811
    chat = env[0].chat
    chat.me(text)
    for _ in range(5):
        QApplication.processEvents()
    w = [x for x in chat.findChildren(QLabel) if x.objectName() == "ChatMe"][-1]
    assert w.height() >= w.heightForWidth(w.width())


def test_replies_have_no_command_marks(env):  # noqa: F811
    chat = env[0].chat
    chat.say("`Violin` 加了 2 個換氣")
    assert "Violin 加了 2 個換氣" in [x.text() for x in chat.findChildren(QLabel) if x.objectName() == "ChatSay"]
