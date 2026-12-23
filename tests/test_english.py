"""英文介面：每一句都有英文、使用者的話不會被改、用英文聊天後面每一步照樣聽得懂。"""

import ast
import json
import re
from pathlib import Path

import pytest

from eunomos import speak
from eunomos.console import ConsoleSession
from eunomos.console.parser import parse_command_line as P

ROOT = Path(__file__).resolve().parent.parent
SCREEN = ["gui", "console", "engine", "files.py", "ai/runtime.py", "ai/fetch.py", "ai/plan.py", "ai/instruments.py"]
NOT_SHOWN = {  # 模型看的、比對用的、寫進檔案的
    "retouch_commands.py", "listen.py", "auto_mix.py", "measure.py", "words.py",
}
FOR_THE_MODEL = re.compile("他正在聽幾條|他要做什麼|他說的是哪|他已經決定|換成哪一件|^(就用|補充|全部重寫|這一條)|[^ ]\\|[^ ]|^[一二三四五兩]$|^語言 Language$|^song talk")


@pytest.fixture
def en(tmp_path, monkeypatch):
    monkeypatch.setenv("EUNOMOS_CONFIG_DIR", str(tmp_path / "config"))
    speak.use("en")
    yield tmp_path
    speak.use("zh")


def _shown(path: Path) -> set[str]:
    """這個檔案裡的中文字串；f 字串變成 {0}、{1} 的樣板。"""
    tree, skip, out = ast.parse(path.read_text(encoding="utf-8")), set(), set()
    for x in ast.walk(tree):
        if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant):
            skip.add(id(x.value))
        if isinstance(x, ast.JoinedStr):
            skip |= {id(v) for v in x.values}
            n = iter(range(99))
            out.add("".join(v.value if isinstance(v, ast.Constant) else "{%d}" % next(n) for v in x.values))
    out |= {x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in skip}
    return {s for s in out if speak.HAN.search(s) and not re.search(r"\(\?|\\d|\\s|\[\^|\)\|\(", s)}


def test_every_sentence_on_screen_has_english(en):
    files = [f for s in SCREEN for f in ([ROOT / "eunomos" / s] if s.endswith(".py") else (ROOT / "eunomos" / s).rglob("*.py")) if f.name not in NOT_SHOWN]
    left = {f"{f.name}: {s}" for f in files for s in _shown(f) if speak.unknown(s) and not FOR_THE_MODEL.search(s.strip())}
    assert not left, "這些句子還沒有英文，加進 assets/english.json：\n" + "\n".join(sorted(left))


def test_the_book_keeps_its_blanks():
    book = json.loads((ROOT / "assets" / "english.json").read_text(encoding="utf-8"))
    holes = lambda s: set(re.findall(r"\{\d+\}", s))  # noqa: E731
    assert not [zh for zh, en in book.items() if holes(zh) != holes(en) or (speak.HAN.search(en) and "Language" not in en)]


def test_sentences_are_put_together(en):
    assert speak.tr("鋼琴唱，大提琴伴奏") == "Piano with the melody, accompanied by Cello"
    assert speak.tr("✓ 已新增匯流排 `Verb`") == "✓ Added bus `Verb`"
    assert speak.tr("Hello") == "Hello"
    assert speak.tr(r"C:\歌\母帶.wav") == r"C:\歌\母帶.wav"
    assert speak.back("Mood") == "氣氛"
    speak.use("zh")
    assert speak.tr("氣氛") == "氣氛"


class LM:
    """假的語言模型：翻譯只換成編號，其他照格式亂答。"""

    book = {"a song about rain": "關於雨的歌", "sad": "難過", "What is the mood": "這首歌的氣氛是什麼"}

    def ask(self, q, schema, seed, temperature=0.9, system=""):
        back = {zh: en for en, zh in self.book.items()}
        rows = dict(re.findall(r"^(t\d+)：(.*)$", q, re.M))
        return {k: self.book.get(v) or back.get(v) or ("English words" if speak.HAN.search(v) else "中文") for k, v in rows.items()}


def test_own_words_come_back_as_typed(en):
    heard = speak.hear(LM(), "a song about rain, sad")
    assert heard == "關於雨的歌，難過" and speak.tr(heard) == "a song about rain, sad"
    assert speak.hear(LM(), "雨天") == "雨天"
    speak.explain(LM(), ["這首歌的氣氛是什麼？"])
    assert speak.tr("這首歌的氣氛是什麼？") == "What is the mood?"
    speak.use("en")  # 關掉再打開還記得
    assert speak.tr("關於雨的歌") == "a song about rain"


def test_own_words_are_not_half_translated(en):
    said = "我阿嬤家的鋼琴"
    assert speak.tr(speak.keep(said)) == said


def test_pages_take_english_names(en):
    s = ConsoleSession(workspace_dir=en / "ws", projects_dir=en / "projects", host_kind="fake")
    s.runtime.language = lambda: LM()
    from eunomos.console.flow_commands import Flow

    s.flow = Flow()
    r = s.execute_command(P('song page mood "sad"'))
    assert s.flow.talk.page["氣氛"] == ["難過"] and "Mood: sad" in speak.tr(r.message)
    s.execute_command(P('song keep "Rain"'))
    text = next((en / "projects" / "Ideas").glob("*.txt")).read_text(encoding="utf-8")
    assert "sad" in text and not speak.HAN.search(text)
