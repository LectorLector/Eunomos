"""用說的微調：小模型多做、做錯的事要擋下來。"""

import pytest

from eunomos.ai.refine import refine


def ask(said, *does, amount=0):
    class LM:
        def ask(self, *a, **k):
            return {"actions": [{"do": d, "amount": amount} for d in does], "say": ""}

    return [(w.do, w.amount) for w in refine(LM(), said, "鋼琴，第 9～10 小節", "C4 E4")[0]]


@pytest.mark.parametrize("said", ["最後輕下來", "end softly"])
def test_softening_never_deletes(said):
    assert ask(said, "fade", "legato", "remove") == [("fade", 0)]
    assert ask(said, "remove") == [("fade", 0)]


def test_deleting_needs_the_word():
    assert ask("這裡怪怪的", "remove") == [("talk", 0)]
    assert ask("這幾個音刪掉", "remove") == [("remove", 0)]


@pytest.mark.parametrize("said,by", [("往上移一點", 3), ("低一點", -3), ("a little higher", 3), ("move it down", -3)])
def test_moving_keeps_the_notes(said, by):
    assert ask(said, "climb", "louder") == ask(said, "bolder") == [("pitch", by), ("scale", 0)]


def test_exact_steps_are_kept():
    assert ask("升高 2 個半音", "pitch", amount=2) == [("pitch", 2)]
    assert ask("高八度", "climb") == [("pitch", 12)]


def test_nothing_extra():
    assert ask("這裡重寫，更熱鬧", "busier", "swing", "louder") == [("busier", 0)]
    assert ask("往上走", "climb") == [("climb", 0)]
    assert ask("這是什麼和弦", "talk") == [("talk", 0)]
