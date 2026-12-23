"""記得使用者喜歡什麼。

模型不訓練，只調整「哪個版本先拿出來」。使用者從幾個版本裡選了一個，就看它和其他版本差在哪裡，
往那個方向挪一小步。只存在自己的設定資料夾裡。
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from eunomos.files import write_text

FEATURES = ("notes_per_beat", "breath", "harmony", "rhythm", "voices", "surprise")
STEP, LIMIT = 0.15, 1.0
# 起點：最早試聽時最受喜歡的兩段都比較滿、聲部比較多，後來又嫌第一首太簡單
FIRST = {"notes_per_beat": 0.1, "voices": 0.07}


class Taste:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.weights = {k: FIRST.get(k, 0.0) for k in FEATURES}
        self.used: list[str] = []  # 以前寫過的歌的畫面，新歌要避開
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            self.weights.update({k: float(v) for k, v in d["weights"].items() if k in FEATURES})
            self.used = [str(x) for x in d["used"]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        d = {"weights": {k: round(v, 3) for k, v in self.weights.items()}, "used": self.used[-40:]}
        write_text(self.path, json.dumps(d, ensure_ascii=False, indent=2))

    def score(self, one: dict[str, float], pool: list[dict[str, float]]) -> float:
        """這個版本有多合使用者的口味，相對於同一批的其他版本。"""
        return sum(w * _place(k, one, pool) for k, w in self.weights.items() if w)

    def learn(self, chosen: dict[str, float], pool: list[dict[str, float]]) -> None:
        for k in FEATURES:
            w = self.weights[k] + STEP * _place(k, chosen, pool)
            self.weights[k] = max(-LIMIT, min(LIMIT, w))
        self.save()

    def remember(self, image: str) -> None:
        if image not in self.used:
            self.used.append(image)
            self.save()


def _place(key: str, one: dict[str, float], pool: list[dict[str, float]]) -> float:
    """在這一批裡偏高（正）還是偏低（負），最多正負一。"""
    vals = [p[key] for p in pool if key in p]
    if key not in one or len(vals) < 2:
        return 0.0
    spread = statistics.pstdev(vals)
    return max(-1.0, min(1.0, (one[key] - statistics.fmean(vals)) / (2 * spread))) if spread > 1e-6 else 0.0
