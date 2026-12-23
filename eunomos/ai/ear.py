"""耳朵：讓音樂模型聽一段已經寫好的音樂，看每個音高有多出乎它的意料。

這能分出音符對不對，分不出美不美。校正用六首古典小品，各做錯音、亂音和一直重複三種壞版本（共 24 段）：
原曲平均 0.9～1.8，改過音的都在 2.7 以上，一直重複的都在 0.15 以下。
"""

from __future__ import annotations

import http.client
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .amt import AUTOREGRESS, DRUMS, NOTE0, Event, MusicModel, MusicModelError

WARM_UP = 8  # 前幾個音沒有上下文，不計分
HISTORY = 170  # 最多記得這麼多個音
STRANGE = 5.0  # 單一個音超過這個值，就值得指出來
TOO_ODD, TOO_PLAIN = 2.3, 0.25


@dataclass(frozen=True)
class Heard:
    surprise: float  # 平均每個音高的 -log p
    strange: tuple[Event, ...]  # 特別突兀的音

    @property
    def verdict(self) -> str:
        if self.surprise > TOO_ODD:
            return "音不對勁"
        return "太重複" if self.surprise < TOO_PLAIN else ""


def hear(model: MusicModel, events: list[Event], slot: int = 0, skip: int = WARM_UP) -> Heard:
    """events 依時間排好；前 skip 個音只當上下文。"""
    events = sorted(e for e in events)
    link = http.client.HTTPConnection(model.address, timeout=model.timeout)
    scores: list[tuple[float, Event]] = []
    try:
        base = 0
        for i, e in enumerate(events):
            if e.program == DRUMS or i < skip:
                continue
            if i - base > HISTORY:
                base = i - HISTORY // 2
            shift = events[base].time
            prompt = [AUTOREGRESS]
            for x in events[base:i]:
                t, d, n = x.tokens()
                prompt += [t - shift, d, n]
            t, d, n = e.tokens()
            scores.append((_pitch_surprise(link, [*prompt, t - shift, d], e, slot), e))
    finally:
        link.close()
    if not scores:
        return Heard(0.0, ())
    return Heard(sum(s for s, _ in scores) / len(scores), tuple(e for s, e in scores if s > STRANGE))


def hear_all(model: MusicModel, pieces: list[list[Event]], slots: int, skip: int = WARM_UP) -> list[Heard]:
    with ThreadPoolExecutor(slots) as ex:
        return list(ex.map(lambda x: hear(model, x[1], x[0] % slots, skip), enumerate(pieces)))


def _pitch_surprise(link: http.client.HTTPConnection, prompt: list[int], e: Event, slot: int) -> float:
    choices = [NOTE0 + 128 * e.program + p for p in range(21, 109)]
    body = {
        "prompt": prompt, "n_predict": 1, "cache_prompt": True, "id_slot": slot, "seed": 1,
        "logit_bias": [[c, 100.0] for c in choices], "samplers": ["top_k"], "top_k": len(choices),
        "n_probs": len(choices), "post_sampling_probs": True,
    }
    try:
        link.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        top = json.loads(link.getresponse().read())["completion_probabilities"][0]["top_probs"]
    except (OSError, http.client.HTTPException, KeyError, IndexError, ValueError) as exc:
        raise MusicModelError(f"音樂模型沒有正確回應：{exc!r}") from exc
    want = NOTE0 + 128 * e.program + e.pitch
    return -math.log(max(next((float(x["prob"]) for x in top if int(x["id"]) == want), 0.0), 1e-7))
