"""音樂模型：Anticipatory Music Transformer，經由本機 llama-server 執行，只寫音符。

一個音符是三個 token（時間、長度、樂器與音高）。每次只取一個 token，並用 logit_bias 把選項限制在
「格線上的時間、合理的長度、指定樂器的音域」。限制只排除不能用的音，選哪一個仍由模型決定。
其他聲部以「預告」的形式交給模型，模型因此知道接下來會響什麼。

事件格式與取樣方法依 https://github.com/jthickstun/anticipation （Apache 2.0）。
"""

from __future__ import annotations

import http.client
import json
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlsplit

from .pulse import FINE, FREE_BARS, Habit, length_bias, weight

UNITS = 100  # 每秒 100 格
MAX_TIME, MAX_DUR = 10000, 1000
DUR0 = MAX_TIME
NOTE0 = DUR0 + MAX_DUR
CONTROL0 = NOTE0 + 128 * 129 + 1
AUTOREGRESS, ANTICIPATE = 55026, 55027
DRUMS = 128
# 鼓手一次只能用一隻手做的事：一隻手打踏鈸或疊音鈸，一根鼓棒打小鼓或邊擊。同一組同時只會有一個。
LIMBS = ((36,), (37, 38), (42, 46, 51, 70), (45, 47, 50), (49,))
LIMB = {p: i for i, ps in enumerate(LIMBS) for p in ps}
LOOKAHEAD = 5 * UNITS  # 預告提早 5 秒出現，與訓練時一致
WINDOW, KEEP = 1000, 510  # 歷史超過 WINDOW 才裁到 KEEP，讓快取大多有效


@dataclass(frozen=True, order=True)
class Event:
    """時間與長度的單位是 0.01 秒。"""

    time: int
    dur: int
    pitch: int
    program: int = 0

    def tokens(self, control: bool = False) -> list[int]:
        shift = CONTROL0 if control else 0
        return [
            shift + self.time,
            shift + DUR0 + min(MAX_DUR - 1, max(1, self.dur)),
            shift + NOTE0 + 128 * self.program + self.pitch,
        ]


@dataclass(frozen=True)
class Voice:
    """一件樂器可以用的音高，以及同一時間最多幾個音。

    colour 是音階外的音：不禁止，只是機率乘上 e 的 -shy 次方，模型很想用的時候還是會用。
    """

    pitches: tuple[int, ...]
    poly: int = 1
    colour: tuple[int, ...] = ()
    shy: float = 3.0
    since: int = 0  # 從這個時間才開始寫；之前的部分已經有人寫好（例如哼出來的旋律）
    kind: str = ""  # 在這一段裡的角色，見 pulse.Role
    off: float = 0.0  # 不在拍子上的偏好
    weak: float = 0.0  # 在拍子上、但不是重拍的偏好
    run: float = 99.0  # 連續動幾拍之後要停一下
    rests: tuple[tuple[int, int], ...] = ()  # 換氣的時間：不起新的音，正在響的音也收掉

    def resting(self, t: int) -> bool:
        return any(a <= t < b for a, b in self.rests)


@dataclass
class Part:
    """要請模型寫的內容：哪一段時間、哪些樂器、可以用哪些時間點與長度。放多件樂器就是一起寫。"""

    start: int
    end: int
    voices: dict[int, Voice]  # 音色編號 → 可用的音
    onsets: dict[int, float]  # 時間點 → 偏好（0 是不干涉，負數是少用）
    durations: list[int]
    crowd: float = 0.0  # 同一時間已經有兩個音以後，每再加一個音要扣多少
    temperature: float = 1.0
    top_p: float = 0.96
    seed: int = 0
    max_notes: int = 400
    beat: float = 0.0  # 一拍有多長；0 表示不管拍子
    beats: int = 4
    budget: float = 0.0  # 平均一拍幾個音，超過就越來越不想再疊；0 表示不管
    habit: float = 0.0  # 多想重複自己前幾小節的節奏
    groove: dict[int, dict[int, float]] = field(default_factory=dict)  # 主題段的節奏
    leader: int = -1  # 唱旋律的音色編號；旋律先寫好的時候，伴奏才知道要讓開
    push: float = 0.0  # 停下來超過一拍以後，每多停一拍要扣多少；鼓手用的


@dataclass
class Written:
    events: list[Event] = field(default_factory=list)
    surprise: list[float] = field(default_factory=list)  # 每個音符的 -log p，越大越出乎模型意料


class MusicModelError(RuntimeError):
    """音樂模型沒有回應，或回應的內容不能用。"""


class MusicModel:
    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.address = urlsplit(url).netloc
        self.timeout = timeout

    def _ask(
        self, link: http.client.HTTPConnection, prompt: list[int], allowed: dict[int, float], count: int, part: Part,
        step: int, slot: int,
    ) -> list[tuple[int, float]]:
        """取接下來 count 個 token，每個附上它在可選項目裡的機率的對數。"""
        body = {
            "prompt": prompt, "n_predict": count, "cache_prompt": True, "return_tokens": True, "id_slot": slot,
            "logit_bias": [[t, 100.0 + b] for t, b in allowed.items()],
            # 先用 top_k 縮到可選的項目，後面就不必替整個詞彙表排序
            "samplers": ["top_k", "top_p", "temperature"], "top_k": len(allowed),
            "temperature": part.temperature, "top_p": part.top_p, "seed": (part.seed * 1_000_003 + step) % 2**31,
            "n_probs": 1, "post_sampling_probs": True,
        }
        try:
            link.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
            d = json.loads(link.getresponse().read())
            probs = d["completion_probabilities"]
            out = [(int(p["id"]), math.log(max(float(p["prob"]), 1e-9))) for p in probs]
        except (OSError, http.client.HTTPException, KeyError, IndexError, ValueError) as exc:
            raise MusicModelError(f"音樂模型沒有正確回應：{exc!r}") from exc
        if len(out) != count or any(t not in allowed for t, _ in out):
            raise MusicModelError("音樂模型回了不在範圍內的 token")
        return out

    def _event(
        self, link: http.client.HTTPConnection, prompt: list[int], times: dict[int, float], durations: dict[int, float],
        notes: Callable[..., dict[int, float]], part: Part, step: int, slot: int,
    ) -> tuple[list[int], float]:
        """寫一個音符。時間和長度一起問，因為模型本來就照這個順序寫；知道時間和長度以後，才問誰來彈、彈哪個音。

        拉長音的人和一直動的人需要不同的長度，所以知道是誰以後，再請模型照那個角色重選一次長度和音高。"""
        (t, a), (d, b) = self._ask(link, prompt, {**times, **durations}, 2, part, step, slot)
        if t not in times:
            (t, a), = self._ask(link, prompt, times, 1, part, step, slot)
        if d not in durations:
            (d, b), = self._ask(link, [*prompt, t], durations, 1, part, step + 1, slot)
        (n, c), = self._ask(link, [*prompt, t, d], notes(t, d), 1, part, step + 2, slot)
        who = (n - NOTE0) // 128
        kind = part.voices[who].kind
        if part.beat and kind != "drums":
            fit = {x: w + length_bias(kind, (x - DUR0 + 2) / part.beat) for x, w in durations.items()}
            (d2, b), = self._ask(link, [*prompt, t], fit, 1, part, step + 3, slot)
            if d2 != d:
                d = d2
                (n, c), = self._ask(link, [*prompt, t, d], notes(t, d, who), 1, part, step + 4, slot)
        return [t, d, n], a + b + c

    @staticmethod
    def _ahead(pending: list[Event]) -> tuple[int, list[int]]:
        e = pending.pop(0)
        return e.time, e.tokens(control=True)

    def write(self, part: Part, past: list[Event], others: list[Event], slot: int = 0) -> Written:
        """寫一段。past：這一段之前的音符；others：這一段開始之後、其他聲部已經定下來的音符。"""
        link = http.client.HTTPConnection(self.address, timeout=self.timeout)
        try:
            return self._write(link, part, past, others, slot)
        finally:
            link.close()

    def _write(
        self, link: http.client.HTTPConnection, part: Part, past: list[Event], others: list[Event], slot: int
    ) -> Written:
        future = sorted(e for e in others if e.time >= part.start)
        mode = ANTICIPATE if future else AUTOREGRESS
        # 預告要放在「事件時間 - 5 秒」的位置，所以先把過去和預告依序排好
        history: list[tuple[int, list[int]]] = []
        pending = list(future)
        for e in sorted(past):
            while pending and pending[0].time - LOOKAHEAD <= e.time:
                history.append(self._ahead(pending))
            history.append((e.time, e.tokens()))
        out = Written()
        now, base, step = part.start, 0, 0
        sounding: list[Event] = []  # 在 now 這個時間點已經寫下的音
        onsets = sorted(part.onsets.items())
        durations = {DUR0 + d: 0.0 for d in part.durations}

        last = {p: max(part.start, v.since) for p, v in part.voices.items()}  # 每件樂器上一次出聲的時間
        spoke: set[int] = set()
        moving: dict[int, tuple[int, int]] = {}  # 每件樂器這一串音從哪一格開始、最後一個在哪一格
        habit = Habit(part.beats * FINE, part.habit, {p: v.kind for p, v in part.voices.items()}, part.groove)
        floor = next((p for p, v in part.voices.items() if v.kind == "floor"), None)
        lead = next((p for p, v in part.voices.items() if v.kind == "lead" and v.poly == 1), None)
        tune = sorted((e.time, e.pitch) for e in others if e.program == part.leader)  # 先寫好的旋律
        sung = [p for t, p in tune if lead is not None and t < part.voices[lead].since]  # 主角唱過的音高
        gaps: list[int] = []  # 主角前幾個音之間隔幾格
        ringing: list[Event] = []  # 拉長音的樂器還在響的音
        limbs: dict[int, int] = {}  # 鼓手的大鼓、小鼓、鈸上一次打是什麼時候
        kit: dict[int, set[tuple[int, int]]] = {}  # 鼓手每小節在哪一格打了哪一件

        def place(t: int) -> int:
            return round((t - part.start) / part.beat * FINE)

        def lean(program: int, t: int) -> float:
            """這件樂器有多適合在這個位置起音：自己的節奏習慣、角色，以及是不是動太久了。"""
            if not part.beat:
                return 0.0
            k, v = place(t), part.voices[program]
            first, latest = moving.get(program, (k, k))
            same = program == lead and len(gaps) >= 3 and len(set(gaps[-3:])) == 1 and k - latest == gaps[-1]
            tired = -1.6 if same else -2.5 if k - latest < FINE and k - first >= v.run * FINE else 0.0
            where = v.off if k % FINE else 0.0 if weight(part.beats, k) else v.weak
            return habit.lean(program, k) + where + tired

        def waiting(program: int) -> float:
            """太久沒出聲的樂器越來越容易輪到，不然模型只用它剛聽過的那幾件。彈哪個音仍然由模型決定。

            這一段還沒開口的：2 秒後開始催，7 秒時幾乎一定輪到。已經開過口的只輕輕提醒，留得下休息。"""
            quiet = (now - last[program]) / UNITS
            if program == lead and part.beat:  # 主角除了換氣，不該讓位太久
                return min(4.0, max(0.0, 1.5 * ((now - last[program]) / part.beat - 1.5)))
            return min(9.0, max(0.0, 1.8 * (quiet - 2))) if program not in spoke else min(2.0, max(0.0, 0.5 * (quiet - 4)))

        def extra(program: int, t: int, d: int) -> float:
            if not part.beat:
                return 0.0
            v = part.voices[program]
            x = lean(program, t) + length_bias(v.kind, (d + 2) / part.beat)
            if program == floor and weight(part.beats, place(t)) == 1.0 and (t != now or all(e.program != floor for e in sounding)):
                x += 3.5  # 小節的第一拍，低音優先
            return x

        def singable(pitch: int) -> float:
            """旋律要唱得出來：同一個音不連唱三次以上，也不要跳超過一個八度。"""
            if not sung:
                return 0.0
            stuck = -2.0 if len(sung) > 1 and sung[-1] == sung[-2] == pitch else 0.0
            return stuck - 0.7 * max(0, abs(pitch - sung[-1]) - 8)

        def usual(program: int, pitch: int, t: int) -> float:
            """鼓手記得自己前幾小節在這一格打的是哪一件，節奏型就是這樣自己長出來的。

            大鼓、小鼓、鈸太久沒打就會手癢；每四小節鬆開一次，才會有過門。"""
            if not part.beat or part.voices[program].kind != "drums":
                return 0.0
            limb = LIMB[pitch]
            idle = (t - limbs.get(limb, part.start)) / part.beat - 1.5
            itch = min(3.0, part.push * max(0.0, idle)) if limb < 3 else 0.0
            if limb == 4 and limb in limbs and idle < 2 * part.beats:
                itch -= 3.0  # 碎音鈸留給段落的開頭，不是每小節都敲
            if limb < 2 and t == now and any(e.program == program and LIMB[e.pitch] == 1 - limb for e in sounding):
                itch -= 2.0  # 大鼓和小鼓輪流，一起敲就分不出拍子的正反面
            b, s = divmod(place(t), part.beats * FINE)
            seen = [kit[x] for x in (b - 1, b - 2, b - 4) if x in kit]
            same = 0  # 一模一樣的小節連續越多，越想換一點花樣
            while same < 6 and b - same - 2 in kit and kit.get(b - same - 1) == kit[b - same - 2]:
                same += 1
            loose = (0.3 if b % FREE_BARS == FREE_BARS - 1 else 1.0) * 0.6 ** max(0, same - 1)
            return itch + (loose * part.habit * (3.0 * sum((s, pitch) in x for x in seen) / len(seen) - 0.5) if seen else 0.0)

        def above(pitch: int, t: int) -> float:
            """伴奏蓋在旋律上面，就聽不出誰在唱。"""
            if sung and lead is not None and last[lead] <= t < last[lead] + 3 * part.beat:
                top = sung[-1]
            else:
                i = bisect_right(tune, (t, 128)) - 1
                if i < 0 or t - tune[i][0] >= 3 * part.beat:
                    return 0.0
                top = tune[i][1]
            return -0.25 * min(8, max(0, pitch - top + 2))

        def free_notes(t: int, d: int = 0, who: int | None = None) -> dict[int, float]:
            here = sounding if t == now else []
            # 拉長音的樂器，前面的音還在響就算占著
            here = here + [e for e in ringing if e not in here and e.time + e.dur > t + 3]
            taken = {(e.program, p) for e in here for p in (LIMBS[LIMB[e.pitch]] if e.program == DRUMS and e.pitch in LIMB else (e.pitch,))}
            count = {p: sum(e.program == p for e in here) for p in part.voices}
            return {
                NOTE0 + 128 * prog + p: bias + usual(prog, p, t) + (singable(p) if prog == lead else above(p, t))
                for prog, v in part.voices.items() if who in (None, prog) and count[prog] < v.poly and t >= v.since and not v.resting(t)
                for like in (waiting(prog) + extra(prog, t, d),)
                for group, bias in ((v.pitches, like), (v.colour, like - v.shy))
                for p in group if (prog, p) not in taken
            }

        def want(t: int) -> float | None:
            """這個時間點的偏好：最想在這裡起音的那件樂器說了算。所有人都在換氣就不給選。"""
            full = {p for p, v in part.voices.items() if v.kind == "held"
                    and sum(e.program == p and e.time + e.dur > t + 3 for e in ringing) >= v.poly}
            able = [lean(p, t) for p, v in part.voices.items() if p not in full and t >= v.since and not v.resting(t)]
            return 0.8 * max(able) if able else None

        while len(out.events) < part.max_notes:
            while pending and pending[0].time - LOOKAHEAD <= now:
                history.append(self._ahead(pending))
            if 3 * (len(history) - base) > WINDOW:
                base = len(history) - KEEP // 3
            window = history[base:]
            offset = min((t for t, _ in window), default=part.start)
            prompt = [mode]
            for _, (t, d, n) in window:
                prompt += [t - offset, d, n]  # 預告的時間 token 也是同樣的位移
            room_now = bool(free_notes(now))
            thick = part.crowd * max(0, len(sounding) - 1)
            if part.budget:
                over = len(out.events) - part.budget * ((now - part.start) / part.beat + part.beats / 2)
                thick += 0.3 * max(0.0, over)
            if part.beat:  # 厚的和弦放在重拍，弱的位置薄一點，拍子才聽得出來
                thick *= 0.5 if weight(part.beats, place(now)) else 1.6 if place(now) % FINE else 1.2
            allowed = {
                t - offset: w + like - (thick if t == now else part.push * max(0.0, (t - now) / part.beat - 1.0) if part.push else 0.0)
                for t, w in onsets
                if (t > now or (t == now and room_now)) and 0 <= t - offset < MAX_TIME and (like := want(t)) is not None
            }
            if not allowed:
                break
            (tok, tok_d, tok_n), logprob = self._event(
                link, prompt, allowed, durations, lambda x, d, who=None: free_notes(x + offset, d - DUR0, who), part, step, slot
            )
            step += 5
            t = tok + offset
            if t >= part.end:  # 模型想在這段結束之後才進下一個音，就代表寫完了
                break
            if t != now:
                now, sounding = t, []
            program, pitch = divmod(tok_n - NOTE0, 128)
            long = tok_d - DUR0
            for a, _ in part.voices[program].rests:
                if t < a < t + long:
                    long = a - t - 1
            e = Event(t, long, pitch, program)
            sounding.append(e)
            if part.voices[program].kind == "held":
                ringing = [x for x in ringing if x.time + x.dur > now] + [e]
            if part.beat:
                k = place(t)
                first, latest = moving.get(program, (k, k))
                moving[program] = (first if k - latest < FINE else k, k)
                habit.add(program, k)
                if part.voices[program].kind == "drums":
                    limbs[LIMB[pitch]] = t
                    kit.setdefault(k // (part.beats * FINE), set()).add((k % (part.beats * FINE), pitch))
            last[program] = t
            spoke.add(program)
            if program == lead:
                sung.append(pitch)
                if part.beat and k != latest:
                    gaps.append(k - latest)
            out.events.append(e)
            out.surprise.append(-logprob)
            history.append((t, e.tokens()))
        return out


def beat_units(bpm: float) -> float:
    return 60.0 / bpm * UNITS


def grid(
    bpm: float, start_beat: float, beats: float, half: float, quarter: float | None, third: float | None, bar: int,
    strong: float, tail: float = 4.0,
) -> dict[int, float]:
    """格線上的時間點 → 偏好，包含結尾後 tail 拍（選到那裡就代表停筆）。

    half、quarter、third：半拍、四分之一拍、三連音位置的偏好，負數比較少用，None 是不給用。
    bar：一小節幾拍；strong：重拍要多重。
    """
    unit = beat_units(bpm)
    out: dict[int, float] = {}
    for i in range(int(math.ceil((beats + tail) * 12))):  # 十二分之一拍同時容得下十六分音符和三連音
        k = i % 12
        w = strong * weight(bar, i) if k == 0 else half if k == 6 else quarter if k in (3, 9) else third if k in (4, 8) else None
        if w is not None:
            out[round((start_beat + i / 12) * unit)] = w
    return out


def snap(units: float, bpm: float) -> float:
    """時間單位 → 最近的格線位置（拍）。"""
    x = units / beat_units(bpm) * 12
    k = min((k for k in range(math.floor(x) - 3, math.floor(x) + 5) if k % 3 == 0 or k % 4 == 0), key=lambda k: abs(k - x))
    return k / 12


def lengths(bpm: float, longest: float, quarter: bool, third: bool) -> list[int]:
    """可用的長度，另外容許略短 0.01～0.02 秒，因為真實 MIDI 的音常常收得早一點。"""
    unit = beat_units(bpm)
    twelfths = {k for k in range(1, int(longest * 12) + 1)
                if k % 6 == 0 or (quarter and k % 3 == 0) or (third and k % 4 == 0 and k <= 24)}
    out = {round(k / 12 * unit) - d for k in twelfths for d in (0, 1, 2)}
    return sorted(x for x in out if 1 <= x < MAX_DUR)
