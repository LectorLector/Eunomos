"""畫面上的字用哪一種語言。

程式裡的字都用中文寫，選英文的時候，在顯示出來以前才換成英文（`tr`）。對照表是 `assets/english.json`：
一句中文對一句英文，會變的地方寫成 {0}、{1}。使用者說的話和模型想出來的字不在表裡，由語言模型翻，翻過的記在
設定資料夾的 `english_words.json`（`learn`）；所以他自己打的英文，之後看到的還是原來那一句。
"""

from __future__ import annotations

import json
import locale
import os
import re
from typing import TYPE_CHECKING

from eunomos.assets.config import get_config_dir, get_resource_path
from eunomos.assets.ui_settings import load_ui_settings, save_ui_setting
from eunomos.files import write_text

if TYPE_CHECKING:
    from eunomos.ai.idea import LanguageModel

LANGUAGES = {"zh": "繁體中文", "en": "English"}
HAN = re.compile(r"[\u3400-\u9fff]")
_HOLE = re.compile(r"\{(\d+)\}")
_GAPS = re.compile(r"((?<=[A-Za-z0-9#♭)%]) (?=[\u3400-\u9fff])|(?<=[\u3400-\u9fff]) (?=[A-Za-z0-9`]))")
_PATH = re.compile(r"[A-Za-z]:[\\/]|\\\\")
_LEAD = re.compile(r"(?:[#✓✗▸•·*-]) +")
_CUTS = [re.compile(x) for x in (  # 從大段切到小段
    r"(\n)", r"( +[—·] +|　+| {2,})", r"([。！？])", r"([；])", r"([（）()「」`])", r"((?<=\d)\. )", r"([：])", r"([，])", r"([、／])",
)]
_MARK = re.compile(r"[。；，、：！？「」（）　～／]")
_EDGE = " ·，、；。：（）()\n"
_MARKS = str.maketrans({"。": ". ", "；": "; ", "，": ", ", "、": ", ", "：": ": ", "！": "! ", "？": "? ", "「": '"', "」": '"', "（": " (", "）": ")", "　": "  ", "～": "–", "／": "/"})

_english = False
_words: dict[str, str] = {}
_learned: dict[str, str] = {}
_forms: list[tuple[int, list[str], re.Pattern[str], str]] = []
_seen: dict[str, str] = {}
_parts: dict[str, str] = {}


def saved_language() -> str:
    """使用者選的語言；還沒選過就看電腦：中文的電腦用中文，其他用英文。"""
    chosen = load_ui_settings().get("language")
    if chosen in LANGUAGES:
        return str(chosen)
    if os.name == "nt":
        import ctypes

        return "zh" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x04 else "en"
    return "zh" if (locale.getlocale()[0] or "").lower().startswith(("zh", "chinese")) else "en"


def save_language(language: str) -> None:
    save_ui_setting("language", language if language in LANGUAGES else "zh")


def english() -> bool:
    return _english


def use(language: str) -> None:
    global _english
    _english = language == "en"
    _seen.clear()
    _parts.clear()
    _learned.clear()
    if not _english:
        return
    if not _words:
        _words.update(json.loads(get_resource_path("assets/english.json").read_text(encoding="utf-8")))
        for zh, en in list(_words.items()):  # 接在別句後面的半句，單獨出現時也要認得
            _words.setdefault(zh.strip(_EDGE), en.strip(_EDGE + ".,;:"))
        _words.pop("", None)
        for zh, en in _words.items():
            if _HOLE.search(zh):
                bits = _HOLE.split(zh)[::2]
                rule = "".join(re.escape(b) + ("(.*?)" if i < len(bits) - 1 else "") for i, b in enumerate(bits))
                _forms.append((len(HAN.findall(zh)) * 10 + sum(map(len, bits)), [b for b in bits if b], re.compile(rule, re.S), en))
        _forms.sort(key=lambda f: -f[0])
    try:
        _learned.update(json.loads(_learned_path().read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass


def _learned_path():
    return get_config_dir() / "english_words.json"


def learn(pairs: dict[str, str]) -> None:
    """記住這幾句的英文。"""
    fresh = {}
    for zh, en in pairs.items():
        zh, en = zh.strip(), en.strip()
        if zh and zh[-1] not in "。！？.!?…":  # 標點跟著中文那一句，不要變成兩個
            en = en.rstrip(".!?")
        if HAN.search(zh) and en and not HAN.search(en):
            fresh[zh] = en
    if fresh:
        _learned.update(fresh)
        _seen.clear()
        _parts.clear()
        write_text(_learned_path(), json.dumps(_learned, ensure_ascii=False, indent=0))


def tr(text: str) -> str:
    """換成現在的語言。沒有英文的字原樣留著。"""
    if not _english or not isinstance(text, str) or not HAN.search(text):
        return text
    if text not in _seen:
        if len(_seen) > 20_000:
            _seen.clear()
        _seen[text] = _turn(text)
    return _seen[text]


def keep(text: str) -> str:
    """使用者自己打的話：整句有英文就用英文，不然原樣，不要只換掉中間幾個字。"""
    if HAN.search(tr(text)):
        _seen[text] = text
        for line in text.splitlines():
            _seen[line] = line
    return text


def back(text: str) -> str:
    """選單上的英文 → 程式裡的中文。不是選單上的字就原樣還回去。"""
    if not _english:
        return text
    low = text.strip().lower()
    return next((zh for zh, en in _words.items() if en.lower() == low and "{" not in zh), text)


def unknown(text: str) -> list[str]:
    """還沒有英文的地方，一小段一小段。"""
    return [x for x in dict.fromkeys(p.strip(" .:;,-*#…\"“”") for p in re.split(r"[\n。；，、：！？「」“”（）()]", tr(text))) if HAN.search(x)]


def _turn(text: str, deep: int = 0) -> str:
    """同一小段會出現很多次，查過的就記著。"""
    if not HAN.search(text):
        return _MARK.sub(lambda m: m[0].translate(_MARKS), text)
    if text not in _parts:
        if len(_parts) > 50_000:
            _parts.clear()
        _parts[text] = _find(text, deep)
    return _parts[text]


def _find(text: str, deep: int) -> str:
    if not HAN.search(text):
        return text
    core = text.strip()
    if core != text:
        a = text.index(core)
        return text[:a] + _turn(core, deep) + text[a + len(core):]
    for book in (_learned, _words):
        if text in book:
            return book[text]
    if m := re.fullmatch(r"(.*[\u3400-\u9fff])(\d+)", text, re.S):  # 同名的段落後面有編號：主題2
        head = _turn(m[1], deep + 1)
        if not HAN.search(head):
            return f"{head} {m[2]}"
    if deep > 80 or _PATH.match(text):
        return text
    if m := _LEAD.match(text):
        return m[0] + _turn(text[m.end():], deep + 1)
    best = text
    for _score, bits, rule, en in _forms:
        if all(b in text for b in bits) and (m := rule.fullmatch(text)) and not any(g.startswith("：") for g in m.groups()):
            held = [_turn(g, deep + 1) for g in m.groups()]
            best = _less(best, _HOLE.sub(lambda h: held[int(h[1])], en))
            if not HAN.search(best):
                return best
    for cuts in (*_CUTS, _GAPS):  # 整句找不到，就一段一段找
        parts = cuts.split(text, maxsplit=1)  # 一次只切一刀，剩下的整段再找一次
        if len(parts) > 1:
            out = "".join(p.translate(_MARKS) if i % 2 else _turn(p, deep + 1) for i, p in enumerate(parts))
            best = _less(best, re.sub(r"(?<=[.;,:!?]) +(?=[\n.;,:!?)\u201d]|$)", "", re.sub(r" {2,}\(", " (", out)))
            if not HAN.search(best):
                return best
    return best


def _less(a: str, b: str) -> str:
    """剩下的中文比較少的那一個。"""
    return b if len(HAN.findall(b)) < len(HAN.findall(a)) else a


# ───────────── 用語言模型翻 ─────────────
_TASK = "你是翻譯。照原意翻，不要加東西、不要解釋。"


def _ask(lm: "LanguageModel", parts: list[str], into: str, about: str = "") -> list[str]:
    from eunomos.ai.idea import _obj

    keys = [f"t{i}" for i in range(1, len(parts) + 1)]
    rows = "\n".join(f"{k}：{p}" for k, p in zip(keys, parts))
    q = f"{about}把下面每一句翻成{into}，一句對一句：\n{rows}"
    got = lm.ask(q, _obj(**{k: {"type": "string", "minLength": 1, "maxLength": 300} for k in keys}), 1, 0.0, _TASK)
    return [str(got[k]).strip() for k in keys]


def hear(lm: "LanguageModel", said: str) -> str:
    """使用者說的英文 → 中文，後面的每一步都照原本的方式聽。原話記下來，畫面上看到的還是他打的字。"""
    if not _english or not re.search(r"[A-Za-z]{2}", said):
        return said
    if "；" in said or ";" in said:
        return "；".join(hear(lm, x.strip()) for x in re.split("[;；]", said) if x.strip())
    known = {en.lower(): zh for zh, en in _learned.items()}
    parts = [p.strip() for p in re.split(r"(?<!\d)[,.;!?，。；！？\n]+|[,.;!?，。；！？\n]+(?!\d)", said) if p.strip()]
    if not parts:
        return said
    new = [p for p in parts if p.lower() not in known and not HAN.search(p) and re.search(r"[A-Za-z]{2}", p)]
    if new:
        turned = [re.sub(r"[，。；、！？,.;!?]+", " ", x).strip() for x in _ask(
            lm, new, "台灣人平常說的繁體中文，數字用阿拉伯數字", f"有人在說他想要的曲子，整句是：{said}\n")]
        learn(dict(zip(turned, new)))
        known.update((p.lower(), t) for t, p in zip(turned, new) if t)
    return "，".join(known.get(p.lower(), p) for p in parts)


def explain(lm: "LanguageModel", texts: list[str]) -> None:
    """模型用中文想出來的字（問題、歌名、段落名），翻成英文記起來。"""
    todo = list(dict.fromkeys(x for t in texts for x in unknown(t)))
    if not _english or not todo:
        return
    whole = [t.strip() for t in texts if len(unknown(t)) > 1 and len(t) < 120 and "\n" not in t]  # 一整句一起翻比較順
    todo = list(dict.fromkeys(whole + [x for x in todo if not any(x in w for w in whole)]))
    for i in range(0, len(todo), 8):
        some = todo[i:i + 8]
        learn(dict(zip(some, _ask(lm, some, "自然、簡短的英文", "這些是作曲軟體畫面上的字，問句是作曲的人在問委託他的人。\n"))))
