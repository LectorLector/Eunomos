"""終端機的純邏輯（不依賴 Qt 視窗）：語法分詞、群組色對應、Tab 補全、歷史、指令面板資料。

分離出來是為了能直接單元測試，也讓終端機元件只負責顯示。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.console.parser import VALID_OPS
from eunomos.console.tool_commands import NOTE_TOOLS
from eunomos.engine.controls import NAMES as CONTROL_NAMES
from eunomos.engine.fxchain import BUILTIN_KINDS, FX_DEFAULTS
from eunomos.engine.synth import CHOICES, PARAMS, PRESETS
from eunomos.engine.tone import TONES
from eunomos.engine.vocalfx import CHAINS

PROMPT = "Eunomos › "
MOUSE_PREFIX = "# 滑鼠 › "
HISTORY_LIMIT = 500

# 動詞顯示順序（常用在前）；解析器多出來的動詞自動補在後面
_VERB_ORDER = ["load", "run", "remix", "render", "set", "auto", "check", "export", "undo", "history", "status", "import_wav", "theme",
    "note", "quantize", "chord", "section", "tempo", "timesig", "loop", "track", "scale", "save", "rename", "autosave", "redo", "metro", "countin", "new", "sampler", "step"]


def known_verbs() -> list[str]:
    """由解析器的 VALID_OPS 衍生所有動詞。"""
    head = [v for v in _VERB_ORDER if v in VALID_OPS]
    tail = sorted(v for v in VALID_OPS if v not in _VERB_ORDER)
    return head + tail


SET_KINDS = ["extra_db", "gain", "group", "wet", "pan", "pan_after_center", "eq", "master", "reverb"]
_TRACK_SET_KINDS = {"extra_db", "gain", "wet", "pan", "pan_after_center", "eq"}
MASTER_PARAMS = ["mode", "tp_target", "tp_ceiling"]
MASTER_MODES = ["linear_gain", "tp_limiter"]
REVERB_PARAMS = ["rt60", "predelay", "lowcut", "highcut"]
EQ_TYPES = ["peak", "low_shelf", "high_shelf", "clear"]
AUTO_SUBS = ["add", "remove", "clear", "pt", "ptdel", "lane"]
EXPORT_ARGS = ["master", "review", "wav", "flac", "mp3", "stems", "midi"]
THEME_ARGS = ["reload", "light", "dark", "system"]
PAN_WORDS = ["center", "auto"]
# U2 編輯指令
NOTE_SUBS = ["add", "del", "move", "len", "vel", "copy", "import", *NOTE_TOOLS]
REC_SUBS = ["arm", "punch", "input", "channels", "monitor", "offset"]
TAKE_SUBS = ["add", "use", "del", "list"]
SECTION_SUBS = ["add", "move", "rename", "del"]
TEMPO_SUBS = ["set", "ramp", "del"]
TRACK_SUBS = ["add", "del", "rename", "group", "sound", "dup", "up", "down", "color", "bounce"]
AUTOSAVE_SUBS = ["list", "restore"]
QUANT_GRIDS = ["1/4", "1/8", "1/16", "1/32", "1/8t", "1/16t"]
CHORD_KINDS = ["maj", "min", "7", "maj7", "m7", "dim", "aug", "sus2", "sus4"]
SCALE_ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
SCALE_MODES = ["major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian",
               "harmonic_minor", "melodic_minor", "pentatonic", "minor_pentatonic", "blues", "chromatic", "off"]
TRACK_GROUPS = ["piano", "orchestra", "other"]
TRACK_KINDS = [*INSTRUMENTS, "vst3"]
FX_SUBS = ["add", "chain", "store", "forget", "del", "move", "bypass", "set", "state"]
BUS_SUBS = ["add", "del", "gain"]
CLIP_SUBS = ["import", "move", "trim", "split", "dup", "loop", "reverse", "normalize", "xfade", "gain", "fade", "del", "tune", "tuneskip", "notes", "pitch", "stretch"]

# 群組色鍵（對應 tokens 的 group_<key>）
GROUP_KEYS = ["keys", "strings", "winds", "perc"]
_GROUP_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("keys", ("piano", "keys", "keyboard")),
    ("strings", ("strings", "violin", "viola", "cello", "bass")),
    ("winds", ("winds", "brass", "woodwind", "flute", "horn")),
]
# 專案常見的泛稱群組（與 tokens 中 group_orchestra 等一致）
_GROUP_ALIASES = {"orchestra": "strings", "audio": "strings", "vocal": "strings", "solo": "winds", "drums": "perc"}


_TRACK_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("perc", ("perc", "drum", "timpani", "chime", "celesta", "bell", "glock", "vibra", "marimba", "xylo", "cymbal", "snare", "kick")),
    ("winds", ("flute", "piccolo", "oboe", "clarinet", "bassoon", "horn", "trumpet", "trombone", "tuba", "sax", "brass", "wind")),
    ("strings", ("violin", "viola", "cello", "contrabass", "string", "harp", "guitar", "bass")),
    ("keys", ("piano", "keys", "keyboard", "organ", "rhodes", "synth", "pad")),
]


def group_key_by_rule(group_name: str) -> str | None:
    """群組色鍵規則。可傳「群組/軌道id」：群組名本身明確（piano、strings…）就用群組；
    群組是泛稱（orchestra 等）或沒對到時，改看軌道名（Flute_Echo→管樂、Chime_Celesta→打擊）。"""
    raw = str(group_name or "").strip().lower()
    g, _, track = raw.partition("/")
    for key, words in _GROUP_RULES:
        if any(w in g for w in words):
            return key
    if track:
        for key, words in _TRACK_RULES:
            if any(w in track for w in words):
                return key
    if g in _GROUP_ALIASES:
        return _GROUP_ALIASES[g]
    if any(w in g for w in ("perc", "drum", "timpani")):
        return "perc"
    return None


class GroupColors:
    """群組名 → 群組色鍵。規則見 group_key_by_rule；其餘新群組依序循環取色。"""

    def __init__(self) -> None:
        self._extra: dict[str, str] = {}

    def key_for(self, group_name: str) -> str:
        k = group_key_by_rule(group_name)
        if k is not None:
            return k
        g = str(group_name or "other").strip().lower().partition("/")[0] or "other"
        if g not in self._extra:
            order = ["perc", "keys", "strings", "winds"]
            self._extra[g] = order[len(self._extra) % len(order)]
        return self._extra[g]


@dataclass
class TermContext:
    """補全與上色需要的專案資訊。"""

    track_ids: list[str] = field(default_factory=list)
    track_groups: dict[str, str] = field(default_factory=dict)  # track id -> group name
    groups: list[str] = field(default_factory=list)
    automation_ids: list[str] = field(default_factory=list)
    section_names: list[str] = field(default_factory=list)
    autosave_names: list[str] = field(default_factory=list)
    bus_ids: list[str] = field(default_factory=list)
    fx_slots: dict[str, dict[str, str]] = field(default_factory=dict)  # 軌 id 或 bus:名 -> {槽 id: 種類}
    clip_ids: dict[str, list[str]] = field(default_factory=dict)
    take_ids: dict[str, list[str]] = field(default_factory=dict)  # 音訊軌 id -> 錄音編號
    audio_ids: list[str] = field(default_factory=list)
    group_colors: GroupColors = field(default_factory=GroupColors)
    path_base: Path | None = None  # 相對路徑補全的基準（預設目前工作目錄）

    @classmethod
    def from_recipe(cls, recipe: dict | None, old: "TermContext | None" = None) -> "TermContext":
        ctx = cls(group_colors=old.group_colors if old else GroupColors(), path_base=old.path_base if old else None)
        if not recipe:
            return ctx
        for t in recipe.get("tracks", []):
            tid = str(t.get("id", ""))
            if not tid:
                continue
            ctx.track_ids.append(tid)
            ctx.track_groups[tid] = str(t.get("group", "other")).lower()
        ctx.audio_ids = [str(t.get("id")) for t in recipe.get("tracks", []) if t.get("kind") == "audio"]
        ctx.take_ids = {str(t.get("id")): [str(k["id"]).lstrip("t") for k in t["takes"]] for t in recipe.get("tracks", []) if t.get("takes")}
        ctx.bus_ids = [str(b.get("id")) for b in recipe.get("buses") or []]
        owners = [(str(t.get("id")), t) for t in recipe.get("tracks", [])] + [(f"bus:{b.get('id')}", b) for b in recipe.get("buses") or []]
        ctx.fx_slots = {o: {s["id"]: s["kind"] for s in d.get("fx") or []} for o, d in owners}
        ctx.clip_ids = {o: [c["id"] for c in d.get("clips") or []] for o, d in owners if d.get("clips")}
        seen: list[str] = []
        for g in list((recipe.get("mix", {}) or {}).get("group_gains_db", {}).keys()) + list(ctx.track_groups.values()):
            if g not in seen:
                seen.append(g)
        ctx.groups = seen
        ctx.automation_ids = [str(a.get("id")) for a in recipe.get("automation", []) if a.get("id")]
        ctx.section_names = [str(x.get("name")) for x in recipe.get("sections", []) if x.get("name")]
        if old is not None:
            ctx.autosave_names = list(old.autosave_names)
        # 依出現順序先登記，讓循環取色穩定
        for g in ctx.groups:
            ctx.group_colors.key_for(g)
        return ctx

    def key_for_group(self, name: str) -> str:
        return self.group_colors.key_for(name)

    def key_for_track(self, track_id: str) -> str:
        return self.group_colors.key_for(f"{self.track_groups.get(track_id, 'other')}/{track_id}")


# ───────────────────────────── 語法分詞 ─────────────────────────────
@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str  # verb | track | group | num | str | param | comment | prompt
    key: str = ""  # track/group 的群組色鍵


_TOKEN_RE = re.compile(r"""("[^"]*"?|'[^']*'?|\S+)""")
_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")
_PATH_RE = re.compile(r"(^[A-Za-z]:)|[\\/]")


def tokenize_spans(line: str, ctx: TermContext | None = None, verbs: Iterable[str] | None = None) -> list[Span]:
    """把單行指令切成上色區段。只回傳需要特別上色的區段（一般文字不回傳）。"""
    ctx = ctx or TermContext()
    verbset = set(verbs) if verbs is not None else set(known_verbs())
    spans: list[Span] = []
    idx = 0
    verb = ""
    for m in _TOKEN_RE.finditer(line):
        s, e = m.span()
        tok = m.group(0)
        if tok.startswith("#"):
            spans.append(Span(s, len(line), "comment"))
            break
        quoted = tok[:1] in ("'", '"')
        inner = tok.strip("\"'") if quoted else tok
        if idx == 0:
            if tok.lower() in verbset:
                verb = tok.lower()
                spans.append(Span(s, e, "verb"))
            idx += 1
            continue
        if inner in ctx.track_groups:
            spans.append(Span(s, e, "track", ctx.key_for_track(inner)))
        elif inner in ctx.groups and verb in ("set", "auto"):
            spans.append(Span(s, e, "group", ctx.key_for_group(inner)))
        elif quoted or (verb in ("load", "import_wav") and idx == 1) or _PATH_RE.search(inner):
            spans.append(Span(s, e, "str"))
        elif _NUM_RE.match(inner):
            spans.append(Span(s, e, "num"))
        elif (verb == "set" and idx in (1, 2) and inner.lower() in set(SET_KINDS + MASTER_PARAMS + REVERB_PARAMS)) or (
            verb in ("auto", "export", "theme", "note", "section", "tempo", "timesig", "track", "autosave") and idx == 1
        ):
            spans.append(Span(s, e, "param"))
        idx += 1
    return spans


_RESULT_NUM_RE = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?![\w])")


def result_number_spans(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), "num") for m in _RESULT_NUM_RE.finditer(text)]


# ───────────────────────────── Tab 補全 ─────────────────────────────
@dataclass
class Completion:
    start: int  # 要被取代的文字起點（游標之前）
    candidates: list[str]  # 完整的取代字串（已含必要的引號）
    labels: list[str] = field(default_factory=list)  # 顯示用名稱（右側提示）


def _split_for_completion(text: str) -> tuple[list[tuple[int, int, str]], int, str]:
    """回傳（已完成的 token 清單，目前 token 起點，目前 token 前綴）。游標在文字尾端。"""
    toks: list[tuple[int, int, str]] = []
    pos = 0
    n = len(text)
    while True:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            return toks, n, ""
        start = pos
        if text[pos] in "\"'":
            end = text.find(text[pos], pos + 1)
            if end == -1:  # 引號未閉合 → 目前 token
                return toks, start, text[start:]
            pos = end + 1
        while pos < n and not text[pos].isspace():
            pos += 1
        if pos >= n:
            return toks, start, text[start:]
        toks.append((start, pos, text[start:pos]))


def _unquote(s: str) -> str:
    return s.strip("\"'")


def _needs_quote(p: str) -> bool:
    return any(c.isspace() or c == "#" for c in p)


def complete_path(prefix: str, base: Path | None = None, limit: int = 200) -> list[str]:
    """檔案路徑補全；回傳完整路徑字串（保留使用者輸入的分隔符號風格）。目錄結尾附分隔符號。"""
    raw = _unquote(prefix)
    sep = "\\" if "\\" in raw or (not raw.count("/") and _is_windows_like()) else "/"
    cut = max(raw.rfind("\\"), raw.rfind("/"))
    dir_part = raw[: cut + 1]
    name_part = raw[cut + 1 :]
    try:
        if dir_part:
            d = Path(dir_part)
            if not d.is_absolute() and base is not None:
                d = Path(base) / d
        else:
            d = Path(base) if base is not None else Path.cwd()
        if raw[-1:] == ":" and len(raw) == 2:  # "C:" → "C:\"
            d = Path(raw + "\\")
            dir_part = raw + sep
            name_part = ""
        entries = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except (OSError, ValueError):
        return []
    out: list[str] = []
    low = name_part.lower()
    for p in entries:
        if p.name.lower().startswith(low):
            if low == "" and p.name.startswith("."):
                continue
            out.append(dir_part + p.name + (sep if p.is_dir() else ""))
            if len(out) >= limit:
                break
    return out


def _is_windows_like() -> bool:
    import os

    return os.name == "nt"


def _prefix_filter(items: Iterable[str], prefix: str) -> list[str]:
    low = prefix.lower()
    return [i for i in items if i.strip("\"'").lower().startswith(low.strip("\"'"))]


def _complete_mix(verb: str, words: list[str], cur: str, ctx: TermContext) -> list[str]:
    """fx／bus／send／route／clip 的補全候選。"""
    pos = len(words)
    sub = words[1].lower() if pos > 1 else ""
    buses = [f"bus:{b}" for b in ctx.bus_ids]
    owners = ctx.track_ids + buses
    if verb == "bus":
        return BUS_SUBS if pos == 1 else ctx.bus_ids if pos == 2 and sub in ("del", "gain") else []
    if verb == "send":
        return owners if pos == 1 else ctx.bus_ids if pos == 2 else ["off"] if pos == 3 else ["pre", "post"] if pos == 4 else []
    if verb == "route":
        return owners if pos == 1 else ["main"] + ctx.bus_ids if pos == 2 else []
    if verb == "clip":
        if pos == 1:
            return CLIP_SUBS
        if pos == 2:
            return [t for t in ctx.track_ids if t in ctx.clip_ids] or ctx.track_ids
        if pos == 3 and sub != "import":
            return ctx.clip_ids.get(words[2], [])
        if pos == 4:
            return {"tune": ["off"], "trim": ["start", "end"], "fade": ["in", "out"], "stretch": ["to"]}.get(sub, [])
        return ["on", "off"] if pos == 5 and sub == "tuneskip" else []
    # fx
    if pos == 1:
        return FX_SUBS
    if pos == 2:
        return owners
    slots = ctx.fx_slots.get(words[2], {})
    if sub == "chain":
        return list(CHAINS) if pos == 3 else []
    if sub == "add":
        if pos == 3:
            return list(BUILTIN_KINDS) + ["vst3"]
        return [f"key={t}" for t in ctx.track_ids if t != words[2]] if words[3].lower() == "duck" else []
    if pos == 3:
        return list(slots)
    if sub == "bypass":
        return ["on", "off"]
    if sub != "set":
        return []
    kind = slots.get(words[3]) if pos > 3 else None
    if kind is None and words[3].isdigit():
        kind = next(iter(list(slots.values())[int(words[3]) - 1 :]), None) if int(words[3]) else None
    names = [f"{p}=" for p in FX_DEFAULTS.get(kind or "", {})]
    if kind == "duck":
        names += ["key="] if not cur.lower().startswith("key=") else [f"key={t}" for t in ctx.track_ids if t != words[2]]
    return names


def complete(text: str, ctx: TermContext | None = None, verbs: Iterable[str] | None = None) -> Completion:
    """對游標在尾端的單行文字做補全。無候選時 candidates 為空。"""
    ctx = ctx or TermContext()
    vlist = list(verbs) if verbs is not None else known_verbs()
    toks, cur_start, cur = _split_for_completion(text)
    words = [t[2] for t in toks]
    verb = words[0].lower() if words else ""
    pos = len(words)  # 目前 token 的位置（0 = 動詞）

    if pos == 0:
        cands = _prefix_filter(vlist, cur)
        return Completion(cur_start, cands, cands)

    items: list[str] = []
    path_mode = False
    if verb == "load":
        path_mode = pos == 1
    elif verb == "import_wav":
        if pos == 1:
            path_mode = True
        elif pos == 2:
            items = ctx.track_ids
    elif verb == "set":
        kind = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = SET_KINDS
        elif kind in _TRACK_SET_KINDS:
            if pos == 2:
                items = ctx.track_ids
            elif kind == "pan" and pos == 3:
                items = PAN_WORDS
            elif kind == "eq" and pos == 3:
                items = EQ_TYPES
        elif kind == "group":
            if pos == 2:
                items = ctx.groups
        elif kind == "master":
            if pos == 2:
                items = MASTER_PARAMS
            elif pos == 3 and len(words) > 2 and words[2].lower() == "mode":
                items = MASTER_MODES
        elif kind == "reverb" and pos == 2:
            items = REVERB_PARAMS
    elif verb == "auto":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = AUTO_SUBS
        elif sub == "remove" and pos == 2:
            items = ctx.automation_ids
        elif sub == "add" and pos >= 6:
            prev = words[-1].lower() if words else ""
            if prev in ("gain", "shelf"):
                items = ctx.track_ids
            else:
                items = ["gain", "shelf"] if cur and cur[0].isalpha() or not cur else []
    elif verb == "note":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = NOTE_SUBS
        elif pos == 2:
            items = ctx.track_ids
        elif sub == "copy" and words and words[-1].lower() != "to" and pos >= 4:
            items = ["to"]
        elif sub == "del" and pos == 3:
            items = ["range"]
        elif sub in NOTE_TOOLS and pos == 3:
            items = ["all", "range", "ids"]
        elif sub == "import" and pos == 3:
            path_mode = True
        elif sub == "import" and pos == 4:
            items = ["at"]
    elif verb == "rec":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = REC_SUBS
        elif pos == 2:
            items = {"arm": ctx.track_ids + ["off"], "punch": ["off"], "input": ["default"],
                     "channels": ["stereo", "left", "right", "mono"], "monitor": ["on", "off"]}.get(sub, [])
    elif verb == "take":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = TAKE_SUBS
        elif pos == 2:
            items = ctx.audio_ids
        elif pos == 3 and sub in ("use", "del"):
            items = ctx.take_ids.get(words[2], [])
        elif pos == 3 and sub == "add":
            path_mode = True
    elif verb == "quantize":
        if pos == 1:
            items = ctx.track_ids
        elif pos == 2:
            items = QUANT_GRIDS
        elif pos >= 3:
            items = ["range"]
    elif verb == "chord":
        if pos == 1:
            items = ctx.track_ids
        elif pos == 4:
            items = CHORD_KINDS
    elif verb == "section":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = SECTION_SUBS
        elif pos == 2 and sub in ("move", "rename", "del"):
            items = [f'"{n}"' if _needs_quote(n) else n for n in ctx.section_names]
    elif verb == "tempo" and pos == 1:
        items = TEMPO_SUBS
    elif verb == "timesig" and pos == 1:
        items = ["set"]
    elif verb == "loop" and pos == 1:
        items = ["off"]
    elif verb == "track":
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = TRACK_SUBS
        elif pos == 2 and sub != "add":
            items = ctx.track_ids
        elif sub == "group" and pos == 3:
            items = ctx.groups or TRACK_GROUPS
        elif sub == "add" and pos == 3:
            items = ctx.groups or TRACK_GROUPS
        elif sub == "add" and pos == 4:
            items = TRACK_KINDS
    elif verb in ("fx", "bus", "send", "route", "clip"):
        items = _complete_mix(verb, words, cur, ctx)
    elif verb in ("sampler", "step"):
        sub = words[1].lower() if len(words) > 1 else ""
        if pos == 1:
            items = ["add", "pad", "unpad", "melodic"] if verb == "sampler" else ["set", "fill", "clear"]
        elif pos == 2 and sub != "add":
            items = ctx.track_ids
        elif sub == "add" and pos == 3:
            items = ["kit", "empty"]
        elif sub == "fill" and pos == 4:
            items = ["to"]
        elif sub == "melodic" and pos >= 3:
            path_mode = pos == 3
            items = ["root="] if pos == 4 else []
        elif sub == "pad" and pos >= 4:
            items = ["name=", "gain=", "pan=", "pitch=", "choke=", "oneshot="]
        elif sub == "set" and pos >= 6:
            items = ["swing=", "vel="]
    elif verb == "ctrl":
        items = ["set", "line", "clear"] if pos == 1 else ctx.track_ids if pos == 2 else list(CONTROL_NAMES) if pos == 3 else []
    elif verb == "bars":
        items = ["insert", "del", "copy", "repeat"] if pos == 1 else ["to"] if pos == 3 and words[1].lower() == "copy" else []
    elif verb == "tone":
        items = [*ctx.track_ids, "all"] if pos == 1 else [*TONES, "off"] if pos == 2 else []
    elif verb == "synth":
        items = ctx.track_ids if pos == 1 else [*PRESETS, *(f"{k}=" for k in (*CHOICES, *PARAMS))]
    elif verb == "plugins":
        items = ["scan", "樂器", "效果"] if pos == 1 else []
    elif verb == "midi":
        items, path_mode = (["open", "add"], False) if pos == 1 else (["at"] if pos == 3 and words[1].lower() == "add" else [], pos == 2)
    elif verb == "scale":
        if pos == 1:
            items = SCALE_ROOTS + ["off"]
        elif pos == 2:
            items = SCALE_MODES
    elif verb == "autosave":
        if pos == 1:
            items = AUTOSAVE_SUBS
        elif pos == 2 and len(words) > 1 and words[1].lower() == "restore":
            items = ["latest"] + ctx.autosave_names
    elif verb == "export" and pos == 1:
        items = EXPORT_ARGS
    elif verb == "theme" and pos == 1:
        items = THEME_ARGS

    if path_mode:
        cands = complete_path(cur, ctx.path_base)
        quoted = cur[:1] in ("'", '"')
        out = []
        for c in cands:
            if quoted or _needs_quote(c):
                q = cur[0] if quoted else '"'
                # 目錄不加結尾引號，方便繼續補全下一層
                out.append(q + c + (q if not c.endswith(("\\", "/")) else ""))
            else:
                out.append(c)
        labels = [Path(c.rstrip("\\/")).name or c for c in cands]
        return Completion(cur_start, out, labels)
    cands = _prefix_filter(items, _unquote(cur))
    return Completion(cur_start, cands, cands)


# ───────────────────────────── 歷史 ─────────────────────────────
class History:
    """指令歷史（最近 HISTORY_LIMIT 筆），可存檔、↑↓ 翻找、反向搜尋。"""

    def __init__(self, path: Path | None = None, limit: int = HISTORY_LIMIT) -> None:
        self.limit = limit
        self.path: Path | None = None
        self.items: list[str] = []
        self.index = 0  # == len(items) 代表在草稿位置
        self.draft = ""
        if path is not None:
            self.set_path(path)

    def set_path(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self.items = []
        if self.path is not None and self.path.is_file():
            try:
                for ln in self.path.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        v = json.loads(ln)
                    except ValueError:
                        v = ln
                    if isinstance(v, str) and v.strip():
                        self.items.append(v)
            except OSError:
                pass
            self.items = self.items[-self.limit :]
        self.index = len(self.items)

    def add(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if not self.items or self.items[-1] != text:
            self.items.append(text)
        self.items = self.items[-self.limit :]
        self.index = len(self.items)
        self.draft = ""
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                "\n".join(json.dumps(i, ensure_ascii=False) for i in self.items[-self.limit :]) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    def prev(self, current: str) -> str | None:
        if not self.items or self.index <= 0:
            return None
        if self.index == len(self.items):
            self.draft = current
        self.index -= 1
        return self.items[self.index]

    def next(self) -> str | None:
        if self.index >= len(self.items):
            return None
        self.index += 1
        return self.draft if self.index == len(self.items) else self.items[self.index]

    def reset_cursor(self) -> None:
        self.index = len(self.items)

    def search(self, query: str, before: int | None = None) -> int | None:
        """由新到舊找包含 query 的項目；`before` 為排除的上限索引（找更舊的）。回傳索引或 None。"""
        start = len(self.items) - 1 if before is None else before - 1
        q = query.lower()
        for i in range(start, -1, -1):
            if q in self.items[i].lower():
                return i
        return None


# ───────────────────────────── 指令面板 ─────────────────────────────
PALETTE: list[tuple[str, str]] = [
    ("ai <一句話>", "用說的：寫歌、改歌、調聲音都可以（例：ai 第二段再熱鬧一點）"),
    ("song want <欄位> <值|auto>", "自己決定：bpm、beats、key、style、solo、with、only、lead、length、complexity、bold、curve、turn（例：song want bpm 90）"),
    ("song want clear", "把自己決定的欄位全部清掉，交給 Eunomos"),
    ("song auto [想要的歌]", "不再問，沒決定的全部交給 Eunomos，直接建立專案；後面接 song write 就寫音符"),
    ("song fresh", "聊到一半的先存起來，重新開始一首"),
    ('song start "<想要的歌>"', "從頭聊一首新歌，不動目前的專案"),
    ('song talk "<你的話>"', "回答問題或補充，原話會記在那一頁"),
    ("song page [欄位] [內容]", "聊到這裡就好，看那一頁；或自己改一格（題材、用途、氣氛、起伏、聲音、速度、不要）"),
    ("song tunes [第幾條]", "寫三條主旋律，或只重寫其中一條"),
    ("song tune <第幾條> [bpm|lead|back <值>]", "就用這條，排出段落；加上 bpm、lead、back 就是改這條的速度、誰唱、誰伴奏"),
    ('song say "<你的話>"', "挑旋律的時候用說的（例：song say 第二條慢一點）"),
    ("song arrange", "還沒寫音符以前，重新排一次段落"),
    ("song cut <段落>", "還沒寫音符以前，拿掉一段"),
    ("song back [page|tunes]", "回到說過的話或三條旋律；已經寫好的歌不會變，重選會另外開一首"),
    ("song resume", "接著上次做到一半的歌"),
    ('song new "<想要的歌>"', "想三個不同的方向，不動目前的專案"),
    ('song mine "<你的畫面>"', "用自己的畫面直接開始，不另外想方向"),
    ("song pick <1-3>", "選一個方向，決定速度、調性、樂器和段落"),
    ("song write [段落|all|rest|changed] [樂器…]", "寫全部、寫一段、寫還沒寫的段落（rest）、寫改過的段落（changed），或只重寫一段裡的某些樂器"),
    ("song show", "看這首歌的計畫"),
    ("song take <段落> [第幾個版本]", "換成這一段的另一個版本"),
    ("song redo <軌|all> <小節-小節|ids 1,2> [busier|simpler|bolder|climb|sink]", "只重寫這幾小節或這幾個音，前後不動；可以要熱鬧、簡單、大膽、往上、往下"),
    ("song swap [第幾個版本]", "剛才重寫的那個地方，換成另一個版本"),
    ('song ask <軌|all> <小節-小節|ids 1,2> "<你的話>"', '用說的改選到的地方（例：song ask Piano 9-10 "最後輕下來"）'),
    ("song keep [名字]", "把聊到一半的想法和旋律存起來；給新名字就另存一份"),
    ("song kept", "看存過哪些想法"),
    ("song open <名字>", "打開存過的想法，接著做"),
    ("song set complexity|bold <0-10>", "整首的複雜度或大膽程度"),
    ("song set <段落> <bars|energy|move|mode|lead|relation> <值>", "改某一段：幾小節（還沒寫以前）、強度、升降、調式、誰唱旋律、和主題的關係"),
    ("song add <樂器> [段落]", "加一件樂器"),
    ("song remove <樂器> [段落]", "拿掉一件樂器"),
    ("song move <+/-半音>", "整首移高或移低"),
    ("hum <錄音檔>", "聽一段哼唱，整理成規矩的旋律"),
    ("hum notes <音名:拍數> …", "用打字放進一段旋律，減號是休息（例：hum notes C4:1 E4:0.5 -:0.5 G4:2）"),
    ("hum played <音名@開始-結束> …", "一段彈奏，時間用秒，會像哼唱一樣整理"),
    ("hum key <根音> [調式]", "改哼唱的調；另外還有 bpm、beats、step"),
    ("hum start <拍>", "旋律的第一個音放在第幾拍（弱起拍）"),
    ("hum move <半音>", "把哼的旋律移高或移低"),
    ("hum tune [想要的歌]", "把哼的旋律當成主旋律"),
    ("hum song [想要的歌]", "把哼的旋律直接發展成一首歌，中間不停"),
    ('hum mine "<你的畫面>"', "用自己的旋律和畫面直接開始"),
    ("hum place <軌> <小節>", "把哼的旋律放進某一軌"),
    ('load "<專案資料夾>"', "打開專案（資料夾或 recipe.json）"),
    ("run", "完整渲染分軌並混音（寫入新的 Mix 資料夾）"),
    ("remix", "沿用分軌快取，重新混音與殘響"),
    ("render", "把改過的軌重新演奏一遍，讓播放跟上（不存檔）"),
    ("set extra_db <軌> <dB>", "調整單軌增益（推桿）"),
    ("set gain <軌> <dB>", "調整單軌增益（extra_db 的別名）"),
    ("set pan <軌> <-1..1>", "設定聲像（-1 左、1 右，或 center；auto 還給自動混音）"),
    ("set pan_after_center <軌> <-1..1>", "設定殘響前置中後的聲像位移"),
    ("set wet <軌> <0..1>", "設定單軌殘響量"),
    ("set eq <軌> peak <Hz> <dB> <Q>", "套用單軌 EQ（peak／low_shelf／high_shelf）"),
    ("set eq <軌> clear", "清除單軌 EQ"),
    ("set group <群組> <dB>", "調整群組增益"),
    ("set master mode <linear_gain|tp_limiter>", "切換母帶模式（預設只調音量）"),
    ("set master target_lufs <數字|off>", "tp_limiter 模式想要的整首響度"),
    ("set master tp_target <dBTP>", "設定母帶真峰值目標"),
    ("set master tp_ceiling <dBTP>", "設定母帶真峰值上限"),
    ("set reverb rt60 <秒>", "設定殘響衰減時間"),
    ("set reverb predelay <ms>", "設定殘響預延遲"),
    ("set reverb lowcut <Hz>", "設定殘響低切"),
    ("set reverb highcut <Hz>", "設定殘響高切"),
    ("auto add <id> <a0> <a1> <b0> <b1> gain <軌> <dB>", "新增自動化區塊"),
    ("auto remove <id>", "移除自動化區塊"),
    ("auto clear", "清除所有自動化區塊"),
    ("auto pt <軌> <目標> <秒> <值> [linear|scurve]", "新增自動化車道點（目標：volume／pan／send.<匯流排>／fx.<槽>.<參數>）"),
    ("auto ptdel <軌> <目標> <秒>", "刪除自動化車道點"),
    ("auto lane <軌> <目標> clear", "清除整條自動化車道"),
    ("fx add <軌|bus:名> <效果|插件名> [槽號]", "加入效果槽（最多 8 槽；插件名＝VST3）"),
    ("fx add <軌|bus:名> duck key=<觸發軌>", "加入側鏈讓位（由觸發軌的聲音壓低本軌）"),
    ("fx chain <軌|bus:名> <vocal|return|drums>", "一次加上效果鏈（人聲／殘響回送／鼓）"),
    ("fx store <軌|bus:名> <名稱>", "把這一軌的效果存成自己的效果鏈"),
    ("fx forget <名稱>", "刪掉存過的效果鏈"),
    ("fx del <軌> <槽>", "移除效果槽"),
    ("fx move <軌> <槽> <新槽號>", "調整效果槽順序"),
    ("fx bypass <軌> <槽> [on|off]", "旁通效果槽"),
    ("fx set <軌> <槽> <參數>=<值>", "設定效果參數"),
    ("fx state <軌> <槽> <狀態檔>", "指定 VST3 效果的狀態檔"),
    ("plugins [樂器|效果]", "列出找得到的插件"),
    ("plugins scan [資料夾]", "掃描這台電腦的 VST3，或另外指定的資料夾，看哪些是樂器、哪些是效果、哪些打不開"),
    ("balance", "幫整首做混音：量過每一軌之後，一起決定音量、左右、等化、壓縮和殘響"),
    ("tone <軌|all> <詞> [1-5]", "用一個詞調音色：亮、暗、暖、厚、薄、乾淨、柔和、靠前、有力、粗糙、寬、回音…（例：tone Violin 暖 3）"),
    ("tone <軌|all> off", "拿掉用 tone 調的音色"),
    ("bus add <名稱> [dB]", "新增匯流排"),
    ("bus del <名稱>", "刪除匯流排"),
    ("bus gain <名稱> <dB>", "匯流排推桿"),
    ("send <軌|bus:名> <匯流排> <dB|off> [pre|post]", "設定送出（推桿前／後）"),
    ("route <軌|bus:名> <匯流排|main>", "改輸出到匯流排或主混音"),
    ("clip dup <軌> <片段> [位置]", "複製片段"),
    ("clip loop <軌> <片段> <次數>", "片段往後重複"),
    ("clip reverse <軌> <片段>", "片段倒著播"),
    ("clip normalize <軌> <片段> [峰值dB]", "片段音量拉到最滿"),
    ("clip xfade <軌> <片段> [秒]", "和下一個片段交叉淡化"),
    ("clip tune <軌> <片段> <強度 0-100|off> [音階]", "片段修音（例：clip tune Vox c1 60 A:minor）"),
    ("clip notes <軌> <片段>", "列出片段偵測到的音與偏差音分"),
    ("clip tuneskip <軌> <片段> <音序號> [on|off]", "指定某個音不修"),
    ("clip pitch <軌> <片段> <半音>", "片段移調"),
    ("clip stretch <軌> <片段> <倍率|to <秒>s>", "片段伸縮"),
    ("mute <軌> [on|off]", "靜音"),
    ("solo <軌> [on|off]", "獨奏"),
    ("solosafe <軌> [on|off]", "獨奏安全（有人獨奏時仍播放）"),
    ("check", "輸出前檢查（母帶、授權、規則）"),
    ("export master", "輸出母帶（授權未登記的音源會被擋下）"),
    ("export review", "輸出試聽版"),
    ("import_wav <路徑> [軌]", "匯入實錄 WAV 成新軌"),
    ("undo", "復原上一個改動"),
    ("redo", "重做剛復原的改動"),
    ("metro on|off", "節拍器（只在播放時出聲）"),
    ("countin 0|1|2", "播放前預備小節"),
    ("new <名稱> [範本] [資料夾]", "用範本建立新專案（classical／rock／orchestral／folk）"),
    ("export wav|flac|mp3 [起-訖小節] [16|24|32] [取樣率] [位元率k]", "自己選格式和範圍（例：export mp3 9-16 192k）"),
    ("export stems", "每軌一個 WAV"),
    ("export midi", "輸出編輯後的 MIDI"),
    ("history", "列出本次工作階段的指令紀錄"),
    ("status", "顯示專案與渲染狀態"),
    ("note add <軌> <小節.拍> <音高> <長度> [力度]", "新增音符（例：note add Violin 5.1 C4 1/4 90）"),
    ("note del <軌> <id…>", "刪除音符（依 id）"),
    ("note del <軌> range <位置>-<位置> [音高範圍]", "刪除範圍內的音符"),
    ("note move <軌> <id…> <+/-拍數> [+/-半音]", "移動音符（時間與音高）"),
    ("note len <軌> <id…> <長度>", "修改音符長度"),
    ("note vel <軌> <id…> <力度>", "修改音符力度"),
    ("note copy <軌> <id…> to <位置> [目標軌]", "複製音符到指定位置"),
    ("quantize <軌> <格> [強度%] [range 位置-位置]", "量化音符到格線（1/4～1/32、三連音）"),
    ("note legato <軌> <all|range|ids> [重疊拍數]", "每個音延長到下一個音"),
    ("note swing <軌> <all|range|ids> <格> <50～80>", "搖擺（例：note swing Drums all 1/8 62）"),
    ("note ramp <軌> <all|range|ids> <起始力度> <結束力度>", "力度漸強或漸弱"),
    ("note humanize <軌> <all|range|ids> [毫秒] [力度]", "時間和力度稍微不整齊"),
    ("note strum <軌> <all|range|ids> [毫秒]", "和弦一個一個刷下來"),
    ("note arp <軌> <all|range|ids> <格> [up|down|updown|played]", "和弦拆成琶音"),
    ("note accent <軌> <all|range|ids> [-5～5]", "輕重更分明（正）或更平均（負）"),
    ("note push <軌> <all|range|ids> <+/-力度>", "整體大聲或小聲一點（例：note push Violin all +10）"),
    ("note lock|unlock <軌> <all|range|ids>", "鎖住的音，AI 重寫時不會動；親手改過的音會自動鎖住"),
    ("note breathe <軌> <all|range|ids> [拍數]", "在樂句中間留出換氣，句尾收輕"),
    ("note gate <軌> <all|range|ids> <百分比>", "每個音只彈原本長度的百分之幾，小就短促"),
    ("note reverse|invert <軌> <all|range|ids>", "倒著彈，或上下顛倒"),
    ("note stretch <軌> <all|range|ids> <倍率>", "整段拉長或縮短"),
    ("note snap <軌> <all|range|ids> [根音 音階]", "把音階外的音移到最近的音階音"),
    ("note split <軌> <all|range|ids> <位置>", "在某個位置切開"),
    ("note join <軌> <all|range|ids>", "同音高的音接成一個"),
    ("ctrl set <軌> <控制器> <位置> <值>", "控制器：延音踏板、表情、調變、彎音…"),
    ("ctrl line <軌> <控制器> <起點> <值> <終點> <值>", "控制器從一個值走到另一個值"),
    ("ctrl clear <軌> <控制器> [起-訖]", "清掉控制器"),
    ("bars insert <小節> [幾小節]", "所有軌一起插入空白小節"),
    ("bars del <起-訖>", "所有軌一起拿掉幾小節，後面往前補"),
    ("bars copy <起-訖> to <小節> [over]", "整段複製到別的地方"),
    ("bars repeat <起-訖> [幾次]", "整段往後重複"),
    ("synth <軌> <音色>", "改用內建合成器（soft_pad、round_bass、bright_lead…）"),
    ("synth <軌> <參數>=<值> …", "調整合成器（例：synth Lead cutoff=1200 reso=0.4）"),
    ('midi open "<檔案>" [名稱]', "把 MIDI 檔打開成新專案"),
    ('midi add "<檔案>" [at <位置>]', "把 MIDI 檔的每一軌加進目前的專案"),
    ("chord <軌> <位置> <根音> <型態> <長度> [力度]", "一次放上和弦（maj min 7 maj7 m7 dim aug sus2 sus4）"),
    ("section add <名稱> <小節>", "在指定小節新增段落標記"),
    ("section move <名稱> <小節>", "移動段落標記"),
    ("section rename <舊名> <新名>", "段落改名"),
    ("section del <名稱>", "刪除段落標記"),
    ("tempo set <小節.拍> <BPM>", "在指定位置新增或修改速度點（不動其他速度事件）"),
    ("tempo ramp <起點> <BPM> <終點> <BPM>", "漸快或漸慢"),
    ("tempo del <小節.拍>", "刪除該位置的速度事件"),
    ("timesig set <小節> <n/d>", "從指定小節起改變拍號"),
    ("loop <小節>-<小節>", "設定循環區段（含結束小節）"),
    ("loop off", "關閉循環區段"),
    ("track add <id> <群組> <樂器代號>|vst3 <插件>", "新增軌道"),
    ("track sound <id> <樂器代號>", "換樂器"),
    ("track sound <id> vst3 <插件>", "換成電腦上的樂器插件"),
    ("track del <id>", "刪除軌道"),
    ("track dup <id> [新名稱]", "複製軌道"),
    ("track up|down <id>", "軌道往上或往下移"),
    ("track color <id> <六位色碼|off>", "軌道顏色"),
    ("track bounce <id> [新名稱]", "把樂器軌做成聲音檔放進新的音訊軌"),
    ("track rename <舊> <新>", "軌道改名"),
    ("track group <id> <群組>", "改變軌道群組"),
    ("sampler add <軌> [kit|empty]", "新增取樣器軌（預設內建鼓組）"),
    ("sampler pad <軌> <音高> [檔案] [name=] [gain=] [pan=] [pitch=] [choke=]", "設定鼓墊的取樣與參數"),
    ("sampler unpad <軌> <音高>", "移除鼓墊"),
    ("sampler melodic <軌> <檔案> root=<音高>", "單一取樣當旋律樂器"),
    ("step set <軌> <小節> <音高> <樣式> [swing=50-75] [vel=]", "步進寫入一小節（x 一般、X 重音、o 輕音、- 休止）"),
    ("step fill <軌> <來源小節> to <起>-<迄>", "把一小節複製到整段"),
    ("step clear <軌> <小節|起-迄>", "清除小節的音符"),
    ("scale <根音> <major|minor|dorian|…|off>", "設定鋼琴捲簾的音階提示"),
    ("save", "把編輯寫成 arrangement_edit_N.mid 與 recipe_edit_N.json"),
    ("save as <新名字>", "另存成新的專案，原本的不動"),
    ("rename <新名字>", "改歌名"),
    ("autosave", "立即建立一份自動存檔"),
    ("autosave list", "列出自動存檔"),
    ("autosave restore <名稱|latest>", "從自動存檔還原專案與編輯"),
    ("theme light", "切換淺色主題"),
    ("theme dark", "切換深色主題"),
    ("theme system", "跟隨 Windows 深淺設定"),
    ("theme reload", "重新讀取主題檔案"),
]


def fuzzy_score(query: str, text: str) -> int | None:
    """子序列模糊比對；越緊湊、越靠前分數越高。無法比對回傳 None。"""
    q = query.lower().replace(" ", "")
    t = text.lower()
    if not q:
        return 0
    score = 0
    pos = -1
    last = -2
    for ch in q:
        nxt = t.find(ch, pos + 1)
        if nxt == -1:
            return None
        score += 10 if nxt == last + 1 else 1
        if nxt == 0 or t[nxt - 1] in " _-<":
            score += 5
        last = nxt
        pos = nxt
    if t.startswith(q):
        score += 30
    elif q in t:
        score += 15
    return score


def palette_filter(query: str, entries: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    entries = PALETTE if entries is None else entries
    scored: list[tuple[int, int, tuple[str, str]]] = []
    for i, (tpl, desc) in enumerate(entries):
        s1 = fuzzy_score(query, tpl)
        s2 = fuzzy_score(query, desc)
        best = max([s for s in (s1, s2 if s2 is None else s2 // 2) if s is not None], default=None)
        if best is not None:
            scored.append((-best, i, (tpl, desc)))
    scored.sort()
    return [e for _, _, e in scored]
