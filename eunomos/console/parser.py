"""Eunomos 多行指令臺解析器（Parser）。

支援指令集：
  load <path>
  run
  remix
  set <category> ...
  auto add|remove|clear ...
  check
  export master|review
  undo
  history
  status
  import_wav <path> [track_id]
  note / quantize / chord / section / tempo / timesig / loop / track / scale   （U2 編輯，見 docs/u2_edit_commands.md）
  save / autosave
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass


class CommandSyntaxError(ValueError):
    """指令語法錯誤，明確指出行號、原文與原因。"""

    def __init__(self, line_no: int, raw_line: str, reason: str) -> None:
        self.line_no = line_no
        self.raw_line = raw_line
        self.reason = reason
        super().__init__(f"第 {line_no} 行指令語法錯誤（`{raw_line}`）：{reason}")


@dataclass(frozen=True)
class ParsedCommand:
    line_no: int
    raw: str
    op: str
    args: tuple[str, ...]


VALID_OPS = {
    "load",
    "run",
    "remix",
    "render",
    "set",
    "auto",
    "check",
    "export",
    "undo",
    "history",
    "status",
    "import_wav",
    "theme",
    # U2：編輯指令
    "note",
    "quantize",
    "chord",
    "section",
    "tempo",
    "timesig",
    "loop",
    "track",
    "scale",
    "save",
    "rename",
    "autosave",
    # U3：混音
    "fx",
    "bus",
    "send",
    "route",
    "mute",
    "solo",
    "solosafe",
    # U4：音訊軌
    "audio",
    "clip",
    # U5
    "redo",
    "metro",
    "countin",
    "new",
    # U7：取樣器與步進
    "sampler",
    "step",
    # U6：錄音
    "rec",
    "take",
    # 作曲
    "song",
    "hum",
    "ai",
    # 工具
    "ctrl",
    "bars",
    "synth",
    "midi",
    "tone",
    "balance",
    "plugins",
}

# U2 編輯指令的最少參數與用法提示（細部語法由執行器驗證）
EDIT_USAGE: dict[str, tuple[int, str]] = {
    "note": (1, "note add|del|move|len|vel|copy … 或 note legato|swing|ramp|humanize|strum|arp|reverse|invert|stretch|snap|split|join|push|lock|unlock <軌> <all|range 起-訖|ids 1,2> …（例：note swing Drums all 1/8 62）"),
    "quantize": (2, "quantize <軌> <格> [強度%] [range 小節.拍-小節.拍]（例：quantize Violin 1/16 80%）"),
    "chord": (5, "chord <軌> <位置> <根音> <型態> <長度> [力度]（例：chord Piano 5.1 C3 maj7 1）"),
    "section": (1, "section add|move|rename|del …（例：section add 副歌 17）"),
    "tempo": (1, "tempo set <小節.拍> <BPM> | tempo ramp <起點> <BPM> <終點> <BPM> | tempo del <小節.拍>"),
    "timesig": (1, "timesig set <小節> <n/d>"),
    "loop": (1, "loop <小節>-<小節> 或 loop off"),
    "track": (1, "track add|del|rename|group|sound|dup|up|down|color|bounce …（例：track dup Violin）"),
    "scale": (1, "scale <根音> <major|minor|dorian|…|off>"),
    "fx": (2, "fx add|chain|store|forget|del|move|bypass|set|state <軌|bus:名> …（例：fx add Violin comp、fx chain Vox vocal）"),
    "bus": (2, "bus add <名稱> [dB] | bus del <名稱> | bus gain <名稱> <dB>"),
    "send": (3, "send <軌|bus:名> <匯流排> <dB|off> [pre|post]"),
    "route": (2, "route <軌|bus:名> <匯流排|main>"),
    "mute": (1, "mute <軌> [on|off]"),
    "solo": (1, "solo <軌> [on|off]"),
    "solosafe": (1, "solosafe <軌> [on|off]"),
    "audio": (2, "audio add <軌道id> [群組]"),
    "clip": (2, "clip import|move|trim|split|dup|loop|reverse|normalize|xfade|gain|fade|del|tune|tuneskip|notes|pitch|stretch <軌> …（例：clip import Vox take1.wav at 5.1）"),
    "metro": (1, "metro on|off"),
    "countin": (1, "countin 0|1|2"),
    "new": (1, "new <名稱> [範本] [資料夾]（例：new mysong rock）"),
    "sampler": (2, "sampler add|pad|unpad|melodic <軌> …（例：sampler add Drums kit）"),
    "step": (3, "step set|fill|clear <軌> …（例：step set Drums 1 36 x---x---x---x---）"),
    "rec": (2, "rec arm|punch|input|output|midi|channels|monitor|offset …（例：rec arm Vox）"),
    "take": (2, "take add|use|del|list <軌> …（例：take use Vox 2 9.1 13.1）"),
    "song": (1, "song start <想要的歌> | talk <你的話> | page [欄位] [內容] | tunes [第幾條] | tune <第幾條> | arrange | back | want <欄位> <值> | new <想要的歌> | mine <你的畫面> | pick <1-3> | write [段|rest|changed] [樂器…] | take <段> [版本] | redo <軌|all> <小節-小節|ids 1,2> [busier|simpler|bolder|climb|sink] | swap [版本] | ask <軌|all> <小節-小節|ids 1,2> <你的話> | keep [名字] | kept | open <名字> | set … | add|remove <樂器> [段] | move <半音> | show"),
    "hum": (1, "hum <錄音檔> | notes C4:1 -:0.5 … | played C4@0-0.48 … | key A minor | bpm 90 | beats 3 | step 1/16 | start 4 | move -3 | tune [想要的歌] | song [想要的歌] | mine <你的畫面> | place <軌> <小節>"),
    "ai": (1, "ai <一句話>（例：ai 副歌再熱鬧一點）"),
    "ctrl": (3, "ctrl set <軌> <控制器> <位置> <值> | line <軌> <控制器> <起點> <值> <終點> <值> | clear <軌> <控制器> [起-訖]（控制器：expr mod pedal bend volume pan）"),
    "bars": (2, "bars insert <小節> [幾小節] | del <起-訖> | copy <起-訖> to <小節> [over] | repeat <起-訖> [幾次]"),
    "synth": (2, "synth <軌> <音色> 或 synth <軌> <參數>=<值> …（例：synth Lead soft_pad cutoff=1200）"),
    "midi": (2, "midi open <檔.mid> [名稱] | midi add <檔.mid> [at <位置>]"),
    "tone": (2, "tone <軌|all> <亮|暗|暖|厚|薄|乾淨|柔和|靠前|遠|有力|粗糙|復古|寬|窄|合唱感|旋轉|回音|抖動|左右飄|off> [1-5]"),
    "balance": (0, "balance"),
    "save": (0, "save | save as <新名字>"),
    "rename": (1, "rename <新名字>"),
    "plugins": (0, "plugins [樂器|效果] | plugins scan [資料夾]"),
    "autosave": (0, "autosave 或 autosave restore <名稱|latest> 或 autosave list"),
}


def _tokenize_windows_safe(line: str) -> list[str]:
    """切分指令 token，保留 Windows 反斜線路徑（不因 POSIX 跳脫吃掉 `\\`）。"""
    lex = shlex.shlex(line, posix=False)
    lex.whitespace_split = True
    lex.commenters = ""  # `#` 會出現在音名（F#3）裡，註解改由下方手動處理
    raw_tokens = []
    for tok in lex:
        if tok.startswith("#"):
            break
        raw_tokens.append(tok)
    cleaned: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    return cleaned


def quote(name: str) -> str:
    """把名字放進指令裡：有空白，或用 # 開頭（會被當成註解）時加引號。"""
    return f'"{name}"' if (not name or name[0] == "#" or any(c.isspace() for c in name)) else name


def parse_command_line(line: str, line_no: int = 1) -> ParsedCommand | None:
    """解析單行指令；空行或 `#` 註解回傳 None。"""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    try:
        tokens = _tokenize_windows_safe(stripped)
    except ValueError as exc:
        raise CommandSyntaxError(line_no, stripped, f"引號未閉合或字元錯誤：{exc}") from exc
    if not tokens:
        return None
    op = tokens[0].lower()
    if op not in VALID_OPS:
        raise CommandSyntaxError(
            line_no,
            stripped,
            f"未知指令 `{tokens[0]}`；支援指令：{', '.join(sorted(VALID_OPS))}",
        )
    args = tuple(tokens[1:])

    # 基礎參數數量檢查
    if op == "import_wav" and len(args) < 1:
        raise CommandSyntaxError(line_no, stripped, "import_wav 需要指定 WAV 檔路徑")
    if op == "load" and len(args) < 1:
        raise CommandSyntaxError(line_no, stripped, "load 需要指定 recipe.json 或專案目錄路徑")
    if op in EDIT_USAGE and len(args) < EDIT_USAGE[op][0]:
        raise CommandSyntaxError(line_no, stripped, f"參數不足；用法：{EDIT_USAGE[op][1]}")
    if op in ("run", "remix", "render", "check", "undo", "history", "status", "redo") and len(args) > 0:
        raise CommandSyntaxError(line_no, stripped, f"`{op}` 不接受額外參數")
    if op == "export":
        first = args[0].lower() if args else ""
        if first not in ("master", "review", "flac", "stems", "midi", "wav", "mp3") or (len(args) > 1 and first not in ("wav", "mp3", "flac")):
            raise CommandSyntaxError(line_no, stripped, "export 只接受 `export master`、`export review`、`export stems`、`export midi`，"
                                                       "或 `export wav|mp3|flac [起-訖小節] [16|24|32] [取樣率] [位元率k]`")
    if op == "set" and len(args) < 3:
        raise CommandSyntaxError(line_no, stripped, "set 至少需要 3 個參數，例如 `set extra_db Violin_Lead_Long 10.0`")
    if op == "auto" and len(args) < 1:
        raise CommandSyntaxError(line_no, stripped, "auto 需要子指令：add、remove 或 clear")
    if op == "theme":
        if len(args) != 1 or args[0].lower() not in ("reload", "light", "dark", "system"):
            raise CommandSyntaxError(
                line_no, stripped, "theme 支援 `theme reload`、`theme light`、`theme dark`、`theme system`"
            )

    return ParsedCommand(line_no=line_no, raw=stripped, op=op, args=args)


def parse_script(script: str) -> list[ParsedCommand]:
    """解析多行指令文字為 ParsedCommand 清單。"""
    cmds: list[ParsedCommand] = []
    for idx, line in enumerate(script.splitlines(), 1):
        parsed = parse_command_line(line, line_no=idx)
        if parsed is not None:
            cmds.append(parsed)
    return cmds
