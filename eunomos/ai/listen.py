"""聽懂使用者的一句話，變成一串動作。

模型只負責選動作和填空，段落與樂器只能從這首歌真的有的裡面選；真正的指令由程式組出來，所以不會做出
指令臺做不到的事，也都能復原。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .idea import LanguageModel
from eunomos.engine.synth import PRESET_NAMES
from eunomos.engine.tone import TONES

from .instruments import INSTRUMENTS

ALL, NONE = "全部", "無"
OWN = "插件："  # 使用者電腦上的插件，在清單裡前面加這個
MOST_OWN = 40  # 太多插件會讓小模型分心
DOES = {
    "new_song": "寫一首新歌",
    "write": "重寫音符，音高和旋律都會變。section 選哪一段；只重寫一件樂器時填 track",
    "other": "換成先前寫好的另一個版本。section 必填",
    "complexity": "讓編曲更豐富（amount 正）或更簡單（amount 負），1 到 5",
    "bold": "讓和聲與旋律更大膽（正）或更保守（負），1 到 5",
    "energy": "讓一段更強（正）或更安靜（負），1 到 3。section 必填",
    "add": "加一件樂器。sound 填樂器；section 是在哪一段加",
    "remove": "拿掉一件樂器。track 填誰；section 是在哪一段拿掉",
    "swap": "把一軌換成別的樂器或合成器音色。track 填誰，sound 填新的",
    "mix": "幫整首做混音，音量、左右、等化、壓縮、殘響一次調好",
    "volume": "調一軌的音量。track 填誰，amount 是幾分貝，稍微是 2，很多是 5，變小用負數",
    "loud": "調整首成品的音量。amount 是幾分貝，變小用負數",
    "pan": "把一軌放到左邊或右邊。track 填誰，amount 是 -100（最左）到 100（最右），0 是中間",
    "reverb": "調殘響、空間感。track 填誰，amount 正是更多，負是更乾，1 到 5",
    "tone": "調音色、加效果。how 選要變成哪一種聲音，track 填誰，amount 是 1 到 5",
    "play_style": "調整彈法，音高不變：輕重、換氣、連奏、短促、搖擺、像真人。how 選一種，track 填誰，section 是哪一段，amount 是 1 到 5",
    "plugin": "在一軌掛上使用者自己的效果插件。track 填誰，sound 填插件",
    "find_plugins": "掃描這台電腦上裝了哪些插件",
    "mute": "把一軌靜音",
    "solo": "只聽一軌",
    "unmute": "取消靜音和單獨聽",
    "tempo": "改速度。amount 是新的每分鐘拍數",
    "faster": "變快（正）或變慢（負），amount 是百分之幾",
    "transpose": "整首升高或降低，amount 是幾個半音",
    "undo": "復原上一步",
    "redo": "重做",
    "play": "播放",
    "stop": "停止播放",
    "render": "重新算出聲音",
    "export": "輸出成檔案。text 填 midi 或 audio",
    "talk": "只是在聊天或問問題，什麼都不用改",
}

# 彈法：給模型看的詞 → 指令
STYLES = {
    "輕重更明顯": "accent", "輕重更平均": "even", "有呼吸、會換氣": "breathe", "連起來": "legato", "短促": "short", "搖擺": "swing", "像真人彈的": "human",
}
SOUNDS = {i.name: i.key for i in INSTRUMENTS.values()} | {f"合成器：{name}": f"synth:{key}" for key, name in PRESET_NAMES.items()}
MEANS = {
    "亮": "悶、不清楚時用", "暗": "太亮時用", "暖": "冷、單薄時用", "厚": "沒有份量時用", "薄": "太厚重時用", "乾淨": "混濁、糊在一起時用",
    "柔和": "刺耳、尖銳時用", "靠前": "聽不清楚、想突出時用", "遠": "想退到後面時用", "有力": "軟弱、沒有衝擊時用", "粗糙": "想要失真、破音",
    "復古": "老唱片、Lo-fi", "回音": "一聲一聲重複", "抖動": "音量快速抖", "左右飄": "在左右之間移動",
}
HOWS = {**{name: key for key, name in TONES.items()}, "原來的聲音": "off", **STYLES}


@dataclass
class Scene:
    """這首歌現在的樣子，給模型看的部分。"""

    title: str = ""
    sections: list[str] = field(default_factory=list)
    tracks: dict[str, str] = field(default_factory=dict)  # 軌道 id → 樂器名稱
    bpm: float = 0.0
    instruments: list[str] = field(default_factory=list)  # 使用者自己的樂器插件
    effects: list[str] = field(default_factory=list)  # 使用者自己的效果插件


@dataclass(frozen=True)
class Action:
    do: str
    section: int | None  # 第幾段，從 1 算；None 是全部
    track: str | None
    sound: str | None
    amount: float
    text: str
    how: str = ""  # 音色或彈法的代號


def understand(lm: LanguageModel, said: str, scene: Scene, seed: int = 1) -> tuple[list[Action], str]:
    """回傳要做的事，以及要對使用者說的一句話。"""
    sections = [f"{i}. {n}" for i, n in enumerate(scene.sections, 1)]
    if scene.title:
        now = (f"現在開著的歌：{scene.title}，每分鐘 {scene.bpm:g} 拍。\n段落：{'；'.join(sections) or '沒有'}\n"
               f"軌道：{'；'.join(f'{k}＝{v}' for k, v in scene.tracks.items()) or '沒有'}")
        does = {k: v for k, v in DOES.items() if k != "plugin" or scene.effects}
        if scene.instruments or scene.effects:
            now += f"\n使用者自己的插件：樂器有 {'、'.join(scene.instruments[:MOST_OWN]) or '沒有'}；效果有 {'、'.join(scene.effects[:MOST_OWN]) or '沒有'}"
    else:
        now = "現在沒有開著的歌。"
        does = {k: DOES[k] for k in ("new_song", "find_plugins", "talk")}
    q = (
        f"{now}\n\n使用者說：「{said}」\n\n把他要的事拆成一個或幾個動作，照順序。一句話裡有兩件事就寫兩個動作，例如「鋼琴暖一點，放左邊」是 tone 和 pan。能做的動作：\n"
        + "\n".join(f"{k}：{v}" for k, v in does.items())
        + (f"\n\ntone 的 how：{'；'.join(n + (f'（{MEANS[n]}）' if n in MEANS else '') for n in TONES.values())}；原來的聲音（拿掉調過的音色）。\n"
           f"play_style 的 how：{'、'.join(STYLES)}。" if scene.title else "")
        + f"\n\n沒用到的欄位：section 填「{ALL}」，track、sound 和 how 填「{NONE}」，amount 填 0，text 填空字串。\n"
        "只做他說的，不要多做。說的是新的歌才用 new_song；要改現在這首就用其他動作。\n"
        "講到聲音聽起來怎樣（悶、刺、厚一點、暖一點、太薄、想要復古），用 tone，不要用 volume；講到音符怎麼彈（死板、沒有輕重、沒有呼吸、太黏、短促一點、連一點），用 play_style，how 填彈法，不要用 write；講到誰太大聲，用 volume。\n"
        "say：用一句話告訴他你要做什麼，口語、具體。如果他是在問問題，就在這裡回答。"
    )
    item = {
        "type": "object", "additionalProperties": False,
        "required": ["do", "section", "track", "sound", "how", "amount", "text"],
        "properties": {
            "do": {"type": "string", "enum": list(does)},
            "section": {"type": "string", "enum": [ALL, *sections]},
            "track": {"type": "string", "enum": [NONE, *scene.tracks]},
            "sound": {"type": "string", "enum": [NONE, *SOUNDS, *(OWN + n for n in (*scene.instruments[:MOST_OWN], *scene.effects[:MOST_OWN]))]},
            "how": {"type": "string", "enum": [NONE, *HOWS]},
            "amount": {"type": "integer", "minimum": -200, "maximum": 200},
            "text": {"type": "string", "maxLength": 200},
        },
    }
    d = lm.ask(q, {
        "type": "object", "additionalProperties": False, "required": ["actions", "say"],
        "properties": {
            "actions": {"type": "array", "items": item, "minItems": 1, "maxItems": 5},
            "say": {"type": "string", "maxLength": 200},
        },
    }, seed, 0.2)
    return [_action(a, sections) for a in d["actions"]], d["say"].strip()


def _action(a: dict[str, Any], sections: list[str]) -> Action:
    how = HOWS.get(a["how"], "")
    do = a["do"]
    if do in ("tone", "play_style", "write") and how:  # 這幾個動作很像，用選的詞決定是哪一個
        do = "play_style" if how in STYLES.values() else "tone"
    return Action(
        do, sections.index(a["section"]) + 1 if a["section"] in sections else None,
        None if a["track"] == NONE else a["track"],
        f"vst3:{a['sound'][len(OWN):]}" if a["sound"].startswith(OWN) else SOUNDS.get(a["sound"]), float(a["amount"]), a["text"].strip(), how,
    )
