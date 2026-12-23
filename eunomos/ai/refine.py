"""微調：使用者選了幾個音或幾小節，說一句話，語言模型決定要做哪幾件事。

選到哪裡由使用者決定，模型不能改別的地方；它只負責把話翻成動作。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .idea import LanguageModel

DOES = {
    "rewrite": "重新寫這幾小節的音，旋律或伴奏換一個",
    "busier": "重寫，音多一點、熱鬧一點、華麗一點",
    "simpler": "重寫，音少一點、簡單一點、留白多一點",
    "bolder": "重寫，和聲或旋律大膽一點、特別一點、不要那麼套路",
    "climb": "重寫，往高的地方走",
    "sink": "重寫，往低的地方走",
    "pitch": "音不重寫，全部升高（正）或降低（負），amount 是幾個半音，一個八度是 12",
    "louder": "彈得用力一點、大聲一點，amount 是 1 到 5",
    "softer": "彈得輕一點、小聲一點，amount 是 1 到 5",
    "grow": "越來越大聲、漸強",
    "fade": "越來越小聲、漸弱",
    "accent": "輕重更分明、更有力量感",
    "even": "輕重平均一點",
    "legato": "連起來，音拉長到下一個音",
    "short": "短促、跳一點",
    "breathe": "加換氣、有呼吸",
    "human": "像真人彈的，不要那麼整齊",
    "straight": "對齊拍子，整齊一點",
    "swing": "搖擺的感覺",
    "arpeggio": "把和弦拆開一個一個彈",
    "slower": "同樣的音，拉長成兩倍時間",
    "faster": "同樣的音，縮短成一半時間",
    "scale": "把不在音階裡的音移回音階",
    "remove": "把選到的音刪掉",
    "talk": "只是在問問題，什麼都不用改",
}
WRITES = ("rewrite", "busier", "simpler", "bolder", "climb", "sink")
# 說得很白的話直接照做，不用猜
PLAIN = (
    (r"漸強|越來越(大聲|強)|crescendo|gradually louder", "grow"), (r"漸弱|越來越(小聲|弱)|淡出|diminuendo|gradually (softer|quieter)|fade|(最後|結尾|尾巴)[^，。]{0,4}(輕|小聲|弱|安靜)|end(s|ing)? (more )?(soft|quiet|gent)", "fade"),
    (r"刪掉|拿掉|不要這(個|些|幾個)音|\b(delete|remove)\b", "remove"), (r"琶音|分解和弦|arpeggi", "arpeggio"), (r"搖擺|\bswing", "swing"),
    (r"換氣|呼吸|\bbreath", "breathe"), (r"短促|斷奏|跳音|staccato", "short"), (r"連奏|圓滑|legato", "legato"), (r"對齊|量化|quanti[sz]e", "straight"),
)
# 模型常會多做幾件沒說的事：話裡找不到這些字，就不做
HINTS = {
    "louder": r"大聲|用力|強|重一點|loud|strong|hard", "softer": r"小聲|輕|柔|弱|安靜|soft|quiet|gentl", "grow": r"漸|越來越|推|爬|grow|build",
    "fade": r"漸|越來越|淡|最後|結尾|fade|end", "accent": r"輕重|分明|力|重音|accent|punch", "even": r"平均|平穩|even|steady",
    "legato": r"連|圓滑|拉長|smooth|connect|sustain", "short": r"短|跳|俐落|乾脆|short|bounc|crisp", "breathe": r"換氣|呼吸|停|空|breath|space|pause",
    "human": r"真人|自然|死板|僵|機器|硬|human|natural|robot|stiff|mechanic", "straight": r"整齊|拍子|對齊|straight|tight|on (the )?beat", "swing": r"搖|swing|groov",
    "arpeggio": r"琶音|拆|分解|arpeg|broken", "slower": r"慢|拉長|slow|stretch", "faster": r"快|fast", "scale": r"音階|走音|不準|怪|scale|key|wrong|off",
    "remove": r"刪|拿掉|去掉|清掉|清空|不要(這|那)|delet|remov|clear", "pitch": r"高|低|升|降|移|八度|半音|up|down|high|low|octave|semitone",
}
SHIFT = r"往(上|下)移|移(高|低)|升高|降低|(高|低)一(點|些)|(整體|全部)[^，。]{0,3}(高|低)|\b(higher|lower)\b|(move|shift)[^,.]{0,12} (up|down)|transpose"


@dataclass(frozen=True)
class Wanted:
    do: str
    amount: int = 0


def refine(lm: LanguageModel, said: str, where: str, notes: str, seed: int = 1) -> tuple[list[Wanted], str]:
    """回傳要做的事，以及要說的一句話。"""
    q = (
        f"使用者在鋼琴捲簾裡選了：{where}。那裡現在的音：{notes}\n\n他說：「{said}」\n\n"
        "把他要的事拆成一到三個動作，照順序。能做的動作：\n" + "\n".join(f"{k}：{v}" for k, v in DOES.items())
        + "\n\n只做他說的，不要多做。說到旋律、音符、和弦不好聽或想換，用 rewrite 那一類；只是輕重、長短、高低的問題，用不重寫的動作。"
        "重寫類的動作只選一個。沒用到的 amount 填 0。\nsay：如果他是在問問題，用一句話回答；不是就填空字串。"
    )
    d = lm.ask(q, {
        "type": "object", "additionalProperties": False, "required": ["actions", "say"],
        "properties": {
            "actions": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
                "type": "object", "additionalProperties": False, "required": ["do", "amount"],
                "properties": {"do": {"type": "string", "enum": list(DOES)}, "amount": {"type": "integer", "minimum": -24, "maximum": 24}}}},
            "say": {"type": "string", "maxLength": 160},
        },
    }, seed, 0.2)
    out = [Wanted(a["do"], a["amount"]) for a in d["actions"]]
    plain = [do for words, do in PLAIN if re.search(words, said, re.I)]
    if plain and all(w.do not in plain for w in out):
        out = [Wanted(do) for do in plain]
    moved = False
    octave = re.search(r"(高|低)[^，。]{0,3}八度|octave (up|higher|down|lower)|(up|down)[^,.]{0,6} octave", said, re.I)
    if octave:
        by = 12 if re.search(r"高|up|higher", octave[0], re.I) else -12
        out = [w for w in out if w.do not in ("pitch", "climb", "sink")] + [Wanted("pitch", by)]
    elif shift := re.search(SHIFT, said, re.I):  # 音照舊，整批移高移低；移完要還在音階裡，除非他說了幾個半音
        up = bool(re.search(r"上|高|up|higher", shift[0], re.I))
        by = next((abs(w.amount) for w in out if w.do == "pitch" and w.amount), 3)
        gone = {"pitch", "climb", "sink", "scale", *(() if re.search(r"重寫|換|新的|rewrite|new|another", said, re.I) else WRITES)}
        out = [w for w in out if w.do not in gone] + [Wanted("pitch", by if up else -by)]
        if by % 12 and not re.search(r"半音|semitone|half.?step", said, re.I):
            out.append(Wanted("scale"))
            moved = True
    out = [w for w in out if w.do not in HINTS or w.do == "scale" and moved or re.search(HINTS[w.do], said, re.I)] or out[:1]
    if [w.do for w in out] == ["remove"] and not re.search(HINTS["remove"], said, re.I):  # 刪掉要他自己說
        out = [Wanted("talk")]
    seen: dict[str, Wanted] = {}
    for w in out:
        kind = "write" if w.do in WRITES else w.do
        seen.setdefault(kind, w)
    if len(seen) > 1:
        seen.pop("talk", None)
    return list(seen.values()), d["say"].strip()
