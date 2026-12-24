"""右側的對話欄：打字作曲，或切到指令。兩邊做的事都是同一套指令。

對話只負責把一句話送出去、把結果講回來；真正執行的是主視窗（`command_requested`）。
"""

from __future__ import annotations

import html
import re
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from eunomos.console.tracks import source_name
from eunomos.gui.theme import ThemeManager
from eunomos.gui.widgets.flow_cards import AUTO, Card, GrowingText, Listening, PageCard, PlanCard, TuneCard, plain
from eunomos.gui.widgets.icons import IconButton
from eunomos.gui.widgets.options_card import OptionsCard
from eunomos.gui.widgets.segments import SegmentsWidget
from eunomos.gui.widgets.setup_card import SetupCard
from eunomos.gui.widgets.terminal_panel import TerminalPanel
from eunomos.speak import english, keep, tr

WIDTH = 372
BUBBLE = 270  # 使用者訊息最寬幾像素
HELLO = "說說你想要的歌。沒說到的，由我決定。"
STAGES = {"[1/3": "正在演奏每一種樂器", "[2/3": "正在混音", "[3/3": "正在準備播放"}
PLAN = "看段落"  # 不是指令：把段落表再擺出來一次
REST = ("接著寫", "song write rest\nbalance\nrun", "ton")
PROMPT = "在這裡打字"
PROMPTS = {"ask": "在這裡回答", "page": "還想補充什麼", "tunes": "想怎麼改哪一條"}


def say_script(text: str) -> str:
    """一句話 → `ai` 指令。引號換成全形，才不會被當成指令的引號。"""
    return f'ai "{plain(text)}"'


class ChatPanel(QFrame):
    command_requested = Signal(str)
    hum_requested = Signal()
    cancel_requested = Signal()
    folder_requested = Signal(str)
    listening = Signal()  # 要開始試聽旋律了，正在播的歌先停

    def __init__(self, session: Any, theme_manager: ThemeManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatPanel")
        self.setFixedWidth(WIDTH)
        self.session, self._theme = session, theme_manager
        self._code: list[tuple[QLabel, list[str]]] = []
        self._actions: QWidget | None = None
        self._told = False  # 說過一次「還在問問題」就夠了
        self._warned = False  # 公開前先聽一遍的提醒，一次就好
        self._cards: list[QFrame] = []
        self._step = ""  # 正在做的新歌在等什麼：ask、page、tunes；空的就是平常的對話
        self._tunes = Listening(self)
        self._tunes.started.connect(self.listening.emit)
        self._tunes.sound.failed.connect(lambda t: self.say(t, "error"))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_head())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_talk())
        self.terminal = TerminalPanel(theme_manager=theme_manager)
        self.pages.addWidget(self.terminal)
        lay.addWidget(self.pages, 1)
        self.setup = SetupCard()
        self.setup.ready.connect(lambda: self.say("模型都準備好了，可以開始作曲。說說你想要的歌。"))
        box = QHBoxLayout()
        box.setContentsMargins(18, 0, 18, 8)
        box.addWidget(self.setup)
        lay.addLayout(box)
        lay.addWidget(self._build_progress())
        lay.addWidget(self._build_composer())
        if theme_manager is not None:
            theme_manager.theme_reloaded.connect(lambda _t=None: self._paint_code())
        self.say(HELLO, "quiet")
        if session.flow is not None and session.flow.step != "plan":
            self.say("上次有一首歌做到一半。", "quiet")
            self._offer([("接著做", "song resume", "ton")])

    # ── 版面 ──────────────────────────────────────────────────────────
    def _build_head(self) -> QWidget:
        head = QFrame()
        head.setObjectName("ChatHead")
        head.setFixedHeight(56)
        lay = QHBoxLayout(head)
        lay.setContentsMargins(18, 0, 18, 0)
        name = QLabel("Eunomos")
        name.setObjectName("ChatName")
        self.mode = SegmentsWidget([("talk", "打字"), ("command", "指令")], width=44)
        self.mode.chosen.connect(self.set_mode)
        dot = QFrame()
        dot.setObjectName("ChatDot")
        dot.setFixedSize(7, 7)
        lay.addWidget(dot)
        lay.addSpacing(4)
        lay.addWidget(name)
        lay.addStretch(1)
        lay.addWidget(self.mode)
        return head

    def _build_talk(self) -> QWidget:
        self.scroll = QScrollArea()
        self.scroll.setObjectName("ChatScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        self.lines = QVBoxLayout(host)
        self.lines.setContentsMargins(18, 18, 18, 12)
        self.lines.setSpacing(12)
        self.lines.addStretch(1)
        self.scroll.setWidget(host)
        bar = self.scroll.verticalScrollBar()
        self._top: QWidget | None = None  # 比畫面還長的一疊卡片，停在第一張
        bar.rangeChanged.connect(lambda _a, b: bar.setValue(min(b, max(0, self._top.y() - 60)) if self._top is not None else b))  # 平常停在最新的訊息
        return self.scroll

    def _build_progress(self) -> QWidget:
        self.progress = QFrame()
        self.progress.setObjectName("ChatProgress")
        lay = QVBoxLayout(self.progress)
        lay.setContentsMargins(18, 6, 12, 0)
        lay.setSpacing(2)
        row = QHBoxLayout()
        self.progress_text = QLabel("")
        self.progress_text.setObjectName("ChatNote")
        self.progress_text.setWordWrap(True)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("ChatCancelBtn")
        self.cancel_btn.setProperty("role", "tool")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.progress_text, 1)
        row.addWidget(self.cancel_btn)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("ChatProgressBar")
        lay.addLayout(row)
        lay.addWidget(self.progress_bar)
        self.progress.setVisible(False)
        self._doing, self._since = "", 0.0
        self._clock = QTimer(self)  # 一秒跳一次：同一步做很久的時候，看得出來還在做
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        return self.progress

    def _tick(self) -> None:
        sec = int(time.monotonic() - self._since)
        self.progress_text.setText(tr(self._doing) + f"  {sec // 60}:{sec % 60:02d}")

    def _build_composer(self) -> QWidget:
        wrap = QWidget()
        outer = QVBoxLayout(wrap)
        outer.setContentsMargins(12, 6, 12, 12)
        outer.setSpacing(4)
        self.options = OptionsCard(self.session)
        self.options.changed.connect(self._show_wish)
        self.options.hide()
        outer.addWidget(self.options)
        self.options_btn = QPushButton("選項")
        self.options_btn.setProperty("role", "tool")
        self.options_btn.setCheckable(True)
        self.options_btn.setToolTip("自己決定速度、拍子、調、風格、樂器和長度")
        self.options_btn.toggled.connect(self.options.setVisible)
        self.wish_label = QLabel("")
        self.wish_label.setObjectName("ChatNote")
        self.wish_label.setContentsMargins(8, 0, 8, 0)
        outer.addWidget(self.wish_label)
        well = QFrame()
        well.setProperty("role", "well")
        well.setObjectName("ChatWell")
        outer.addWidget(well)
        lay = QVBoxLayout(well)
        lay.setContentsMargins(4, 0, 0, 0)
        lay.setSpacing(2)
        self.input = GrowingText(PROMPT)
        self.input.setObjectName("ChatInput")
        self.input.submitted.connect(self._send)
        lay.addWidget(self.input)
        lay.addWidget(self.terminal.input_row)
        self.terminal.input_row.setVisible(False)

        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 0, 0)
        row.addStrut(46)  # 送出鈕要多高
        row.setSpacing(4)
        self.rich = QSlider(Qt.Orientation.Horizontal)
        self.rich.setObjectName("RichSlider")
        self.rich.setRange(0, 20)
        self.rich.setPageStep(2)
        self.rich.setFixedHeight(30)
        self.rich.setAccessibleName("編曲的豐富程度")
        self.rich.valueChanged.connect(self._show_rich)
        self.rich.sliderReleased.connect(self._set_rich)
        self.rich.actionTriggered.connect(lambda a: QTimer.singleShot(0, self._set_rich) if a != 7 else None)  # 7＝拖曳中
        self.options.add_row("豐富", self.rich)
        self.tune_btn = QPushButton("給一段旋律")
        self.tune_btn.setObjectName("ChatTuneBtn")
        self.tune_btn.setProperty("role", "tool")
        self.tune_btn.setToolTip("用哼的或用彈的，Eunomos 會把它寫成歌")
        self.tune_btn.clicked.connect(self.hum_requested.emit)
        self.send_btn = IconButton("send", "送出（Enter）", self._theme, color="on_key", role="primary")
        self.send_btn.setObjectName("ChatSendBtn")
        self.send_btn.clicked.connect(self._send)
        row.addWidget(self.options_btn)
        row.addWidget(self.tune_btn)
        row.addStretch(1)
        row.addWidget(self.send_btn)
        lay.addLayout(row)
        self.rich.setValue(15)
        self._show_rich()
        self._show_wish()
        return wrap

    # ── 輸入 ──────────────────────────────────────────────────────────
    def set_mode(self, mode: str) -> None:
        talk = mode != "command"
        self.mode.select("talk" if talk else "command")
        self.pages.setCurrentIndex(0 if talk else 1)
        self.input.setVisible(talk)
        self.terminal.input_row.setVisible(not talk)
        self.focus_input()

    def focus_input(self) -> None:
        (self.input if self.pages.currentIndex() == 0 else self.terminal.console_input).setFocus()

    def _send(self) -> None:
        if self.pages.currentIndex() == 1:
            self.terminal.submit()
            return
        text = self.input.toPlainText().strip()
        if not text or not self.send_btn.isEnabled():
            return
        self.input.clear()
        self.me(text)
        if self._step in ("ask", "page"):
            self.command_requested.emit(f'song talk "{plain(text)}"')
        elif self._step == "tunes":
            self.command_requested.emit(f'song say "{plain(text)}"')
        else:
            self.command_requested.emit(say_script(text))

    def _wait_for(self, step: str) -> None:
        """接下來打的字要怎麼聽。"""
        self._step = step if step in PROMPTS else ""
        self.input.setPlaceholderText(PROMPTS.get(self._step, PROMPT))
        self.input.setAccessibleName(self.input.placeholderText())

    def talking(self) -> bool:
        """有一首新歌正在聊。"""
        return bool(self._step)

    def choosing(self) -> bool:
        return self._step == "tunes"

    def _show_rich(self) -> None:
        self.rich.setToolTip(f"編曲的豐富程度：{self.rich.value() / 2:g}（0 最簡單，10 最滿）。下次寫的時候生效")

    def _set_rich(self) -> None:
        """記成下一首新歌的設定；現在開著的歌也跟著改。"""
        want, song = self.rich.value() / 2, self.session.song
        self.session.execute_script(f"song want complexity {want:g}")
        self._show_wish()
        if song is not None and abs(song.complexity * 10 - want) > 0.01:
            self.command_requested.emit(f"song set complexity {want:g}")

    def _show_wish(self) -> None:
        text = "，".join(self.session.wish.words())
        self.wish_label.setToolTip(text)
        self.wish_label.setText(self.wish_label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, WIDTH - 50))
        self.wish_label.setVisible(bool(text))

    def sync(self) -> None:
        """讓豐富程度跟著目前這首歌，選項跟著真正的設定。"""
        self.options.sync()
        self._show_wish()
        song = self.session.song
        if song is not None and not self.rich.isSliderDown():
            self.rich.blockSignals(True)
            self.rich.setValue(round(song.complexity * 20))
            self.rich.blockSignals(False)
            self._show_rich()

    # ── 訊息 ──────────────────────────────────────────────────────────
    def _add(self, w: QWidget, align: Qt.AlignmentFlag | None = None) -> None:
        at = self.lines.count() - 1
        self.lines.insertWidget(at, w, 0, align) if align is not None else self.lines.insertWidget(at, w)

    def _label(self, text: str, name: str) -> QLabel:
        w = QLabel(text)
        w.setObjectName(name)
        w.setWordWrap(True)
        w.setTextFormat(Qt.TextFormat.PlainText)
        w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return w

    def me(self, text: str) -> None:
        self._top = None
        w = self._label(keep(text), "ChatMe")
        self._add(w, Qt.AlignmentFlag.AlignRight)
        w.ensurePolished()  # 放進視窗之後才有正確的字型
        w.setFixedWidth(min(BUBBLE, max(w.fontMetrics().horizontalAdvance(s) for s in text.splitlines()) + 36))
        w.setMinimumHeight(w.heightForWidth(w.width()))  # 靠右擺的字，版面只留一行的高度，長的話會被切掉

    def say(self, text: str, tone: str = "") -> None:
        if text:
            w = self._label(keep(tr(text).replace("`", "")), "ChatSay")  # 指令回報裡的 ` 是給指令區看的
            w.setProperty("tone", tone)
            self._add(w)

    def _plain(self, r: Any) -> str:
        """指令的回報，用使用者在畫面上看到的樂器名字說；混音的每一步記在指令區，這裡只說好了。"""
        text = r.message.split("。")[0] + "。" if r.op == "balance" and len((r.data or {}).get("did") or ()) > 1 else r.message
        if english():
            return text
        names = {t["id"]: source_name(t) for t in (self.session.recipe or {}).get("tracks") or [] if t.get("sound")}
        for t in sorted(names, key=len, reverse=True):
            if list(names.values()).count(names[t]) == 1:
                text = re.sub(rf" ?(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_]) ?", names[t], text)
        return text

    def _commands(self, lines: list[str]) -> None:
        well = QFrame()
        well.setProperty("role", "well")
        lay = QVBoxLayout(well)
        lay.setContentsMargins(2, 0, 2, 0)
        label = self._label("", "ChatCommands")
        label.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(label)
        self._code.append((label, lines))
        self._paint_code()
        see = QPushButton("看指令")
        see.setObjectName("SeeCommandsBtn")
        see.setProperty("role", "compact")
        see.setCheckable(True)
        see.toggled.connect(well.setVisible)
        see.toggled.connect(lambda on: see.setText("收起指令" if on else "看指令"))
        self._add(see, Qt.AlignmentFlag.AlignLeft)
        well.hide()
        self._add(well)

    def _paint_code(self) -> None:
        color = self._theme.color("accent").name() if self._theme is not None else "#8e595c"
        for label, lines in self._code:
            rows = (line.partition(" ") for line in lines)
            label.setText("<br>".join(f'<span style="color:{color}">{html.escape(a)}</span> {html.escape(c)}' for a, _, c in rows))

    # ── 做新歌的卡片 ─────────────────────────────────────────────────────
    def _quick(self, line: str) -> bool:
        """卡片上馬上做完的小修改。"""
        if not self.send_btn.isEnabled():
            return False
        try:
            self.session.execute_script(line)
        except Exception as exc:  # 做不到的值：說明原因，欄位回到原本的樣子
            self.say(str(exc), "error")
            return False
        return True

    def _show_cards(self, cards: list[Card]) -> None:
        self._tunes.stop_all()
        for old in self._cards:
            old.setEnabled(False)
        self._cards = list(cards)
        self._top = cards[0] if len(cards) > 1 else None
        for c in cards:
            c.ask.connect(self._asked)
            self._add(c)

    def _asked(self, text: str, script: str) -> None:
        if self.send_btn.isEnabled():
            self._tunes.stop_all()
            self.me(text)
            self.command_requested.emit(script)

    def _flow(self, d: dict[str, Any], message: str) -> None:
        """做新歌的流程走到哪裡，就擺出那一步要用的東西。"""
        flow, step = self.session.flow, d["flow"]
        if d.get("page") and step in ("tunes", "plan"):
            step = "page"
        self._wait_for(step)
        if step == "leave":
            self._show_cards([])
            self.say(message)
            self._offer([("接著做", "song resume", "ton")])
        elif step == "ask":
            self._show_cards([])
            self.say(message)
            if not self._told:
                self._told = True
                self.say("現在還在問問題，還沒開始寫。按「寫成歌」就會開始。", "quiet")
            hear = [] if self.session.flow_solo else [("先聽三條旋律", "song tunes", "")]
            self._offer([("寫成歌", AUTO, "ton"), *hear], less=[("跳過這題", 'song talk "不知道"', "tool"), ("先不做了", "song leave", "tool")])
        elif step == "page":
            again = any(not t.own for t in flow.tunes)
            self._show_cards([PageCard(flow.talk.page, self._quick, self.session.flow_solo, again)])
            self._offer([*([("回去選旋律", "song back", "")] if again else []), ("先不做了", "song leave", "tool")])
        elif step == "tunes":
            self.say("聽聽看，選一條當主旋律。")
            cards = [TuneCard(i, t, self._theme, self._quick) for i, t in enumerate(flow.tunes, 1)]
            for c in cards:
                c.play.connect(lambda _n, c=c: self._tunes.toggle(c))
            self._show_cards(cards)
            hum = QPushButton("給一段旋律")
            hum.clicked.connect(self.hum_requested.emit)
            self._offer([("再寫三條", "song tunes", ""), ("改我說過的話", "song back page", "")], hum)
        elif step == "plan":
            self.say("段落排好了。可以先改，也可以直接寫。")
            self._plan()

    def _plan(self) -> None:
        song = self.session.song
        if song is None:
            return
        state = self.session.recipe["ui"]["song"]
        fixed = {i for i, s in enumerate(song.sections) if s.relation == "theme"} | {int(k) - 1 for k in state.get("lines") or {}}
        self._show_cards([PlanCard(song, self._theme, self._quick, any(state["versions"].values()), fixed, bool(state.get("flow")))])

    def _ideas(self, ideas: list[dict[str, Any]]) -> None:
        for old in self._cards:  # 編號已經換成新的三個
            old.setEnabled(False)
        self._cards = []
        for k, d in enumerate(ideas, 1):
            card = QFrame()
            card.setObjectName("IdeaCard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(14, 12, 8, 6)
            lay.setSpacing(4)
            lay.addWidget(self._label(d["title"], "IdeaTitle"))
            lay.addWidget(self._label(f"{d['image']}\n{d['arc']}", "IdeaText"))
            pick = QPushButton("寫這一首")
            pick.setProperty("role", "ton")
            pick.clicked.connect(lambda _c=False, n=k, t=d["title"]: self._pick(n, t))
            lay.addWidget(pick, 0, Qt.AlignmentFlag.AlignRight)
            self._cards.append(card)
            self._add(card)

    def _pick(self, n: int, title: str) -> None:
        if not self.send_btn.isEnabled():
            return
        self.me(f"寫「{title}」")
        self.command_requested.emit("\n".join([f"song pick {n}", "song write", "balance", "run"]))

    def _offer(self, items: list[tuple[str, str, str]], more: QPushButton | None = None,
               less: list[tuple[str, str, str]] | None = None) -> None:
        """（按鈕文字, 指令, 樣式）。只有最後一組按得到，因為「復原」只對最近一次有意義。"""
        if self._actions is not None:
            self._actions.hide()  # 回答過的按鈕不用留著
        row = QWidget()
        rows = QVBoxLayout(row)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        for some in filter(None, (items, less)):  # less：少用到的，放在第二排
            lay = QHBoxLayout()
            lay.setSpacing(4 if some is less else 0)
            for text, script, role in some:
                b = QPushButton(text)
                if role:
                    b.setProperty("role", role)
                b.clicked.connect(lambda _c=False, t=text, s=script: (self.me(t), self._plan() if s == PLAN else self.command_requested.emit(s)))
                lay.addWidget(b)
            if more is not None and some is items:
                lay.addWidget(more)
            lay.addStretch(1)
            rows.addLayout(lay)
        self._actions = row
        self._add(row)

    # ── 主視窗回報 ─────────────────────────────────────────────────────
    def show_results(self, results: list[Any], undo_steps: int = 0) -> None:
        """把一批指令的結果講給使用者聽。undo_steps 是這一批總共能復原幾步。"""
        flat = [x for r in results for x in (r, *((r.data or {}).get("then") or []))]
        ran = next(((r.data or {}).get("steps") for r in flat if (r.data or {}).get("steps")), None)
        ideas = next(((r.data or {}).get("ideas") for r in reversed(flat) if (r.data or {}).get("ideas")), None)
        end = next((k for k, r in enumerate(flat) if r.ok and (r.data or {}).get("sections")), len(flat))  # 已經寫成歌了，前面走到哪一步就不用再擺出來
        moved = next((r for r in reversed(flat) if r.ok and "flow" in (r.data or {})), None) if end == len(flat) else None
        if moved is None and any(r.ok and (r.op == "load" or (r.data or {}).get("recipe_path")) for r in flat):
            self._wait_for("")  # 打開了別的歌
        for r in flat:
            d = r.data or {}
            if r.ok and ("flow" in d or (moved is not None and r.op == "ai")):
                continue
            if not r.ok:
                self.say(r.message, "error")
            elif r.op == "ai" or "steps" in d:
                self.say(d.get("say") or ("" if d.get("then") else "好了。"))
            elif r.op == "run" and any((x.data or {}).get("sections") for x in flat):
                bad = d.get("sound_problems")
                self.say("聲音要注意：" + "；".join(bad) if bad else "聲音量過了，沒有問題。", "quiet")
            elif "want" in d or "bars" in d:  # 選項與旋律的小修正，畫面上已經看得到
                continue
            elif r.op not in ("run", "load", "export") and (r.op != "save" or d.get("saved_as")) and ideas is None:
                self.say(self._plain(r), "quiet")
        if moved is not None:
            self._flow(moved.data, moved.message)
            return
        if ideas:
            self.say("我想到三個方向，你選一個，我就開始寫。")
            self._ideas(ideas)
            return
        if ran:
            self._commands(ran)
        written = next((d["sections"] for d in ((r.data or {}) for r in reversed(flat)) if d.get("sections")), None)
        taken = next((d["section"] for d in ((r.data or {}) for r in reversed(flat)) if d.get("take")), None)
        only = written[0]["section"] if written and len(written) == 1 else taken
        kept = any((r.data or {}).get("liked") for r in flat)  # 已經說過「就用這個」，不要再問一次
        items: list[tuple[str, str, str]] = []
        if (written or taken) and self.session.unwritten():  # 還沒寫完：最要緊的就是接著寫
            items.append(REST)
        if only is not None:
            ids = self.session.versions(only)
            chosen = self.session.chosen_version(only)
            if len(ids) > 1 and chosen in ids:
                if not items and not kept:
                    items.append(("就用這個", f"song take {only} {ids.index(chosen) + 1}", "ton"))
                items.append(("換一個版本", f"song take {only}\nrun", ""))
            items.append(("再寫一版", f"song write {only}\nrun", ""))
        elif written and not items:
            items.append(("整首再寫一版", "song write\nrun", ""))
            items.append((PLAN, PLAN, ""))
        retouched = next((d["redo"] for d in ((r.data or {}) for r in reversed(flat)) if d.get("redo")), None)
        if retouched and retouched["versions"] > 1:
            items.append(("換一個版本", "song swap\nrun", ""))
        if undo_steps > 0 and (items or ran):
            items.append(("復原", "\n".join(["undo"] * undo_steps + (["run"] if self.session.has_stems else [])), ""))
        if items:
            self._offer(items)

    def show_error(self, text: str) -> None:
        self.say(text, "error")
        if self.session.unwritten():  # 寫到一半停下來，給一個接著做的按鈕
            self._offer([REST])

    def exported(self, text: str, folder: str) -> None:
        """輸出好了：說出完整的位置，並且給一個按鈕直接打開。"""
        self.say(text)
        b = QPushButton("打開資料夾")
        b.setObjectName("OpenFolderBtn")
        b.setProperty("role", "ton")
        b.clicked.connect(lambda: self.folder_requested.emit(folder))
        self._add(b, Qt.AlignmentFlag.AlignLeft)
        if self.session.song is not None and not self._warned:
            self._warned = True
            self.say("要公開之前，請自己先聽一遍，確認沒有和別人的歌太像。音樂模型偶爾會寫出像它學過的旋律。", "quiet")

    def set_busy(self, busy: bool) -> None:
        self.send_btn.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.cancel_btn.setEnabled(busy)
        self.options.setEnabled(not busy)
        self.tune_btn.setEnabled(not busy)
        if busy:
            self._doing, self._since = "正在準備", time.monotonic()
            self._clock.start()
            self._tick()
            self.progress_bar.setRange(0, 0)
        else:
            self._clock.stop()
        if self._actions is not None:
            self._actions.setEnabled(not busy)
        for c in self._cards:
            c.setEnabled(not busy)

    def show_progress(self, cur: int, total: int, text: str) -> None:
        self._doing = STAGES.get(text[:4], text)
        self._tick()
        self.progress_bar.setRange(0, total)  # total 是 0：來回跑，表示還說不出做到幾成
        self.progress_bar.setValue(min(cur, total))
