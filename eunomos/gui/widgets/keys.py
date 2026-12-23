"""彈得出聲音的琴鍵：滑鼠、電腦鍵盤、MIDI 鍵盤都可以。

`Piano` 是一般的黑白鍵；`Pads` 只放這個調裡的音，怎麼按都不會錯。聲音用內附的音源先算好，按下去就響。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget
from scipy.signal import resample_poly

from eunomos.ai.instruments import INSTRUMENTS
from eunomos.ai.score import Note
from eunomos.assets.config import get_soundfont, get_tool
from eunomos.engine.midi_edit import pitch_name
from eunomos.engine.midi_in import MidiInput, input_names
from eunomos.engine.recorder import LiveVoices, _wasapi
from eunomos.engine.soundfont import SoundFontError, render_soundfont
from eunomos.gui.theme import ThemeManager

SR = 48000
LOW, HIGH = 36, 96  # 先算好的音
HOLD_S = 2.2
PIANO_KEYS = "ZSXDCVGBHNJM", "Q2W3ER5T6Y7U"  # 兩排＝兩個八度
PAD_KEYS = "ASDFGHJKL;"


def _render(notes: list[tuple[float, float, int, int]], key: str, seconds: float) -> np.ndarray:
    return render_soundfont(notes, INSTRUMENTS[key].program, seconds, SR, get_tool("fluidsynth") or Path("fluidsynth"), get_soundfont())


class KeySound(QObject):
    """試彈與試聽的聲音，有自己的輸出，不動正在編輯的歌。"""

    failed = Signal(str)
    started = Signal(object)  # 開始播 phrase 時，帶著呼叫的人給的標記

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._voices: LiveVoices | None = None
        self._stream: Any = None
        self._clip: np.ndarray | None = None
        self._at = 0
        self._ticket = 0
        self._loading = False
        self._broken = False
        self._tag: Any = "piano"  # 現在是什麼的聲音

    # ── 輸出 ──
    def _open(self) -> None:
        if self._stream is not None or self._broken:
            return
        try:
            import sounddevice as sd

            kw: dict[str, Any] = {"samplerate": SR, "channels": 2, "dtype": "float32", "callback": self._fill}
            try:
                device, extra = _wasapi(sd, "output", None)  # 按下去到聽見要夠短，才彈得準
                self._stream = sd.OutputStream(device=device, extra_settings=extra, latency=0.02, **kw)
            except Exception:  # 裝置不支援低延遲就用系統預設
                self._stream = sd.OutputStream(latency="low", **kw)
            self._stream.start()
        except Exception as exc:  # 沒有喇叭，或被別的程式占用
            self._broken = True
            self.failed.emit(f"播不出聲音：{exc}")

    def _fill(self, out: np.ndarray, frames: int, _t: Any, _s: Any) -> None:
        x = np.zeros((2, frames), dtype=np.float32)
        voices, clip = self._voices, self._clip
        if voices is not None:
            voices.mix(x)
        if clip is not None:
            seg = clip[:, self._at: self._at + frames]
            x[:, : seg.shape[1]] += seg
            self._at += frames
            if self._at >= clip.shape[1]:
                self._clip = None
        out[:] = np.tanh(x.T)

    def warm(self) -> None:
        """在背景把鋼琴的每個音算好。"""
        if self._voices is not None or self._loading:
            return
        self._loading = True

        def work() -> None:
            try:
                pitches = range(LOW, HIGH + 1)
                x = _render([(i * HOLD_S, i * HOLD_S + HOLD_S - 0.25, p, 100) for i, p in enumerate(pitches)], "piano", len(pitches) * HOLD_S)
                x *= 0.5 / max(1e-3, float(np.abs(x).max()))
                n = int(HOLD_S * SR)
                self._voices = LiveVoices({p: x[:, i * n: (i + 1) * n] for i, p in enumerate(pitches)}, SR)
            except (SoundFontError, OSError) as exc:
                self.failed.emit(str(exc))
            finally:
                self._loading = False

        threading.Thread(target=work, daemon=True).start()

    def use(self, tag: Any, make: Callable[[], tuple[dict[int, np.ndarray], bool]] | None = None) -> None:
        """換一種樂器。make 在背景準備每個音高的聲音，回傳（音高→聲音, 是不是單發）；沒給就用鋼琴。"""
        if tag == self._tag and (self._voices is not None or self._loading):
            return
        self._tag, self._voices = tag, None
        if make is None:
            self._loading = False
            self.warm()
            return
        self._loading = True

        def work() -> None:
            voices = None
            try:
                bank, oneshot = make()
                top = max((float(np.abs(x).max()) for x in bank.values()), default=0.0)
                voices = LiveVoices(bank, SR, oneshot, 0.5 / max(1e-3, top))
            except Exception as exc:  # 沒有聲音也照樣可以編輯
                self.failed.emit(str(exc))
            if tag == self._tag:
                self._voices, self._loading = voices, False

        threading.Thread(target=work, daemon=True).start()

    # ── 彈 ──
    def on(self, pitch: int, vel: int = 96) -> None:
        self.warm()
        self._open()
        if self._voices is not None:
            self._voices.note((0.0, 0x90, pitch, vel))

    def off(self, pitch: int) -> None:
        if self._voices is not None:
            self._voices.note((0.0, 0x80, pitch, 0))

    # ── 播一段 ──
    def phrase(self, notes: list[Note], bpm: float, key: str = "piano", tag: Any = None) -> None:
        """在背景算好就播；連按時只播最後一次按的。"""
        self.stop()
        if not notes:
            return
        self._ticket += 1
        ticket, beat = self._ticket, 60 / bpm
        rows = [(n.start * beat, n.end * beat, n.pitch, 92) for n in notes]

        def work() -> None:
            try:
                x = _render(rows, key, max(r[1] for r in rows) + 1.2)
            except (SoundFontError, OSError) as exc:
                self.failed.emit(str(exc))
                return
            if ticket == self._ticket:
                self._at, self._clip = 0, x * (0.5 / max(0.02, float(np.abs(x).max())))
                self.started.emit(tag)

        self._open()
        threading.Thread(target=work, daemon=True).start()

    def file(self, path: str) -> None:
        """播一個現成的聲音檔。"""
        self.stop()
        try:
            x, sr = sf.read(path, dtype="float32", always_2d=True)
        except (OSError, sf.LibsndfileError) as exc:
            self.failed.emit(f"播不出這個檔：{exc}")
            return
        x = x.T if x.shape[1] == 2 else np.repeat(x[:, :1], 2, axis=1).T
        if sr != SR:
            x = resample_poly(x, SR, sr, axis=1).astype(np.float32)
        self._open()
        self._at, self._clip = 0, x

    @property
    def playing(self) -> bool:
        return self._clip is not None and not self._broken

    def stop(self) -> None:
        self._ticket += 1
        self._clip = None

    def close(self) -> None:
        self.stop()
        s, self._stream = self._stream, None
        if s is not None:
            s.stop()
            s.close()


class Keys(QWidget):
    """琴鍵的共同部分。按下與放開都帶著時間，之後才整理得出節奏。"""

    pressed = Signal(int, float)
    released = Signal(int, float)
    _midi = Signal(object)

    def __init__(self, theme: ThemeManager | None = None, sound: KeySound | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme, self.sound = theme, sound
        self.down: set[int] = set()
        self._mouse: int | None = None
        self._held: dict[int, int] = {}  # 電腦按鍵 → 音高，換八度時才放得掉
        self._port: Any = None
        self._port_name = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._midi.connect(self._heard)

    def _c(self, key: str, fallback: str = "#8e8174") -> QColor:
        return self._theme.color(key, fallback) if self._theme is not None else QColor(fallback)

    # 子類別提供
    def pitch_at(self, pos: QPointF) -> int | None:
        raise NotImplementedError

    def pitch_of(self, letter: str) -> int | None:
        raise NotImplementedError

    def nearest(self, pitch: int) -> int:
        return pitch

    # ── 按 ──
    def press(self, pitch: int, vel: int = 96, when: float | None = None) -> None:
        if pitch in self.down:
            return
        self.down.add(pitch)
        if self.sound is not None:
            self.sound.on(pitch, vel)
        self.pressed.emit(pitch, when or time.perf_counter())
        self.update()

    def release(self, pitch: int, when: float | None = None) -> None:
        if pitch not in self.down:
            return
        self.down.discard(pitch)
        if self.sound is not None:
            self.sound.off(pitch)
        self.released.emit(pitch, when or time.perf_counter())
        self.update()

    def release_all(self) -> None:
        for p in list(self.down):
            self.release(p)
        self._held.clear()
        self._mouse = None

    def mousePressEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        self.setFocus()
        p = self.pitch_at(e.position())
        if e.button() == Qt.MouseButton.LeftButton and p is not None:
            self._mouse = p
            self.press(p)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # type: ignore[override]
        if self._mouse is None:
            return
        p = self.pitch_at(e.position())
        if p is not None and p != self._mouse:  # 按著滑過去，像在琴上滑音
            self.release(self._mouse)
            self._mouse = p
            self.press(p)

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:  # type: ignore[override]
        if self._mouse is not None:
            self.release(self._mouse)
            self._mouse = None

    def keyPressEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        if e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier) or not 32 < e.key() < 127:
            super().keyPressEvent(e)
            return
        p = self.pitch_of(chr(e.key()))
        if p is None:
            super().keyPressEvent(e)
        elif not e.isAutoRepeat():
            self._held[e.key()] = p
            self.press(p)

    def keyReleaseEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        if e.key() in self._held:
            if not e.isAutoRepeat():
                self.release(self._held.pop(e.key()))
        else:
            super().keyReleaseEvent(e)

    def focusOutEvent(self, e: Any) -> None:  # type: ignore[override]
        self.release_all()  # 按著切到別的視窗時，不會有音停不下來
        super().focusOutEvent(e)

    # ── MIDI 鍵盤 ──
    def open_midi(self) -> str:
        """接上第一台 MIDI 鍵盤，回傳它的名稱；沒有接就是空字串。"""
        if self._port is not None:
            return self._port_name
        try:
            names = input_names()
            if names:
                self._port, self._port_name = MidiInput(0, self._midi.emit), names[0]
                return names[0]
        except OSError:  # 被別的程式占用
            pass
        return ""

    def close_midi(self) -> None:
        port, self._port = self._port, None
        if port is not None:
            port.close()

    def _heard(self, ev: Any) -> None:
        t, status, pitch, vel = ev
        kind = status & 0xF0
        if kind == 0x90 and vel:
            self.press(self.nearest(pitch), vel, t)
        elif kind in (0x80, 0x90):
            self.release(self.nearest(pitch), t)


class Piano(Keys):
    WHITE = (0, 2, 4, 5, 7, 9, 11)

    def __init__(self, theme: ThemeManager | None = None, sound: KeySound | None = None, parent: QWidget | None = None) -> None:
        super().__init__(theme, sound, parent)
        self.low = 60
        self.setFixedHeight(112)
        self.setAccessibleName("琴鍵：用滑鼠按，或用鍵盤的 Z 到 M、Q 到 U")

    def shift(self, octaves: int) -> None:
        self.release_all()
        self.low = min(HIGH - 24, max(LOW, self.low + 12 * octaves))
        self.update()

    def _whites(self) -> list[int]:
        return [p for p in range(self.low, self.low + 25) if p % 12 in self.WHITE]

    def _rects(self) -> list[tuple[int, QRectF, bool]]:
        """白鍵在前、黑鍵在後，跟畫的順序一樣。"""
        whites, h = self._whites(), self.height() - 4
        w = (self.width() - 4) / len(whites)
        at = {p: 2 + i * w for i, p in enumerate(whites)}
        out = [(p, QRectF(x, 2, w - 2, h), False) for p, x in at.items()]
        out += [(p + 1, QRectF(at[p] + w * 0.68, 2, w * 0.62, h * 0.58), True) for p in whites[:-1] if p + 1 not in at]
        return out

    def pitch_at(self, pos: QPointF) -> int | None:
        return next((p for p, r, _ in reversed(self._rects()) if r.contains(pos)), None)

    def _letters(self) -> dict[str, int]:
        return {ch: self.low + 12 * k + i for k, row in enumerate(PIANO_KEYS) for i, ch in enumerate(row)}

    def pitch_of(self, letter: str) -> int | None:
        if letter in "-=":
            self.shift(1 if letter == "=" else -1)
            return None
        return self._letters().get(letter)

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        names = {v: k for k, v in self._letters().items()}
        if self._theme is not None:
            p.setFont(self._theme.font("mono", 10))
        for pitch, r, black in self._rects():
            on = pitch in self.down
            p.setPen(QPen(self._c("piano_key_border", "#cfbfab"), 1))
            p.setBrush(self._c("key") if on else self._c("piano_black_key", "#5c5048") if black else self._c("piano_white_key", "#fdfaf5"))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(self._c("on_key") if on else self._c("piano_white_key", "#fdfaf5") if black else self._c("muted"))
            foot = r.adjusted(0, 0, 0, -5)
            if pitch in names:
                p.drawText(foot, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, names[pitch])
            if pitch % 12 == 0:
                p.drawText(foot.adjusted(0, 0, 0, -15), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, pitch_name(pitch))
        if self.hasFocus():
            p.setPen(QPen(self._c("key"), 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)
        p.end()


class Pads(Keys):
    """十個音，由低到高，全部都在選好的調裡。越高的音越高。"""

    def __init__(self, theme: ThemeManager | None = None, sound: KeySound | None = None, parent: QWidget | None = None) -> None:
        super().__init__(theme, sound, parent)
        self.pitches: list[int] = []
        self.setMinimumHeight(170)
        self.setAccessibleName("琴鍵：用滑鼠按，或用鍵盤的 A 到 L")

    def set_scale(self, pitches: list[int]) -> None:
        self.release_all()
        self.pitches = pitches[: len(PAD_KEYS)]
        self.update()

    def _rect(self, i: int) -> QRectF:
        n, h = max(1, len(self.pitches)), self.height()
        w = self.width() / n
        top = (1 - i / max(1, n - 1)) * h * 0.42 + 4
        return QRectF(i * w + 4, top, w - 8, h - top - 4)

    def pitch_at(self, pos: QPointF) -> int | None:
        i = int(pos.x() / max(1.0, self.width() / max(1, len(self.pitches))))
        return self.pitches[i] if 0 <= i < len(self.pitches) else None

    def pitch_of(self, letter: str) -> int | None:
        i = PAD_KEYS.find(letter)
        return self.pitches[i] if 0 <= i < len(self.pitches) else None

    def nearest(self, pitch: int) -> int:
        return min(self.pitches, key=lambda p: abs(p - pitch)) if self.pitches else pitch

    def paintEvent(self, _e: Any) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._theme is not None:
            p.setFont(self._theme.font("mono", 11))
        for i, pitch in enumerate(self.pitches):
            r, on = self._rect(i), pitch in self.down
            p.setPen(QPen(self._c("rule2"), 1))
            p.setBrush(self._c("key") if on else self._c("chip", "#fdfaf5"))
            p.drawRoundedRect(r, 8, 8)
            p.setPen(self._c("on_key") if on else self._c("muted"))
            p.drawText(r.adjusted(0, 0, 0, -8), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, PAD_KEYS[i])
        p.end()


def key_text(pitch: int | None, length: float) -> str:
    """一個音在指令裡的寫法。"""
    return f"{pitch_name(pitch) if pitch is not None else '-'}:{length:g}"
