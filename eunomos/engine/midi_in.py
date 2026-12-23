"""MIDI 鍵盤輸入：Windows 直接用系統的 winmm（不需另外安裝套件）；其他平台用 mido 後端（有裝才可用）。"""

from __future__ import annotations

import sys
import time
from typing import Any, Callable

# 事件：(perf_counter 秒, 狀態位元組, data1, data2)
Event = tuple[float, int, int, int]

if sys.platform.startswith("win"):
    import ctypes
    from ctypes import wintypes

    _mm = ctypes.WinDLL("winmm")
    _CB = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, wintypes.UINT, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t)
    _MIM_DATA, _CALLBACK_FUNCTION = 0x3C3, 0x30000

    class _Caps(ctypes.Structure):
        _fields_ = [("wMid", wintypes.WORD), ("wPid", wintypes.WORD), ("vDriverVersion", wintypes.UINT),
                    ("szPname", wintypes.WCHAR * 32), ("dwSupport", wintypes.DWORD)]

    _mm.midiInOpen.argtypes = [ctypes.POINTER(ctypes.c_void_p), wintypes.UINT, _CB, ctypes.c_size_t, wintypes.DWORD]
    _mm.midiInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(_Caps), wintypes.UINT]
    for _f in ("midiInStart", "midiInStop", "midiInReset", "midiInClose"):
        getattr(_mm, _f).argtypes = [ctypes.c_void_p]

    def input_names() -> list[str]:
        out = []
        for i in range(_mm.midiInGetNumDevs()):
            c = _Caps()
            out.append(c.szPname if _mm.midiInGetDevCapsW(i, ctypes.byref(c), ctypes.sizeof(c)) == 0 else f"MIDI {i + 1}")
        return out

    class MidiInput:
        """打開後在系統的 MIDI 執行緒呼叫 cb(event)；cb 只能做很輕的事（例如放進 deque）。"""

        def __init__(self, index: int, cb: Callable[[Event], None]) -> None:
            def _on(_h: Any, msg: int, _inst: int, p1: int, _p2: int) -> None:
                if msg == _MIM_DATA:
                    cb((time.perf_counter(), p1 & 0xFF, (p1 >> 8) & 0x7F, (p1 >> 16) & 0x7F))

            self._cb = _CB(_on)  # 必須保留參照，否則回呼會被回收
            self._h = ctypes.c_void_p()
            rc = _mm.midiInOpen(ctypes.byref(self._h), index, self._cb, 0, _CALLBACK_FUNCTION)
            if rc != 0:
                raise OSError(f"無法打開 MIDI 輸入（winmm 錯誤 {rc}；可能被其他程式占用）")
            _mm.midiInStart(self._h)

        def close(self) -> None:
            if self._h:
                _mm.midiInStop(self._h)
                _mm.midiInReset(self._h)
                _mm.midiInClose(self._h)
                self._h = ctypes.c_void_p()
else:
    def input_names() -> list[str]:
        import mido

        try:
            return list(mido.get_input_names())
        except Exception:
            return []

    class MidiInput:  # type: ignore[no-redef]
        def __init__(self, index: int, cb: Callable[[Event], None]) -> None:
            import mido

            def _on(m: Any) -> None:
                b = m.bytes()
                if len(b) == 3:
                    cb((time.perf_counter(), b[0], b[1], b[2]))

            self._port = mido.open_input(input_names()[index], callback=_on)

        def close(self) -> None:
            self._port.close()


def pair_notes(events: list[Event], t_end: float) -> list[tuple[float, float, int, int]]:
    """note on／off 事件配成 [(起點, 長度, 音高, 力度)]（秒，與事件同一時間軸）；延音踏板（CC64）踩著時音延長到放開；沒放開的音收到 t_end。"""
    on: dict[int, tuple[float, int]] = {}
    held: set[int] = set()  # 鍵已放開、靠踏板撐著
    pedal = False
    out: list[tuple[float, float, int, int]] = []

    def close(p: int, t: float) -> None:
        t0, v0 = on.pop(p)
        held.discard(p)
        out.append((t0, max(t - t0, 0.01), p, v0))

    for t, st, p, v in events:
        kind = st & 0xF0
        if kind == 0x90 and v > 0:
            if p in on:
                close(p, t)
            on[p] = (t, v)
        elif kind in (0x80, 0x90) and p in on:
            if pedal:
                held.add(p)
            else:
                close(p, t)
        elif kind == 0xB0 and p == 64:
            pedal = v >= 64
            if not pedal:
                for q in list(held):
                    close(q, t)
    for p in list(on):
        close(p, t_end)
    return sorted(out)
