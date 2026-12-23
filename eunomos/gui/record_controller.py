"""U6 錄音流程（介面層）：備錄軌 → 開輸入與播放 → 停止後寫檔並執行對應指令。不含任何畫面。"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from eunomos.console.record_commands import rec_settings
from eunomos.engine.metronome import render_clicks
from eunomos.engine.midi_in import MidiInput, input_names
from eunomos.engine.recorder import AudioInput, LiveVoices, Recorder

ROOM_S = 300.0  # 節拍器在專案結尾之後多準備幾秒，讓錄音可以超出目前長度


class RecordController:
    def __init__(self, session: Any, engine: Any, run_script: Callable[[str], Any], log: Callable[[str], None],
                 audio_input: Callable[..., Any] = AudioInput, midi_input: Callable[..., Any] = MidiInput) -> None:
        self.session, self.engine, self._run, self._log = session, engine, run_script, log
        self._audio_input, self._midi_input = audio_input, midi_input
        self.recorder: Recorder | None = None
        self.track: str | None = None
        self._in: Any = None
        self._midi: Any = None
        self._kind = ""

    @property
    def active(self) -> bool:
        return self.recorder is not None

    @property
    def input_peak_db(self) -> float:
        return -120.0 if self.recorder is None else float(20.0 * np.log10(self.recorder.peak + 1e-6))

    # ───────────── 試彈（MIDI 鍵盤即時發聲） ─────────────
    def set_live(self, track: str | None, bank: dict[int, np.ndarray] | None = None, oneshot: bool = False) -> None:
        """track＝None 關閉。bank 由 `session.live_bank(track)` 在背景準備好再傳進來。"""
        if self._midi is not None and not self.active:
            self._midi.close()
            self._midi = None
        if track is None:
            self.engine.set_live(None)
            return
        self.engine.set_live(LiveVoices(bank or {}, self.engine.sample_rate, oneshot))
        self._open_midi()

    def _open_midi(self) -> None:
        if self._midi is not None:
            return
        names, want = input_names(), rec_settings()["midi"]
        if not names and self._midi_input is MidiInput:
            raise OSError("找不到 MIDI 鍵盤")
        port = names.index(want) if want in names else 0  # 選過的鍵盤沒接上，就用第一個
        self._midi = self._midi_input(port, self._on_midi)

    def _on_midi(self, ev: Any) -> None:
        live, rec = self.engine.live, self.recorder
        if live is not None:
            live.note(ev)
        if rec is not None and self._kind == "midi":
            rec.on_midi(ev)

    # ───────────── 錄音 ─────────────
    def start(self) -> None:
        if self.active:
            return
        arm = self.session.rec_state["arm"]
        tr = next((t for t in (self.session.recipe or {}).get("tracks", []) if t["id"] == arm), None)
        if tr is None:
            raise ValueError("先選一軌備錄（rec arm <軌>）")
        eng, st = self.engine, rec_settings()
        eng.pause()
        if eng.n_samples <= 0:
            eng.sample_rate = int(self.session.recipe["project"]["sample_rate"])
        self._kind = "audio" if tr.get("kind") == "audio" else "midi"
        self.track = tr["id"]
        ui = self.session.recipe.get("ui") or {}
        model = self.session.edit_model
        if model is not None and (ui.get("metronome") or ui.get("countin")):
            n = max(eng.n_samples, eng.playhead) + int(ROOM_S * eng.sample_rate)
            eng.set_metronome(*render_clicks(model, eng.sample_rate, n), bool(ui.get("metronome")), int(ui.get("countin", 0)))
        rec = Recorder(eng.sample_rate, eng.playhead, eng.loop, st["offset_ms"])
        self.recorder = rec
        try:
            if self._kind == "audio":
                mon = eng.push_monitor if st["monitor"] else None

                def _cb(t: float, x: np.ndarray) -> None:
                    rec.on_in(t, x)
                    if mon is not None:
                        mon(x)

                self._in = self._audio_input(eng.sample_rate, _cb, st["input"])
            else:
                self._open_midi()
            eng.play(recorder=rec)
        except Exception:
            self._abort()
            raise

    def _abort(self) -> None:
        self.engine.end_record()
        if self._in is not None:
            self._in.close()
            self._in = None
        if self._midi is not None and self.engine.live is None:
            self._midi.close()
            self._midi = None
        self.recorder = None

    def stop(self) -> list[Any]:
        """停止並把錄到的內容放進專案；回傳指令結果。"""
        rec, track = self.recorder, self.track
        if rec is None or track is None:
            return []
        lost = 0
        self.engine.end_record()
        if self._in is not None:
            self._in.close()
            lost = getattr(self._in, "overflows", 0)
        self._abort()
        if lost:
            self._log(f"[WARN] 錄音時電腦太忙，有 {lost} 處可能掉音")
        if self._kind == "audio":
            try:
                cmds = self.session.finish_audio_recording(rec, track, rec_settings()["channels"])
            except Exception as exc:  # 對齊失敗也不能弄丟錄到的聲音
                raw = self.session.save_raw_recording(rec, track)
                raise RuntimeError(f"{exc}" + (f"；原始錄音已存成 {raw}" if raw else "")) from exc
        else:
            cmds = self.session.finish_midi_recording(rec, track)
        return self._run("\n".join(cmds)) or []
