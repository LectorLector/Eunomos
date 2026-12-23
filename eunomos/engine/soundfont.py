"""內附音源：用 FluidSynth（LGPL 2.1，獨立執行檔）播放 SoundFont，把一條軌的音符變成乾聲。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from eunomos.files import plain_path

SOUNDFONT_VERSION = "soundfont-v1"
DRUMS = 128
_TPB = 960  # 搭配 120 BPM，一秒 1920 tick


class SoundFontError(RuntimeError):
    """內附音源不見了，或播放失敗。"""


def render_soundfont(
    notes: list[tuple[float, float, int, int]], program: int, duration_s: float, sample_rate: int,
    fluidsynth: Path, soundfont: Path, cc: list[tuple[float, int | str, int]] | None = None,
) -> np.ndarray:
    """notes：（開始秒、結束秒、音高、力度）。cc：（秒、控制器編號或 "bend"、值）。回傳 (2, 樣本數)，不含殘響。"""
    n = int(round(duration_s * sample_rate))
    if not notes:
        return np.zeros((2, n), dtype=np.float32)
    for p, what in ((fluidsynth, "播放程式"), (soundfont, "音源檔")):
        if not Path(p).is_file():
            raise SoundFontError(f"找不到內附音源的{what}：{p}")
    ch = 9 if program == DRUMS else 0
    events: list[tuple[int, int, mido.Message]] = []
    for s, e, pitch, vel in notes:
        a = round(s * 2 * _TPB)
        events.append((a, 2, mido.Message("note_on", note=int(pitch), velocity=int(vel), channel=ch)))
        events.append((max(a + 1, round(e * 2 * _TPB)), 0, mido.Message("note_off", note=int(pitch), channel=ch)))
    for s, number, value in cc or []:
        msg = (mido.Message("pitchwheel", pitch=int(value), channel=ch) if number == "bend"
               else mido.Message("control_change", control=int(number), value=int(value), channel=ch))
        events.append((round(s * 2 * _TPB), 1, msg))
    events.sort(key=lambda x: (x[0], x[1]))
    track = mido.MidiTrack([mido.Message("program_change", program=0 if program == DRUMS else program, channel=ch)])
    now = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - now))
        now = tick
    track.append(mido.MetaMessage("end_of_track", time=max(0, round(duration_s * 2 * _TPB) - now)))
    mid = mido.MidiFile(ticks_per_beat=_TPB)
    mid.tracks.append(track)
    with tempfile.TemporaryDirectory(prefix="eunomos_") as tmp:
        src, dst = Path(tmp) / "in.mid", Path(tmp) / "out.wav"
        mid.save(str(src))
        cmd = [str(fluidsynth), "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.8", "-o", "synth.dynamic-sample-loading=1", "-r", str(sample_rate),
               "-O", "float", "-T", "wav", "-F", plain_path(tmp) + os.sep + dst.name, plain_path(soundfont), plain_path(src)]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
        r = subprocess.run(cmd, capture_output=True, creationflags=flags)
        if r.returncode or not dst.is_file():
            raise SoundFontError(f"內附音源播放失敗：{r.stderr.decode(errors='replace')[-300:]}")
        x, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    out = np.zeros((2, n), dtype=np.float32)
    m = min(n, len(x))
    out[:, :m] = x[:m, :2].T
    return out
