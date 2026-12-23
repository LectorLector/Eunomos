"""新軌道的預設內容。"""

from __future__ import annotations

from typing import Any

from eunomos.ai.instruments import INSTRUMENTS, Instrument
from eunomos.engine.midi_edit import EditError

BUILT_IN_SOUNDS = "musescore_general"
USER_AUDIO = "user_recorded_audio"


def new_track(tid: str, group: str, instrument_type: str, license_ref: str, **more: Any) -> dict[str, Any]:
    return {
        "id": tid, "source_tracks": [tid], "instrument_type": instrument_type, "license_ref": license_ref, "group": group,
        "use_cc1": False, **more,
        "mix": {"extra_db": 0.0, "wet": 0.0, "pan": 0.0, "pan_after_center": 0.0, "eq": [], "side_db": None},
    }


def find_sound(name: str) -> Instrument:
    """樂器代號或中文名稱 → 內附樂器。"""
    want = name.strip().lower()
    for inst in INSTRUMENTS.values():
        if want in (inst.key, inst.name.lower()):
            return inst
    raise EditError(f"沒有「{name}」這個樂器（可用：{'、'.join(INSTRUMENTS)}）")


def source_name(track: dict[str, Any]) -> str:
    """這一軌是什麼聲音，給語言模型看。"""
    kind = track["instrument_type"]
    inst = INSTRUMENTS.get(str(track.get("sound") or ""))
    return inst.name if inst else {"synth": "合成器", "sampler": "鼓", "audio": "錄音", "audio_wav": "錄音"}.get(kind, track["id"])
