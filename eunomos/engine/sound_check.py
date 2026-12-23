"""做好的音檔量一量，聲音有沒有問題。只看量得出來的事，好不好聽不歸這裡管。"""

from __future__ import annotations

from typing import Any

QUIET, LOUD = -26.0, -11.0  # LUFS


def sound_problems(master: dict[str, Any], sections: dict[str, Any] | None, tracks: dict[str, dict[str, Any]]) -> list[str]:
    """回傳用一般人的話寫的問題；空的就是沒問題。"""
    out = []
    loudness = master["mix_LUFS_before"] + master.get("linear_gain_dB", 0.0)
    if loudness < QUIET:
        out.append(f"整首偏小聲（{loudness:.0f} LUFS）")
    elif loudness > LOUD:
        out.append(f"整首太大聲，會聽起來很擠（{loudness:.0f} LUFS）")
    if master.get("min_gain_dB", 0.0) < -8:
        out.append("峰值被壓得很重，聲音可能變扁")
    if silent := [t for t, v in tracks.items() if v["LUFS"] is None]:
        out.append(f"沒有聲音的軌：{'、'.join(silent)}")
    if buried := [t for t, v in tracks.items() if v["est_vs_rest_LU"] is not None and v["est_vs_rest_LU"] < -20]:
        out.append(f"幾乎聽不到的軌：{'、'.join(buried)}")
    if sections:
        top = max((s["RMS_dB"] for s in sections["sections"]), default=0.0)
        if faint := [s["段落"] for s in sections["sections"] if s["RMS_dB"] < top - 18]:
            out.append(f"比最大聲的地方小很多的段落：{'、'.join(faint)}")
        if sections["mono_loss_dB"] < -3:
            out.append("用手機單喇叭播會少掉不少聲音")
    return out
