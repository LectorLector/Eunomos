"""軌道外觀共用小工具：音源標籤、顯示名稱、九宮格素材。群組色請一律走 `ThemeManager.group_color()`。"""

from __future__ import annotations

from typing import Any

from eunomos.ai.instruments import INSTRUMENTS


def source_tag(track: dict[str, Any]) -> str:
    """軌道用的聲音：內附樂器寫名稱，其他寫種類。"""
    inst = str(track.get("instrument_type", "")).lower()
    if inst == "sound":
        found = INSTRUMENTS.get(str(track.get("sound") or ""))
        return found.name if found else "？"
    if inst == "sampler":
        return "取樣器"
    if inst == "synth":
        return "合成器"
    if "vst" in inst:
        return "VST3"
    if inst in ("audio", "audio_wav") or "wav" in inst:
        return "WAV"
    return inst.upper()[:4] if inst else "—"


GROUP_NAMES = {"piano": "鋼琴", "keys": "鍵盤", "strings": "弦樂", "brass": "銅管", "woodwind": "木管", "winds": "管樂",
               "percussion": "打擊", "drums": "鼓", "bass": "低音", "guitar": "吉他", "synth": "合成器", "choir": "人聲",
               "vocal": "人聲", "other": "其他"}


def track_color(theme: Any, key: str, own: str = "") -> Any:
    """使用者自己選的顏色優先，沒有就用群組色。"""
    from PySide6.QtGui import QColor

    return QColor(own) if own else theme.group_color(key)


def track_title(track: dict[str, Any]) -> str:
    """給人看的軌名：Eunomos 自己取的英文代號換成樂器的名字，使用者取的名字照用。"""
    inst = INSTRUMENTS.get(str(track.get("sound") or "")) if track.get("instrument_type") == "sound" else None
    tid = str(track["id"])
    return inst.name if inst is not None and tid == inst.key.title() else display_track_name(tid)


def group_source_text(track: dict[str, Any], max_group: int = 9) -> str:
    """「群組 · 音源」小字（混音台）。"""
    grp = str(track.get("group", "other"))
    if len(grp) > max_group:
        grp = grp[: max_group - 1] + "…"
    return f"{grp} · {source_tag(track)}"


def theme_metrics(theme: Any, px: int, weight: int = 400) -> Any:
    from PySide6.QtGui import QFont, QFontMetrics

    if theme is not None:
        return QFontMetrics(theme.font("ui", px, weight))
    f = QFont()
    f.setPixelSize(px)
    return QFontMetrics(f)


def draw_nine(p: Any, pm: Any, r: Any) -> None:
    """畫九宮格素材：圖是兩倍大小，四角 24 像素不縮放（畫面上 12 像素）。"""
    from PySide6.QtCore import QRectF

    w, h, c, s = pm.width(), pm.height(), 24.0, 12.0
    xs = ((0, c, r.left(), s), (c, w - 2 * c, r.left() + s, r.width() - 2 * s), (w - c, c, r.right() - s, s))
    ys = ((0, c, r.top(), s), (c, h - 2 * c, r.top() + s, r.height() - 2 * s), (h - c, c, r.bottom() - s, s))
    for sx, sw, dx, dw in xs:
        for sy, sh, dy, dh in ys:
            if dw > 0 and dh > 0:
                p.drawPixmap(QRectF(dx, dy, dw, dh), pm, QRectF(sx, sy, sw, sh))


def display_track_name(track_id: str) -> str:
    return str(track_id).replace("_", " ")


def mark_cells(root) -> None:
    """把 root 之下單純的 QWidget 容器標成 role=cell（QSS 讓它們透明，才不會蓋住父面板底色）。"""
    from PySide6.QtWidgets import QWidget

    for w in root.findChildren(QWidget):
        if type(w) is QWidget and not w.objectName().startswith("qt_"):
            w.setProperty("role", "cell")
