"""產生介面的素材：水彩紙底圖與新擬態的九宮格。

用法：python make_skin.py <紙紋資料夾> <輸出資料夾>
九宮格以兩倍大小繪製，QSS 用 border-image 縮回去，任何縮放比例都清楚。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

S = 8  # 先畫八倍再縮成兩倍，邊緣才平滑
PAD, CORE = 6, 24  # 陰影留白、九宮格中間的大小（邏輯像素）
COLORS = {
    "light": {"bg": "#FAF6EF", "side": "#F3ECE1", "desk": "#F0E8DC", "chip": "#FDFAF5", "well": "#EFE6D9", "key": "#9A575C", "ton": "#DCC6A8"},
    "dark": {"bg": "#1F1F21", "side": "#19191B", "desk": "#141416", "chip": "#3A3A3E", "well": "#19191B", "key": "#A05E63", "ton": "#46464B"},
}
# (位移, 模糊, 顏色, 不透明度)
LIGHT, SHADE = (255, 255, 255), (110, 80, 50)
UP = {"light": [(-2, 4, LIGHT, 0.95), (2, 5, SHADE, 0.26)], "dark": [(-2, 4, LIGHT, 0.055), (2, 5, (0, 0, 0), 0.62)]}
LIFT = {"light": [(-2, 5, LIGHT, 1.0), (2.5, 6, SHADE, 0.36)], "dark": [(-2, 5, LIGHT, 0.08), (2.5, 6, (0, 0, 0), 0.75)]}
IN = {"light": [(2, 4, SHADE, 0.28), (-1, 3, LIGHT, 0.85)], "dark": [(2, 5, (0, 0, 0), 0.62), (-1, 3, LIGHT, 0.045)]}


def rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def paper(folder: Path, kind: str, mode: str, color: str) -> Image.Image:
    dark = "-dk" if mode == "dark" else ""
    hi = Image.open(folder / f"wc-{kind}{dark}-hi.webp").convert("RGB").resize((1024, 1024), Image.LANCZOS)
    lo = Image.open(folder / f"wc-{kind}-lo.webp").convert("RGB").resize((1024, 1024), Image.LANCZOS)
    base = Image.new("RGB", hi.size, rgb(color))
    return ImageChops.screen(ImageChops.multiply(base, lo), hi)


def shape(size: tuple[int, int], radius: float) -> Image.Image:
    m = Image.new("L", (size[0] * S, size[1] * S), 0)
    p = PAD * S
    ImageDraw.Draw(m).rounded_rectangle((p, p, (size[0] - PAD) * S - 1, (size[1] - PAD) * S - 1), radius * S, fill=255)
    return m


def over(img: np.ndarray, color: tuple[int, int, int], alpha: np.ndarray) -> np.ndarray:
    """預乘 alpha 疊圖。"""
    a = alpha[..., None]
    src = np.concatenate([np.broadcast_to(np.array(color, np.float32) / 255, (*alpha.shape, 3)) * a, a], axis=-1)
    return src + img * (1 - a)


def slice9(name: str, mode: str, radius: float, fill: str | None, outer: list, inner: list, out: Path,
           w: int = CORE, h: int | None = None, line: str | None = None) -> None:
    """w、h：陰影以外的大小；line：中間那一道色線（推桿）。"""
    size = (w + PAD * 2, (h or w) + PAD * 2)
    m = shape(size, radius)
    body = np.asarray(m, np.float32) / 255
    img = np.zeros((*body.shape, 4), np.float32)
    for off, blur, color, op in outer:
        sh = ImageChops.offset(m, round(off * S), round(off * S)).filter(ImageFilter.GaussianBlur(blur * S / 2))
        img = over(img, color, np.asarray(sh, np.float32) / 255 * op * (1 - body))
    if fill:
        img = over(img, rgb(fill), body)
    for off, blur, color, op in inner:
        hole = ImageChops.offset(ImageChops.invert(m), round(off * S), round(off * S)).filter(ImageFilter.GaussianBlur(blur * S / 2))
        img = over(img, color, np.asarray(hole, np.float32) / 255 * op * body)
    if line:
        cx, cy = size[0] * S / 2, size[1] * S / 2
        bar = Image.new("L", m.size, 0)
        ImageDraw.Draw(bar).rounded_rectangle((cx - 8 * S, cy - S, cx + 8 * S - 1, cy + S - 1), S, fill=255)
        img = over(img, rgb(line), np.asarray(bar, np.float32) / 255)
    a = img[..., 3:]
    flat = np.concatenate([np.divide(img[..., :3], a, out=np.zeros_like(img[..., :3]), where=a > 1e-4), a], axis=-1)
    Image.fromarray((flat * 255 + 0.5).astype(np.uint8), "RGBA").resize((size[0] * 2, size[1] * 2), Image.LANCZOS).save(out / f"{name}_{mode}.png")


def main(textures: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for mode, c in COLORS.items():
        for name, kind in (("bg", "paper"), ("side", "paper"), ("desk", "desk")):
            paper(textures, kind, mode, c[name]).save(out / f"paper_{name}_{mode}.jpg", quality=93, subsampling=0)
        up, lift, inn = UP[mode], LIFT[mode], IN[mode]
        slice9("up", mode, 6, None, up, [], out)
        slice9("up_hover", mode, 6, c["chip"], lift, [], out)
        slice9("down", mode, 6, None, [], inn, out)
        slice9("on", mode, 6, c["ton"], up, [], out)
        slice9("chip", mode, 5, c["chip"], up, [], out)
        slice9("well", mode, 9, c["well"] if mode == "light" else None, [], inn, out)
        slice9("key", mode, 17, c["key"], lift, [], out, 36)
        slice9("round", mode, 21, c["key"], lift, [], out, 42)
        slice9("dot", mode, 8, c["chip"], up, [], out, 16)
        slice9("fader", mode, 5, c["chip"], up, [], out, 28, 15, c["key"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
