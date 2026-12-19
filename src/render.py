"""Draw the current world state over the real province shapes (needs Pillow).

Colors: West blue, East red (paler where a side holds the other's territory),
black borders between controllers (= the front line), division counts as dots,
battles as yellow rings, VPs as white squares.
"""
from __future__ import annotations

import os
from array import array

from .mapdata import DEFAULT_MAP_DIR, read_definitions

_cache: dict = {}

SIDE_RGB = [((70, 110, 200), (150, 175, 230)), ((200, 70, 70), (235, 150, 150))]


def _province_index(w, map_dir: str):
    key = (id(w), map_dir)
    if key in _cache:
        return _cache[key]
    from PIL import Image
    _, color2id = read_definitions(map_dir)
    im = Image.open(os.path.join(map_dir, "provinces.bmp")).convert("RGBA")
    W, H = im.size
    xs = [c[0] for c in w.centroid]
    ys = [c[1] for c in w.centroid]
    pad = 20
    x0, y0 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x1, y1 = min(W, int(max(xs)) + pad), min(H, int(max(ys)) + pad)
    crop = im.crop((x0, y0, x1, y1))
    px = array("I", crop.tobytes())
    cw, ch = crop.size
    grid = array("i", [-1]) * (cw * ch)
    for k, v in enumerate(px):
        pid = color2id.get(v & 0xFFFFFF)
        if pid is not None:
            grid[k] = w.idx.get(pid, -1)
    _cache[key] = (grid, cw, ch, x0, y0)
    return _cache[key]


def render_png(w, path: str, map_dir: str = DEFAULT_MAP_DIR, scale: int = 3) -> str:
    from PIL import Image, ImageDraw
    grid, cw, ch, x0, y0 = _province_index(w, map_dir)
    img = Image.new("RGB", (cw, ch), (40, 60, 90))
    pix = img.load()
    for y in range(ch):
        for x in range(cw):
            i = grid[y * cw + x]
            if i < 0:
                continue
            c = w.control[i]
            col = SIDE_RGB[c][0 if w.owner[i] == c else 1]
            # borders: black between controllers, darker between provinces
            border = None
            for dx, dy in ((1, 0), (0, 1)):
                xx, yy = x + dx, y + dy
                if xx < cw and yy < ch:
                    k = grid[yy * cw + xx]
                    if k >= 0 and k != i:
                        border = "front" if w.control[k] != c else "prov"
            if border == "front":
                col = (0, 0, 0)
            elif border == "prov":
                col = tuple(int(v * 0.8) for v in col)
            pix[x, y] = col
    img = img.resize((cw * scale, ch * scale), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for i in range(w.n):
        cx, cy = (w.centroid[i][0] - x0) * scale, (w.centroid[i][1] - y0) * scale
        if w.vp[i]:
            d.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], outline=(255, 255, 255), width=2)
        if i in w.battles:
            d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(255, 220, 0), width=3)
        units = w.units_at(i)
        for k, u in enumerate(units):
            ux = cx - 3 * (len(units) - 1) + 6 * k
            col = (20, 40, 120) if u.side == 0 else (120, 20, 20)
            if u.retreating:
                col = (128, 128, 128)
            d.ellipse([ux - 3, cy + 6, ux + 3, cy + 12], fill=col, outline=(255, 255, 255))
    d.text((5, 5), f"hour {w.hour} (day {w.hour // 24})", fill=(255, 255, 255))
    img.save(path)
    return path
