"""Province graph extracted from the mod's map files.

Scans provinces.bmp for shared borders, rivers.bmp for river crossings and
province centroids, then applies adjacencies.csv. The scan takes ~3 s, so the
result is cached as JSON next to this file (src/data/mapgraph.json) and rebuilt
whenever an input file changes.

Rivers: a border counts as a river crossing when river pixels (rivers.bmp
palette index 0..11) touch it. Index <= RIVER_SMALL_STOP_INDEX (6) is a small
river, up to RIVER_LARGE_STOP_INDEX (11) is large.
"""
from __future__ import annotations

import json
import os
from array import array
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP_DIR = os.path.join(HERE, "map")
CACHE_PATH = os.path.join(HERE, "data", "mapgraph.json")
CACHE_VERSION = 2

RIVER_SMALL_STOP_INDEX = 6
RIVER_LARGE_STOP_INDEX = 11
# ASSUMPTION: a border needs at least this many river pixel contacts to count
# as a river crossing (filters a river that only grazes a border corner).
RIVER_MIN_CONTACTS = 2


def _inputs(map_dir: str) -> list[str]:
    return [os.path.join(map_dir, f) for f in
            ("provinces.bmp", "rivers.bmp", "definition.csv", "adjacencies.csv")]


def _signature(map_dir: str) -> list:
    return [[os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p))]
            for p in _inputs(map_dir) if os.path.exists(p)]


def read_definitions(map_dir: str) -> tuple[dict[int, dict], dict[int, int]]:
    defs, color2id = {}, {}
    with open(os.path.join(map_dir, "definition.csv"), encoding="utf-8-sig") as f:
        for line in f:
            p = line.strip().split(";")
            if len(p) < 8 or not p[0].isdigit():
                continue
            pid = int(p[0])
            r, g, b = int(p[1]), int(p[2]), int(p[3])
            defs[pid] = {"type": p[4], "coastal": p[5] == "true", "terrain": p[6],
                         "continent": int(p[7]) if p[7].isdigit() else 0}
            color2id[r | g << 8 | b << 16] = pid
    return defs, color2id


def read_adjacencies(map_dir: str) -> list[dict]:
    out = []
    path = os.path.join(map_dir, "adjacencies.csv")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            p = line.strip().split(";")
            if len(p) < 4 or not p[0].lstrip("-").isdigit() or int(p[0]) < 0:
                continue
            out.append({"from": int(p[0]), "to": int(p[1]), "type": p[2],
                        "through": int(p[3]) if p[3].lstrip("-").isdigit() else -1})
    return out


def scan(map_dir: str = DEFAULT_MAP_DIR) -> dict:
    """Scan the bitmaps. Returns a JSON-friendly dict (see build())."""
    from PIL import Image  # only needed when the cache is stale

    defs, color2id = read_definitions(map_dir)
    im = Image.open(os.path.join(map_dir, "provinces.bmp")).convert("RGBA")
    W, H = im.size
    px = array("I", im.tobytes())
    px = array("I", (v & 0xFFFFFF for v in px))
    riv_path = os.path.join(map_dir, "rivers.bmp")
    if os.path.exists(riv_path):
        rv = Image.open(riv_path)
        riv = rv.tobytes() if rv.mode == "P" and rv.size == (W, H) else None
    else:
        riv = None

    border = defaultdict(int)                     # (a,b) colors -> pixel edges
    rsmall = defaultdict(int)
    rlarge = defaultdict(int)
    sx, sy, cnt = defaultdict(int), defaultdict(int), defaultdict(int)

    def river_class(i: int) -> int:
        if riv is None:
            return 0
        v = riv[i]
        if v <= RIVER_SMALL_STOP_INDEX:
            return 1
        if v <= RIVER_LARGE_STOP_INDEX:
            return 2
        return 0

    for y in range(H):
        base = y * W
        row = px[base:base + W]
        # centroids (subsample every 2nd pixel in x for speed)
        for x in range(0, W, 2):
            c = row[x]
            sx[c] += x
            sy[c] += y
            cnt[c] += 1
        for x, (a, b) in enumerate(zip(row, row[1:])):
            if a != b:
                key = (a, b) if a < b else (b, a)
                border[key] += 1
                if riv is not None:
                    rc = max(river_class(base + x), river_class(base + x + 1))
                    if rc == 1:
                        rsmall[key] += 1
                    elif rc == 2:
                        rlarge[key] += 1
        a, b = row[-1], row[0]                     # HOI4 wraps horizontally
        if a != b:
            border[(a, b) if a < b else (b, a)] += 1
        if y + 1 < H:
            nxt = px[base + W:base + 2 * W]
            for x, (a, b) in enumerate(zip(row, nxt)):
                if a != b:
                    key = (a, b) if a < b else (b, a)
                    border[key] += 1
                    if riv is not None:
                        rc = max(river_class(base + x), river_class(base + W + x))
                        if rc == 1:
                            rsmall[key] += 1
                        elif rc == 2:
                            rlarge[key] += 1

    provinces = {}
    for c, n in cnt.items():
        pid = color2id.get(c)
        if pid is None:
            continue
        d = dict(defs[pid])
        d["centroid"] = [round(sx[c] / n, 1), round(sy[c] / n, 1)]
        d["pixels"] = n * 2
        provinces[pid] = d

    edges = {}
    for (a, b), n in border.items():
        i, j = color2id.get(a), color2id.get(b)
        if i is None or j is None:
            continue
        i, j = min(i, j), max(i, j)
        river = 0
        if rlarge[(a, b)] >= RIVER_MIN_CONTACTS:
            river = 2
        elif rsmall[(a, b)] + rlarge[(a, b)] >= RIVER_MIN_CONTACTS:
            river = 1
        edges[(i, j)] = {"border": n, "river": river, "kind": "land", "through": -1}

    for adj in read_adjacencies(map_dir):
        i, j = min(adj["from"], adj["to"]), max(adj["from"], adj["to"])
        e = edges.setdefault((i, j), {"border": 0, "river": 0, "kind": "land", "through": -1})
        if adj["type"] == "impassable":
            e["kind"] = "impassable"
        else:
            e["kind"] = adj["type"] or "land"      # "sea" = strait crossing
            e["through"] = adj["through"]

    return {
        "size": [W, H],
        "provinces": {str(k): v for k, v in sorted(provinces.items())},
        "edges": [[i, j, e["border"], e["river"], e["kind"], e["through"]]
                  for (i, j), e in sorted(edges.items())],
    }


def load(map_dir: str = DEFAULT_MAP_DIR, cache_path: str = CACHE_PATH, rebuild: bool = False) -> dict:
    sig = _signature(map_dir)
    if not rebuild and os.path.exists(cache_path):
        with open(cache_path) as f:
            data = json.load(f)
        if data.get("version") == CACHE_VERSION and data.get("signature") == sig:
            return data
    data = scan(map_dir)
    data["version"] = CACHE_VERSION
    data["signature"] = sig
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(data, f)
    return data
