"""Front-line AI for src/npsim.py: same rules as src/archive/fronts.py (read that
docstring for the behaviour), on array state.

Shortest paths through own territory are computed for many start provinces
at once (Bellman-Ford over the neighbour table) and cached until control of
any province changes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .npsim import World


def front_mask(w: "World", side: int) -> np.ndarray:
    """(N,) own-controlled provinces with a passable border to a non-own one."""
    c = np.append(w.control, side)
    return (w.control == side) & (c[w.nbr] != side).any(1)


def front_provinces(w: "World", side: int) -> set[int]:
    return set(np.flatnonzero(front_mask(w, side)).tolist())


def compute_fronts(w: "World", side: int) -> list[list[int]]:
    lab = w._label(front_mask(w, side))
    k = int(lab.max()) + 1 if (lab >= 0).any() else 0
    return [np.flatnonzero(lab == f).tolist() for f in range(k)]


def own_dist(w: "World", side: int, srcs) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{src: (km to every province, predecessor)} through own-controlled
    provinces; inf / -1 where unreachable. Cached per control state."""
    key = w.control.tobytes()
    ent = w.dist_cache.get(side)
    if ent is None or ent[0] != key:
        ent = (key, {})
        w.dist_cache[side] = ent
    rows = ent[1]
    miss = [int(s) for s in np.unique(np.asarray(srcs, dtype=np.int64)) if int(s) not in rows]
    if miss:
        n = w.n
        S = len(miss)
        D = np.full((S, n + 1), np.inf)
        D[np.arange(S), miss] = 0.0
        P = np.full((S, n), -1, dtype=np.int64)
        allowed = w.control == side
        cols = np.arange(n)[None, :]
        for _ in range(n):
            cand = D[:, w.nbr] + w.w_in                    # (S, N, K)
            k = cand.argmin(2)
            best = np.take_along_axis(cand, k[..., None], 2)[..., 0]
            better = (best < D[:, :n]) & allowed
            if not better.any():
                break
            D[:, :n] = np.where(better, best, D[:, :n])
            P = np.where(better, w.nbr[cols, k], P)
        for i, s in enumerate(miss):
            rows[s] = (D[i, :n], P[i])
    return rows


def _path(pred: np.ndarray, src: int, dst: int) -> list[int]:
    path = []
    while dst != src and dst >= 0:
        path.append(int(dst))
        dst = pred[dst]
    return path[::-1] if dst == src else []


def _largest_remainder(total: int, weights: list[float]) -> list[int]:
    if total <= 0 or not weights or sum(weights) <= 0:
        return [0] * len(weights)
    s = sum(weights)
    raw = [total * x / s for x in weights]
    base = [int(r) for r in raw]
    rest = total - sum(base)
    order = sorted(range(len(raw)), key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:rest]:
        base[k] += 1
    return base


def province_priority(w: "World", side: int, vis: np.ndarray) -> np.ndarray:
    """2 x visible adjacent enemy divisions + 0.5 x enemy borders + VP/100."""
    c = np.append(w.control, side)
    en = np.append(w.counts()[1 - side] * vis, 0)
    hostile = c[w.nbr] != side
    return 2.0 * (en[w.nbr] * hostile).sum(1) + 0.5 * hostile.sum(1) + w.vp / 100.0


def run_front_ai(w: "World", place_instantly: bool = False) -> None:
    for side in (0, 1):
        _assign_side(w, side, place_instantly)
    w.front_dirty = False
    w.last_front_hour = w.hour


def _assign_side(w: "World", side: int, place_instantly: bool) -> None:
    fronts = compute_fronts(w, side)
    U = w.n_units
    sel = w.alive[:U] & (w.side[:U] == side)
    autos = np.flatnonzero(sel & w.auto[:U] & ~w.retreating[:U]).tolist()
    if not fronts or not autos:
        return
    front_of = {i: f for f, prov in enumerate(fronts) for i in prov}
    vis = w.visible_mask(side)
    defending = set(np.flatnonzero(w.alive[:U] & (w.u_def[:U] >= 0)).tolist())

    rows = own_dist(w, side, w.loc[autos])
    hours = {u: rows[int(w.loc[u])][0] / w.T_speed[w.tmpl[u]] for u in autos}
    pred = {u: rows[int(w.loc[u])][1] for u in autos}
    H = np.stack([hours[u] for u in autos])
    nearest = np.stack([H[:, p].min(1) for p in fronts], 1)       # (units, fronts)
    row_of = {u: r for r, u in enumerate(autos)}
    near = lambda u, f: nearest[row_of[u], f]
    reach = {u: [f for f in range(len(fronts)) if np.isfinite(nearest[row_of[u], f])] for u in autos}

    # 1. which front each auto division serves (see archive/fronts.py)
    quota = _largest_remainder(len(autos), [len(p) for p in fronts])
    assigned: dict[int, int] = {}
    count = [0] * len(fronts)
    new_units = []
    for u in autos:
        r = reach[u]
        if not r:
            continue
        if w.front_slot[u] < 0:
            new_units.append(u)
            continue
        cur = front_of.get(int(w.loc[u])) if w.target[u] < 0 else None
        if cur is None:
            cur = front_of.get(int(w.front_slot[u]))
        if cur is None or cur not in r:
            cur = min(r, key=lambda f: near(u, f))
        assigned[u] = cur
        count[cur] += 1
    for u in new_units:
        f = min(reach[u], key=lambda f: (count[f] - quota[f], near(u, f)))
        assigned[u] = f
        count[f] += 1
    for f in range(len(fronts)):
        if count[f] > 0:
            continue
        donors = [u for u in autos if u in assigned and count[assigned[u]] >= 2
                  and f in reach[u] and u not in defending]
        if donors:
            u = min(donors, key=lambda u: near(u, f))
            count[assigned[u]] -= 1
            assigned[u] = f
            count[f] += 1

    # 2./3. slots within each front, then nearest-slot assignment
    man = sel & ~w.auto[:U]
    manual_cover = np.bincount(w.loc[:U][man], minlength=w.n)
    prio = province_priority(w, side, vis)
    for f, prov in enumerate(fronts):
        members = [u for u in autos if assigned.get(u) == f]
        if not members:
            continue
        order = sorted(prov, key=lambda i: (manual_cover[i] > 0, -prio[i], i))
        by_prio = sorted(prov, key=lambda i: (-prio[i], i))
        slots = [order[k] if k < len(order) else by_prio[(k - len(order)) % len(by_prio)]
                 for k in range(len(members))]
        free = list(slots)
        todo = []
        for u in members:                    # defending units keep their province
            if u in defending and int(w.loc[u]) in free:
                free.remove(int(w.loc[u]))
                _send(w, u, int(w.loc[u]), pred[u], place_instantly)
            else:
                todo.append(u)
        rest = []
        for u in todo:                       # units already sitting on a slot keep it
            if w.target[u] < 0 and int(w.loc[u]) in free:
                free.remove(int(w.loc[u]))
                _send(w, u, int(w.loc[u]), pred[u], place_instantly)
            else:
                rest.append(u)
        pairs = []                           # greedy nearest pairs
        for u in rest:
            for s_i, s in enumerate(free):
                h = hours[u][s]
                if np.isfinite(h):
                    pairs.append((float(h), u, s_i))
        pairs.sort()
        used_u, used_s = set(), set()
        for _, u, s_i in pairs:
            if u in used_u or s_i in used_s:
                continue
            used_u.add(u)
            used_s.add(s_i)
            _send(w, u, free[s_i], pred[u], place_instantly)


def _send(w: "World", u: int, dst: int, pred: np.ndarray, place_instantly: bool) -> None:
    w.front_slot[u] = dst
    if place_instantly:
        w.loc[u], w.target[u], w.progress[u] = dst, -1, 0.0
        w.paths[u] = []
        return
    if dst == w.loc[u]:
        if w.target[u] >= 0 and not w.retreating[u]:
            w._set_target(u, -1)
        w.paths[u] = []
        return
    path = _path(pred, int(w.loc[u]), dst)
    if not path:
        return
    if w.target[u] != path[0]:
        w._set_target(u, path[0])
    w.paths[u] = path[1:]


def advance_auto_paths(w: "World") -> None:
    """Keep auto divisions off hostile provinces; re-plan if the path is cut."""
    U = w.n_units
    ids = np.flatnonzero(w.alive[:U] & w.auto[:U] & ~w.retreating[:U] & (w.target[:U] >= 0))
    if not ids.size:
        return
    bad = w.control[w.target[ids]] != w.side[ids]
    for u, b in zip(ids, bad):
        s = w.side[u]
        if b or any(w.control[p] != s for p in w.paths[u]):
            w._set_target(u, -1)
            w.paths[u] = []
            w.front_dirty = True
