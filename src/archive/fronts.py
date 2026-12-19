"""Fronts and the front-line AI for divisions in "auto" mode.

A front province is an own-controlled province with a passable border to an
enemy-controlled one. A front is a connected group of front provinces; a cut-off
pocket has its own front. Front length = number of provinces in it.

Auto divisions (the default for starting and newly spawned divisions, and any
division the agent hands back with the `auto` action) are managed here:

1. Divisions already on a front stay on it; if their front moves or
   disappears they join the nearest front they can reach through own
   territory. Newly spawned divisions go to the front furthest below its
   length-proportional share (largest remainder). A front left with no
   divisions borrows the nearest one from a front that has two or more.
2. Within a front, each province gets at least one division before any gets a
   second (that is the hole filling). Extra divisions go to the provinces
   facing the most visible enemy divisions, then VPs. Provinces where a manual
   division already sits count as covered.
3. Each division is sent to the nearest open slot along the fastest path
   through own territory. Auto divisions never attack.

This is an approximation of the game's front-line orders. The game's own
assignment logic isn't public.
"""
from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sim import Unit, World


def front_provinces(w: "World", side: int) -> set[int]:
    out = set()
    for i in range(w.n):
        if w.control[i] != side:
            continue
        if any(w.control[j] != side for j in w.moves[i]):
            out.add(i)
    return out


def compute_fronts(w: "World", side: int) -> list[list[int]]:
    fp = front_provinces(w, side)
    seen, fronts = set(), []
    for s in sorted(fp):
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in w.moves[i]:
                if j in fp and j not in seen:
                    seen.add(j)
                    stack.append(j)
        fronts.append(sorted(comp))
    return fronts


def travel_hours(w: "World", side: int, src: int, speed: float) -> dict[int, tuple[float, int]]:
    """Dijkstra over own-controlled provinces. Returns {province: (hours, prev)}."""
    dist = {src: (0.0, -1)}
    pq = [(0.0, src)]
    while pq:
        d, i = heapq.heappop(pq)
        if d > dist[i][0]:
            continue
        for j in w.moves[i]:
            if w.control[j] != side:
                continue
            nd = d + w.travel_km(i, j) / speed
            if j not in dist or nd < dist[j][0]:
                dist[j] = (nd, i)
                heapq.heappush(pq, (nd, j))
    return dist


def _path(dist: dict[int, tuple[float, int]], dst: int) -> list[int]:
    path = []
    while dist[dst][1] != -1:
        path.append(dst)
        dst = dist[dst][1]
    return path[::-1]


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


def _province_priority(w: "World", side: int, i: int, vis: set[int]) -> float:
    enemy_adj = 0
    enemy_borders = 0
    for j in w.moves[i]:
        if w.control[j] != side:
            enemy_borders += 1
            if j in vis:
                enemy_adj += sum(1 for v in w.units_at(j) if v.side != side)
    return 2.0 * enemy_adj + 0.5 * enemy_borders + w.vp[i] / 100.0


def run_front_ai(w: "World", place_instantly: bool = False) -> None:
    for side in (0, 1):
        _assign_side(w, side, place_instantly)
    w.front_dirty = False
    w.last_front_hour = w.hour


def _assign_side(w: "World", side: int, place_instantly: bool) -> None:
    fronts = compute_fronts(w, side)
    autos = [u for u in w.alive_units(side) if u.mode == "auto" and not u.retreating]
    if not fronts or not autos:
        return
    front_of = {i: f for f, prov in enumerate(fronts) for i in prov}
    vis = w.visible(side)

    # divisions fighting a defensive battle stay where they are
    defending = set()
    for mb in w.battles.values():
        for u in mb.battle.defender.frontline + mb.battle.defender.reserves:
            defending.add(u.uid)

    # reachability and travel times per unit
    dists = {u.uid: travel_hours(w, side, u.loc, u.stats.speed) for u in autos}

    # 1. which front each auto division serves
    #    - divisions already on a front stay there
    #    - divisions whose front moved/vanished go to the nearest front they can reach
    #    - new divisions (spawned since the last run) go where the front with the
    #      biggest shortfall vs. its length-proportional share is
    #    - a front left with nobody borrows the nearest division from a front with 2+
    reach = {u.uid: [f for f, prov in enumerate(fronts) if any(i in dists[u.uid] for i in prov)]
             for u in autos}

    def near(u, f):
        return min(dists[u.uid][i][0] for i in fronts[f] if i in dists[u.uid])

    quota = _largest_remainder(len(autos), [len(p) for p in fronts])
    assigned: dict[int, int] = {}
    count = [0] * len(fronts)
    new_units = []
    for u in autos:
        r = reach[u.uid]
        if not r:
            continue
        if u.front_slot is None:          # never assigned: new division
            new_units.append(u)
            continue
        cur = front_of.get(u.loc) if u.target is None else None
        if cur is None and u.front_slot is not None:
            cur = front_of.get(u.front_slot)
        if cur is None or cur not in r:
            cur = min(r, key=lambda f: near(u, f))
        assigned[u.uid] = cur
        count[cur] += 1
    for u in new_units:
        r = reach[u.uid]
        f = min(r, key=lambda f: (count[f] - quota[f], near(u, f)))
        assigned[u.uid] = f
        count[f] += 1
    for f in range(len(fronts)):
        if count[f] > 0:
            continue
        donors = [u for u in autos if u.uid in assigned and count[assigned[u.uid]] >= 2
                  and f in reach[u.uid] and u.uid not in defending]
        if donors:
            u = min(donors, key=lambda u: near(u, f))
            count[assigned[u.uid]] -= 1
            assigned[u.uid] = f
            count[f] += 1

    # 2./3. slots within each front, then nearest-slot assignment
    manual_cover = {}
    for v in w.alive_units(side):
        if v.mode == "manual":
            manual_cover[v.loc] = manual_cover.get(v.loc, 0) + 1
    for f, prov in enumerate(fronts):
        members = [u for u in autos if assigned.get(u.uid) == f]
        if not members:
            continue
        prio = {i: _province_priority(w, side, i, vis) for i in prov}
        # slot counts: one per province first (ordered by priority, manual-covered last)
        order = sorted(prov, key=lambda i: (manual_cover.get(i, 0) > 0, -prio[i], w.pids[i]))
        slots: list[int] = []
        k = 0
        while len(slots) < len(members):
            if k < len(order):
                slots.append(order[k])
            else:
                # extra divisions: round-robin over the highest-priority provinces
                by_prio = sorted(prov, key=lambda i: (-prio[i], w.pids[i]))
                slots.append(by_prio[(k - len(order)) % len(by_prio)])
            k += 1
        # fixed: defending units keep their own province
        free = list(slots)
        todo = []
        for u in members:
            if u.uid in defending and u.loc in free:
                free.remove(u.loc)
                _send(w, u, u.loc, dists[u.uid], place_instantly)
            else:
                todo.append(u)
        # units already sitting on a slot keep it
        rest = []
        for u in todo:
            if u.target is None and u.loc in free:
                free.remove(u.loc)
                _send(w, u, u.loc, dists[u.uid], place_instantly)
            else:
                rest.append(u)
        # greedy nearest pairs
        pairs = []
        for u in rest:
            for s_i, s in enumerate(free):
                if s in dists[u.uid]:
                    pairs.append((dists[u.uid][s][0], u.uid, s_i, u))
        pairs.sort(key=lambda t: (t[0], t[1], t[2]))
        used_u, used_s = set(), set()
        for d, _, s_i, u in pairs:
            if u.uid in used_u or s_i in used_s:
                continue
            used_u.add(u.uid)
            used_s.add(s_i)
            _send(w, u, free[s_i], dists[u.uid], place_instantly)


def _send(w: "World", u: "Unit", dst: int, dist: dict, place_instantly: bool) -> None:
    u.front_slot = dst
    if place_instantly:
        u.loc = dst
        u.target = None
        u.path = []
        u.progress = 0.0
        return
    if dst == u.loc:
        if u.target is not None and not u.retreating:
            w._set_target(u, None)
        u.path = []
        return
    path = _path(dist, dst)
    if not path:
        return
    if u.target != path[0]:
        w._set_target(u, path[0])
    u.path = path[1:]


def advance_auto_paths(w: "World") -> None:
    """Keep auto divisions off hostile provinces; re-plan if the path is cut."""
    for u in w.alive_units():
        if u.mode != "auto" or u.retreating or u.target is None:
            continue
        if w.control[u.target] != u.side or any(p for p in u.path if w.control[p] != u.side):
            w._set_target(u, None)
            u.path = []
            w.front_dirty = True
