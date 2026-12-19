"""Hourly map simulation: movement, battles, retreat, capture, supply and
encirclement, entrenchment, org/HP recovery, capitulation.

The combat round itself is src/combat.py. This module decides who fights
where, applies per-division modifiers each hour, and handles what happens
when divisions break, retreat or arrive.

Sides: 0 = West (WST), 1 = East (EST). Provinces are addressed by a local
index 0..N-1 (`World.pids[i]` is the game province id).

Rules the game files don't spell out are marked # ASSUMPTION; they're the
things to check against the real game (combat_analyzer, timed moves).
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from ..combat import Battle, CombatDefines, Division, Side
from ..gamedata import DivisionStats, GameData, load_game_data


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

@dataclass
class SimConfig:
    # ASSUMPTION: map pixels -> km. The mod's map is 5632 px wide like the
    # vanilla world map (~40,075 km around), i.e. ~7.1 km/px. Calibrate with
    # timed moves in the real game.
    km_per_pixel: float = 7.1
    max_hours: int = 24 * 90                 # episode length (truncation)
    start_entrenchment: float = 0.0          # dig-in levels at start
    fog_of_war: bool = True
    vision_radius: int = 1                   # provinces beyond own territory you can see
    # ASSUMPTION: HP reinforcement while in supply and out of combat,
    # as a fraction of max HP per hour (~5%/day). Real game uses equipment flow.
    reinforce_rate_per_hour: float = 0.002
    org_regain_scale: float = 1.0            # multiplies recovery_rate per hour
    # ASSUMPTION: out-of-supply HP attrition per day at full effect
    # = OUT_OF_SUPPLY_ATTRITION * this.
    attrition_scale: float = 0.1
    # Front AI
    front_ai_interval: int = 24              # hours between full reassignments
    auto_initial_placement: bool = True      # place starting divisions on the front
    # Spawns: list of (hour, side, template name). Spawned at the capital in auto mode.
    spawn_schedule: list = field(default_factory=list)
    combat_defines: Optional[CombatDefines] = None   # None = built from the mod's defines


def combat_defines_from(data: GameData) -> CombatDefines:
    m = data.defines.get("NMilitary", {})
    g = lambda k, d: m.get(k, d)
    return CombatDefines(
        base_chance_to_avoid_hit=float(g("BASE_CHANCE_TO_AVOID_HIT", 90)),
        chance_to_avoid_hit_at_no_def=float(g("CHANCE_TO_AVOID_HIT_AT_NO_DEF", 60)),
        str_dice_size=int(g("LAND_COMBAT_STR_DICE_SIZE", 2)),
        str_damage_modifier=float(g("LAND_COMBAT_STR_DAMAGE_MODIFIER", 0.06)),
        org_dice_size=int(g("LAND_COMBAT_ORG_DICE_SIZE", 4)),
        org_armor_on_soft_dice_size=int(g("LAND_COMBAT_ORG_ARMOR_ON_SOFT_DICE_SIZE", 6)),
        org_damage_modifier=float(g("LAND_COMBAT_ORG_DAMAGE_MODIFIER", 0.053)),
        piercing_thresholds=tuple(g("PIERCING_THRESHOLDS", (1.0, 0.75, 0.5, 0.0))),
        piercing_threshold_damage_values=tuple(g("PIERCING_THRESHOLD_DAMAGE_VALUES", (1.0, 0.8, 0.65, 0.5))),
        damage_split_on_first_target=float(g("DAMAGE_SPLIT_ON_FIRST_TARGET", 0.35)),
        hard_attack_priority_weight=float(g("HARD_ATTACK_TARGETING_FACTOR", 1.2)),
        engagement_width_mult=float(g("ENGAGEMENT_WIDTH_PER_WIDTH", 2.0)),
        combat_over_width_penalty=float(g("COMBAT_OVER_WIDTH_PENALTY", -1)),
        combat_over_width_penalty_max=float(g("COMBAT_OVER_WIDTH_PENALTY_MAX", -0.33)),
        reinforce_chance=float(g("REINFORCE_CHANCE", 0.02)),
        combat_stacking_start=int(g("COMBAT_STACKING_START", 5)),
        combat_stacking_extra=int(g("COMBAT_STACKING_EXTRA", 3)),
        combat_stacking_penalty=float(g("COMBAT_STACKING_PENALTY", -0.02)),
    )


# --------------------------------------------------------------------------
# Units and battles
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Unit(Division):
    uid: int = 0
    side: int = 0
    slot: int = -1                       # action/observation slot in the env
    stats: Optional[DivisionStats] = None
    loc: int = -1                        # province index
    target: Optional[int] = None         # adjacent province being moved into
    path: list = field(default_factory=list)   # further steps after target (auto / retreat)
    progress: float = 0.0                # km travelled towards target
    mode: str = "auto"                   # auto (front AI) | manual (agent)
    entrench: float = 0.0
    retreating: bool = False
    hours_out_of_supply: int = 0
    alive: bool = True
    front_slot: Optional[int] = None     # province the front AI wants this unit in


@dataclass(eq=False)
class MapBattle:
    loc: int                             # defended province
    battle: Battle
    attacker_side: int
    start_hour: int
    attackers_broke: int = 0             # attackers that left at 0 org / destroyed

    def members(self, side: Side) -> list[Unit]:
        return side.frontline + side.reserves


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------

class World:
    def __init__(self, data: Optional[GameData] = None, config: Optional[SimConfig] = None,
                 seed: Optional[int] = None):
        self.data = data or load_game_data()
        self.cfg = config or SimConfig()
        self.cdef = self.cfg.combat_defines or combat_defines_from(self.data)
        d = self.data
        self.mil = d.defines.get("NMilitary", {})

        # static province arrays
        self.pids = sorted(d.provinces)
        self.idx = {p: i for i, p in enumerate(self.pids)}
        n = self.n = len(self.pids)
        P = [d.provinces[p] for p in self.pids]
        self.terrain = [p.terrain for p in P]
        self.infra = [p.infra for p in P]
        self.vp = [p.vp for p in P]
        self.owner = [p.owner for p in P]
        self.state = [p.state for p in P]
        self.centroid = [p.centroid for p in P]
        self.capital_home = [self.idx[c] for c in d.capitals]

        # adjacency: (neighbor, distance_km, river, kind) sorted by neighbor pid;
        # `moves[i]` excludes impassable edges and is the action ordering.
        self.adj: list[list[tuple[int, float, int, str]]] = [[] for _ in range(n)]
        self.edge: dict[tuple[int, int], tuple[float, int, str]] = {}
        for e in d.edges:
            a, b = self.idx[e.a], self.idx[e.b]
            km = e.distance_px * self.cfg.km_per_pixel
            self.adj[a].append((b, km, e.river, e.kind))
            self.adj[b].append((a, km, e.river, e.kind))
            self.edge[(a, b)] = self.edge[(b, a)] = (km, e.river, e.kind)
        for lst in self.adj:
            lst.sort(key=lambda t: self.pids[t[0]])
        self.moves = [[j for j, _, _, k in lst if k != "impassable"] for lst in self.adj]
        self.max_moves = max(len(m) for m in self.moves)

        self.seed = seed
        self.reset(seed)

    # ------------------------------------------------------------------ setup

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.hour = 0
        self.control = list(self.owner)
        self.units: list[Unit] = []
        self.battles: dict[int, MapBattle] = {}
        self.events: list[tuple] = []
        self.next_uid = 0
        self.capitulated: Optional[int] = None
        self.supplied: list[set[int]] = [set(), set()]
        self.pocket_of: list[dict[int, int]] = [{}, {}]
        self.prev_encircled: set[int] = set()
        self.front_dirty = True
        self.last_front_hour = -10**9
        self.spawn_queue = sorted(self.cfg.spawn_schedule, key=lambda t: t[0])

        for side in (0, 1):
            for od in self.data.oob[side]:
                loc = self.idx.get(od.location, self.capital_home[side])
                self.spawn(side, od.template, loc, mode="auto")
        self._update_supply(emit=False)
        from . import fronts
        fronts.run_front_ai(self, place_instantly=self.cfg.auto_initial_placement)
        for u in self.units:
            u.entrench = min(self.cfg.start_entrenchment, u.stats.max_entrenchment)
        self.events.clear()

    def spawn(self, side: int, template: str, loc: Optional[int] = None, mode: str = "auto") -> Unit:
        st = self.data.templates[side][template]
        if loc is None:
            loc = self.capital(side)
        used = {u.slot for u in self.units if u.alive and u.side == side}
        slot = next(i for i in range(10**6) if i not in used)
        u = Unit(name=f"{'WE'[side]}{self.next_uid}", width=st.width, max_org=st.max_org,
                 max_hp=st.max_hp, soft_attack=st.soft_attack, hard_attack=st.hard_attack,
                 defense=st.defense, breakthrough=st.breakthrough, armor=st.armor,
                 piercing=st.piercing, hardness=st.hardness,
                 uid=self.next_uid, side=side, slot=slot, stats=st, loc=loc, mode=mode)
        self.next_uid += 1
        self.units.append(u)
        self.front_dirty = True
        return u

    # ------------------------------------------------------------------ queries

    def alive_units(self, side: Optional[int] = None) -> list[Unit]:
        return [u for u in self.units if u.alive and (side is None or u.side == side)]

    def units_at(self, loc: int, side: Optional[int] = None) -> list[Unit]:
        return [u for u in self.units if u.alive and u.loc == loc and (side is None or u.side == side)]

    def capital(self, side: int) -> int:
        """Home capital, or the best VP the side still controls if it's lost."""
        c = self.capital_home[side]
        if self.control[c] == side:
            return c
        best = [i for i in range(self.n) if self.vp[i] and self.owner[i] == side and self.control[i] == side]
        if not best:
            best = [i for i in range(self.n) if self.control[i] == side]
        if not best:
            return c
        cx, cy = self.centroid[c]
        return min(best, key=lambda i: (-self.vp[i], math.hypot(self.centroid[i][0] - cx,
                                                                 self.centroid[i][1] - cy)))

    def is_hostile(self, u: Unit, j: int) -> bool:
        return self.control[j] != u.side or any(
            v.side != u.side for v in self.units_at(j))

    def visible(self, side: int) -> set[int]:
        if not self.cfg.fog_of_war:
            return set(range(self.n))
        vis = {i for i in range(self.n) if self.control[i] == side}
        vis |= {u.loc for u in self.alive_units(side)}
        frontier = set(vis)
        for _ in range(self.cfg.vision_radius):
            nxt = set()
            for i in frontier:
                for j, *_ in self.adj[i]:
                    if j not in vis:
                        nxt.add(j)
            vis |= nxt
            frontier = nxt
        return vis

    def surrender_progress(self, side: int) -> float:
        tot = lost = 0
        for i in range(self.n):
            if self.owner[i] == side and self.vp[i]:
                tot += self.vp[i]
                if self.control[i] != side:
                    lost += self.vp[i]
        return lost / tot if tot else 0.0

    # ------------------------------------------------------------------ orders

    def order(self, u: Unit, action) -> None:
        """action: None (keep), 'hold', 'auto', or ('move', province_index)."""
        if action is None or not u.alive or u.retreating:
            return
        if action == "hold":
            u.mode = "manual"
            self._set_target(u, None)
            u.path = []
        elif action == "auto":
            if u.mode != "auto":
                u.mode = "auto"
                self.front_dirty = True
        else:
            _, j = action
            if j not in self.moves[u.loc]:
                return
            if u.mode == "auto":
                self.front_dirty = True
            u.mode = "manual"
            u.path = []
            if u.target != j:
                self._set_target(u, j)

    def _set_target(self, u: Unit, j: Optional[int]) -> None:
        if u.target != j:
            u.progress = 0.0
        u.target = j

    # ------------------------------------------------------------------ main loop

    def step_hour(self) -> list[tuple]:
        """Advance one hour. Returns the events of this hour."""
        self.events = []
        if self.capitulated is not None:
            return self.events
        while self.spawn_queue and self.spawn_queue[0][0] <= self.hour:
            _, side, tmpl = self.spawn_queue.pop(0)
            if tmpl in self.data.templates[side]:
                self.spawn(side, tmpl, mode="auto")

        self._update_battles()
        self._fight()
        self._move()
        self._recover()
        self._update_supply(emit=True)
        self._check_capitulation()

        from . import fronts
        if self.front_dirty or self.hour - self.last_front_hour >= self.cfg.front_ai_interval:
            fronts.run_front_ai(self)
        fronts.advance_auto_paths(self)

        self.hour += 1
        return self.events

    # ------------------------------------------------------------------ battles

    def _defenders_at(self, loc: int, attacker_side: int) -> list[Unit]:
        return [u for u in self.units_at(loc) if u.side != attacker_side and not u.retreating]

    def _remove_from_battle(self, mb: MapBattle, u: Unit) -> None:
        for s in (mb.battle.attacker, mb.battle.defender):
            for lst in (s.frontline, s.reserves, s.out):
                if u in lst:
                    lst.remove(u)
        u.status = "ready"

    def _update_battles(self) -> None:
        # attackers: units moving into a province held by fighting enemies
        wanted: dict[int, list[Unit]] = {}
        for u in self.alive_units():
            if u.target is None or u.retreating or not u.can_fight:
                continue
            if self._defenders_at(u.target, u.side):
                wanted.setdefault(u.target, []).append(u)

        for loc in list(self.battles):
            mb = self.battles[loc]
            att, dfn = mb.battle.attacker, mb.battle.defender
            keep = set(wanted.get(loc, []))
            for u in list(att.frontline + att.reserves):
                if u not in keep or u.side != mb.attacker_side:
                    self._remove_from_battle(mb, u)
            for u in list(dfn.frontline + dfn.reserves):
                if not u.alive or u.loc != loc or u.retreating:
                    self._remove_from_battle(mb, u)

        for loc, atts in wanted.items():
            side = atts[0].side
            defenders = self._defenders_at(loc, side)
            mb = self.battles.get(loc)
            if mb is not None and mb.attacker_side != side:
                continue   # can't happen: defenders would be own units
            if mb is None:
                b = Battle(Side(list(atts), True), Side(list(defenders), False),
                           battle_width=self._battle_width(loc, atts),
                           attack_directions=len({u.loc for u in atts}),
                           defines=self.cdef, seed=self.rng.getrandbits(32))
                self.battles[loc] = MapBattle(loc, b, side, self.hour)
                continue
            b = mb.battle
            present = set(b.attacker.frontline + b.attacker.reserves)
            for u in atts:
                if u not in present:
                    b.attacker.reserves.append(u)
                    u.status = "reserve"
            present = set(b.defender.frontline + b.defender.reserves)
            for u in defenders:
                if u not in present:
                    b.defender.reserves.append(u)
                    u.status = "reserve"

        # end battles with an empty side
        for loc in list(self.battles):
            mb = self.battles[loc]
            att, dfn = mb.battle.attacker, mb.battle.defender
            if not dfn.has_fighters() or not att.has_fighters():
                self._end_battle(mb)

    def _end_battle(self, mb: MapBattle) -> None:
        att, dfn = mb.battle.attacker, mb.battle.defender
        a_alive, d_alive = att.has_fighters(), dfn.has_fighters()
        if a_alive and not d_alive:
            self.events.append(("battle_won", mb.attacker_side, mb.loc))
        elif d_alive and not a_alive and mb.attackers_broke > 0:
            self.events.append(("battle_won", 1 - mb.attacker_side, mb.loc))
        for s in (att, dfn):
            for u in s.frontline + s.reserves + s.out:
                u.status = "ready"
        del self.battles[mb.loc]

    def _battle_width(self, loc: int, attackers: list[Unit]) -> float:
        t = self.data.terrains[self.terrain[loc]]
        dirs = len({u.loc for u in attackers})
        return t.combat_width + t.combat_support_width * max(0, dirs - 1)

    def _supply_ramp(self, u: Unit) -> float:
        grace = float(self.mil.get("SUPPLY_GRACE", 72))
        days = float(self.mil.get("MAX_OUT_OF_SUPPLY_DAYS", 30))
        over = u.hours_out_of_supply - grace
        return 0.0 if over <= 0 else min(1.0, over / (days * 24))

    def _encircled(self, u: Unit) -> bool:
        return u.loc not in self.supplied[u.side]

    def _set_mods(self, mb: MapBattle) -> None:
        """Per-division modifiers for this hour.

        ASSUMPTION: all modifiers on the same stat are summed, then applied as
        (1 + sum), floored at 1%.
        """
        loc, m = mb.loc, self.mil
        terr = self.terrain[loc]
        tinfo = self.data.terrains[terr]
        river_atk = {0: 0.0, 1: float(m.get("RIVER_CROSSING_PENALTY", -0.3)),
                     2: float(m.get("RIVER_CROSSING_PENALTY_LARGE", -0.6))}
        any_river = False
        for u in mb.battle.attacker.frontline + mb.battle.attacker.reserves:
            st = u.stats
            atk = tinfo.attack + st.mods(terr).attack
            dfn = st.mods(terr).defence
            _, river, kind = self.edge.get((u.loc, loc), (0, 0, "land"))
            if kind == "sea":
                # ASSUMPTION: attacking across a strait = large river penalty
                # plus the battalions' amphibious modifiers.
                atk += river_atk[2] + st.mods("amphibious").attack
                any_river = True
            elif river:
                atk += river_atk[river] + st.mods("river").attack
                any_river = True
            ramp = self._supply_ramp(u)
            atk += ramp * float(m.get("COMBAT_SUPPLY_LACK_ATTACKER_ATTACK", -0.25))
            dfn += ramp * float(m.get("COMBAT_SUPPLY_LACK_ATTACKER_DEFEND", -0.65))
            if self._encircled(u):
                atk += float(m.get("ENCIRCLED_PENALTY", -0.3))
                dfn += float(m.get("ENCIRCLED_PENALTY", -0.3))
            u.atk_mod, u.def_mod = max(0.01, 1 + atk), max(0.01, 1 + dfn)
        for u in mb.battle.defender.frontline + mb.battle.defender.reserves:
            st = u.stats
            atk = st.mods(terr).attack
            dfn = st.mods(terr).defence + u.entrench * float(m.get("DIG_IN_FACTOR", 0.02))
            if any_river:
                dfn += st.mods("river").defence
            ramp = self._supply_ramp(u)
            atk += ramp * float(m.get("COMBAT_SUPPLY_LACK_DEFENDER_ATTACK", -0.35))
            dfn += ramp * float(m.get("COMBAT_SUPPLY_LACK_DEFENDER_DEFEND", -0.15))
            if self._encircled(u):
                atk += float(m.get("ENCIRCLED_PENALTY", -0.3))
                dfn += float(m.get("ENCIRCLED_PENALTY", -0.3))
            u.atk_mod, u.def_mod = max(0.01, 1 + atk), max(0.01, 1 + dfn)

    def _fight(self) -> None:
        for loc in list(self.battles):
            mb = self.battles[loc]
            b = mb.battle
            atts = b.attacker.frontline + b.attacker.reserves
            b.battle_width = self._battle_width(loc, atts)
            b.attack_directions = max(1, len({u.loc for u in atts}))
            self._set_mods(mb)
            b.combat_round()
            for u in list(b.attacker.out):
                b.attacker.out.remove(u)
                mb.attackers_broke += 1
                u.status = "ready"
                if u.hp <= 0:
                    self._destroy(u, by=1 - u.side)
                else:
                    # broken attacker: stop the attack, stay put
                    self._set_target(u, None)
                    u.path = []
            for u in list(b.defender.out):
                b.defender.out.remove(u)
                u.status = "ready"
                if u.hp <= 0:
                    self._destroy(u, by=mb.attacker_side)
                else:
                    self._start_retreat(u)
            if not b.defender.has_fighters() or not b.attacker.has_fighters():
                self._end_battle(mb)

    # ------------------------------------------------------------------ retreat / destroy

    def _retreat_target(self, u: Unit) -> Optional[int]:
        best, best_key = None, None
        cap = self.capital(u.side)
        cx, cy = self.centroid[cap]
        for j in self.moves[u.loc]:
            if self.control[j] != u.side or any(v.side != u.side for v in self.units_at(j)):
                continue
            key = (j in self.battles, j not in self.supplied[u.side],
                   math.hypot(self.centroid[j][0] - cx, self.centroid[j][1] - cy))
            if best_key is None or key < best_key:
                best, best_key = j, key
        return best

    def _start_retreat(self, u: Unit) -> None:
        j = self._retreat_target(u)
        if j is None:
            # nowhere to go: shattered
            self._destroy(u, by=1 - u.side)
            return
        u.retreating = True
        u.org = 0.0
        u.path = []
        self._set_target(u, j)

    def _destroy(self, u: Unit, by: int) -> None:
        if not u.alive:
            return
        enc = self._encircled(u)
        u.alive = False
        u.status = "destroyed"
        for mb in list(self.battles.values()):
            self._remove_from_battle(mb, u)
        self.events.append(("division_destroyed", by, u.uid, enc))
        if enc:
            self.events.append(("encircled_destroyed", by, 1))
        self.front_dirty = True

    # ------------------------------------------------------------------ movement

    def _speed(self, u: Unit, j: int) -> float:
        """km/h towards adjacent province j."""
        m = self.mil
        mod = float(m.get("INFRASTRUCTURE_MOVEMENT_SPEED_IMPACT", -0.05)) * (5 - self.infra[j])
        _, river, kind = self.edge[(u.loc, j)]
        if river or kind == "sea":
            big = river == 2 or kind == "sea"
            mod += float(m.get("RIVER_CROSSING_SPEED_PENALTY_LARGE" if big else "RIVER_CROSSING_SPEED_PENALTY",
                               -0.5 if big else -0.25))
            mod += u.stats.mods("river").movement
        mod += u.stats.mods(self.terrain[j]).movement
        mod += self._supply_ramp(u) * float(m.get("OUT_OF_SUPPLY_SPEED", -0.8))
        if u.retreating:
            mod += float(m.get("RETREAT_SPEED_FACTOR", 0.25))
        elif self.is_hostile(u, j):
            low = float(m.get("LOW_ORG_FOR_ATTACK", 0.3))
            frac = u.org / u.max_org if u.max_org else 1.0
            if frac < low:
                mod += float(m.get("ZERO_ORG_MOVEMENT_MODIFIER", -0.8)) * (1 - frac / low)
        elif any(u in (mb.battle.defender.frontline + mb.battle.defender.reserves)
                 for mb in self.battles.values()):
            mod += float(m.get("WITHDRAWING_SPEED_FACTOR", 0.15))
        return u.stats.speed * max(0.1, 1 + mod)

    def travel_km(self, i: int, j: int) -> float:
        """Effective km from i to adjacent j (distance x terrain movement cost)."""
        km = self.edge[(i, j)][0]
        return km * self.data.terrains[self.terrain[j]].movement_cost

    def _move(self) -> None:
        attacking = {}
        for mb in self.battles.values():
            for u in mb.battle.attacker.frontline + mb.battle.attacker.reserves:
                attacking[u.uid] = mb
        order = self.alive_units()
        self.rng.shuffle(order)          # no side gets to move first every hour
        for u in order:
            if not u.alive or u.target is None:
                continue
            j = u.target
            need = self.travel_km(u.loc, j)
            step = self._speed(u, j)
            if u.uid in attacking:
                # ASSUMPTION: attackers keep advancing at COMBAT_MOVEMENT_SPEED
                # while the battle lasts but can't enter until it's won.
                step *= float(self.mil.get("COMBAT_MOVEMENT_SPEED", 0.33))
                u.progress = min(u.progress + step, need * 0.99)
                continue
            u.progress += step
            if u.progress < need:
                continue
            if any(v.side != u.side and not v.retreating for v in self.units_at(j)):
                u.progress = need * 0.99      # blocked: a battle starts next hour
                continue
            if u.retreating and self.control[j] != u.side:
                nxt = self._retreat_target(u)
                if nxt is None:
                    self._destroy(u, by=1 - u.side)
                else:
                    self._set_target(u, nxt)
                continue
            self._arrive(u, j)

    def _arrive(self, u: Unit, j: int) -> None:
        if self.control[j] != u.side:
            self._capture(u.side, j)
            u.org = max(0.0, u.org - u.max_org * float(self.mil.get("ORG_LOSS_FACTOR_ON_CONQUER", 0.2)))
        u.loc = j
        u.entrench = 0.0
        u.progress = 0.0
        u.target = None
        if u.retreating:
            u.retreating = False
            self.front_dirty = True
        if u.path:
            u.target = u.path.pop(0)

    def _capture(self, side: int, j: int) -> None:
        loser = self.control[j]
        # shrinking a pocket: count enemy divisions in the pocket that lost a province
        pocket = self.pocket_of[loser].get(j)
        if pocket is not None:
            n_in = sum(1 for v in self.alive_units(loser) if self.pocket_of[loser].get(v.loc) == pocket)
            if n_in:
                self.events.append(("pocket_shrunk", side, n_in))
        self.control[j] = side
        self.events.append(("capture", side, j, self.vp[j]))
        # Loser's units still in the province are retreating (fighting units
        # would have blocked the entry). ASSUMPTION: they finish leaving if
        # their retreat destination is still theirs; otherwise they're overrun.
        for v in self.units_at(j, loser):
            dest = v.target if v.target is not None and self.control[v.target] == loser else None
            if dest is None:
                dest = self._retreat_target(v)
            if dest is None:
                self._destroy(v, by=side)
            else:
                v.loc, v.target, v.path, v.progress = dest, None, [], 0.0
                v.retreating, v.entrench = False, 0.0
        # moves of the loser's units into j are now hostile; retreats re-route in _move
        self.front_dirty = True

    # ------------------------------------------------------------------ recovery

    def _recover(self) -> None:
        m = self.mil
        in_battle = set()
        for mb in self.battles.values():
            for s in (mb.battle.attacker, mb.battle.defender):
                for u in s.frontline + s.reserves:
                    in_battle.add(u.uid)
        cap_frac = float(m.get("SUPPLY_ORG_MAX_CAP", 0.35))
        dig_per_hour = float(m.get("UNIT_DIGIN_SPEED", 1)) / 24.0
        for u in self.alive_units():
            ramp = self._supply_ramp(u)
            # org cap from supply
            org_cap = u.max_org * (1 - (1 - cap_frac) * ramp)
            moving = u.target is not None and u.uid not in in_battle
            if u.retreating:
                pass
            elif moving:
                u.org = max(0.0, u.org + float(m.get("HOURLY_ORG_MOVEMENT_IMPACT", -0.2)))
            elif u.uid not in in_battle:
                frac = u.org / u.max_org if u.max_org else 1.0
                mult = 1.0
                if frac < float(m.get("FASTER_ORG_REGAIN_LEVEL", 0.25)):
                    mult += float(m.get("FASTER_ORG_REGAIN_MULT", 1.0))
                elif frac > float(m.get("SLOWER_ORG_REGAIN_LEVEL", 0.8)):
                    mult += float(m.get("SLOWER_ORG_REGAIN_MULT", -0.5))
                # ASSUMPTION: infra scales regain by 1 - INFRA_ORG_IMPACT * missing infra share
                mult *= 1 - float(m.get("INFRA_ORG_IMPACT", 0.5)) * (5 - self.infra[u.loc]) / 5
                mult *= 1 + ramp * float(m.get("OUT_OF_SUPPLY_MORALE", -0.2))
                u.org = min(org_cap, u.org + u.stats.recovery_rate * self.cfg.org_regain_scale * mult)
                if ramp == 0 and u.hours_out_of_supply == 0:
                    u.hp = min(u.max_hp, u.hp + u.max_hp * self.cfg.reinforce_rate_per_hour)
            u.org = min(u.org, org_cap)
            # entrenchment
            if u.target is None and not u.retreating:
                u.entrench = min(u.stats.max_entrenchment, u.entrench + dig_per_hour)
            # supply attrition
            if ramp > 0:
                daily = float(m.get("OUT_OF_SUPPLY_ATTRITION", 0.2)) * self.cfg.attrition_scale * ramp
                u.hp -= u.max_hp * daily / 24
                if u.hp <= 0:
                    u.hp = 0
                    self._destroy(u, by=1 - u.side)

    # ------------------------------------------------------------------ supply

    def _update_supply(self, emit: bool) -> None:
        """Supply = connected to the capital through own-controlled provinces.

        ASSUMPTION: the 1.11+ supply-hub/railway flow model is reduced to
        connectivity. Encircled = not connected.
        """
        for side in (0, 1):
            cap = self.capital(side)
            seen = set()
            if self.control[cap] == side:
                seen.add(cap)
                dq = deque([cap])
                while dq:
                    i = dq.popleft()
                    for j in self.moves[i]:
                        if j not in seen and self.control[j] == side:
                            seen.add(j)
                            dq.append(j)
            self.supplied[side] = seen
            # pockets = connected components of unsupplied own territory
            pocket_of: dict[int, int] = {}
            pid = 0
            for s in range(self.n):
                if self.control[s] != side or s in seen or s in pocket_of:
                    continue
                pocket_of[s] = pid
                dq = deque([s])
                while dq:
                    i = dq.popleft()
                    for j in self.moves[i]:
                        if self.control[j] == side and j not in seen and j not in pocket_of:
                            pocket_of[j] = pid
                            dq.append(j)
                pid += 1
            self.pocket_of[side] = pocket_of

        encircled = set()
        for u in self.alive_units():
            if u.loc in self.supplied[u.side]:
                u.hours_out_of_supply = 0
            else:
                u.hours_out_of_supply += 1
                encircled.add(u.uid)
        if emit:
            new = encircled - self.prev_encircled
            by_side = [0, 0]
            for u in self.units:
                if u.uid in new:
                    by_side[1 - u.side] += 1
            for s in (0, 1):
                if by_side[s]:
                    self.events.append(("encircled", s, by_side[s]))
        self.prev_encircled = encircled

    def _check_capitulation(self) -> None:
        limit = float(self.data.define("NCountry", "BASE_SURRENDER_LIMIT", 0.8))
        min_days = float(self.data.define("NCountry", "DAYS_OF_WAR_BEFORE_SURRENDER", 7))
        if self.hour < min_days * 24:
            return
        for side in (0, 1):
            if self.surrender_progress(side) >= limit:
                self.capitulated = side
                self.events.append(("capitulation", 1 - side, side))
                return
