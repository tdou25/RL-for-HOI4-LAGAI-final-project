"""NumPy port of src/archive/sim.py: the same hourly rules with array state.

    from src.npsim import World
    w = World(seed=0)
    for _ in range(24):
        events = w.step_hour()

State lives in flat arrays instead of objects:

- provinces (N = 384): `control`, `owner`, `terrain`, `infra`, `vp`, ...
- neighbours: `nbr` (N, K) padded with N (a dummy index), `nbr_edge` (N, K)
- directed passable edges (E): `e_src`, `e_dst`, `e_km`, `e_river`, `e_sea`,
  `e_tkm` (km x movement cost of the destination)
- divisions: one row per division ever spawned (`n_units` rows used), e.g.
  `alive`, `side`, `slot`, `loc`, `target` (-1 = none), `org`, `hp`, ...
  Battle membership: `u_att` / `u_def` = province of the battle the division
  attacks / defends in (-1 = none), `u_att_front` / `u_def_front` = in that
  battle's frontline (else reserve). A division can attack one province while
  defending its own.
- battles are keyed by province: `b_active`, `b_att_side`, `b_broke`, `b_rounds`.

The rules are the ones of the original pure-Python simulator
(src/archive/sim.py) and src/combat.py; see SIMULATOR.md.
Differences, all from doing things at once instead of one by one:

- All battles fight their hour simultaneously; in the original a division in two
  battles took the first battle's damage before fighting the second.
- Movement speeds are computed for every division before anyone arrives;
  arrivals are then resolved one by one in random order, as before.
- Random numbers come from one numpy Generator, so a seed gives different
  (but equally distributed) games than sim.py.

`alive_units()`, `units_at()` and `unit()` return UnitView objects (read and
write the arrays through attributes) for scripting, tests and render.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .combat import CombatDefines
from .gamedata import (LAND_TERRAINS, REINFORCE_ARTILLERY, REINFORCE_INFANTRY, GameData,
                       load_game_data, reinforcement_template)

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
    # Reinforcements: every `reinforce_interval_days`, each side gets `reinforce_count`
    # divisions at its capital in auto mode. Each is infantry with a random 6-9
    # infantry and 0-2 artillery battalions, except that with probability
    # `reinforce_tank_chance` one of them is `reinforce_tank_template` instead.
    # No side goes above `reinforce_cap` divisions (keep it <= GraphEnvConfig.max_divisions).
    reinforcements: bool = False
    reinforce_interval_days: int = 45
    reinforce_count: int = 5
    reinforce_tank_chance: float = 0.5
    reinforce_tank_template: str = "Starting Medium Tank"
    reinforce_cap: int = 100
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


MOD_KEYS = LAND_TERRAINS + ("river", "amphibious")
ATK, DEF, MOV = 0, 1, 2

# per-division arrays: name -> (dtype, default)
UNIT_FIELDS = {
    "alive": (bool, False), "side": (np.int64, 0), "slot": (np.int64, -1),
    "tmpl": (np.int64, 0), "loc": (np.int64, 0), "target": (np.int64, -1),
    "progress": (np.float64, 0.0), "auto": (bool, True), "entrench": (np.float64, 0.0),
    "retreating": (bool, False), "hoos": (np.int64, 0), "front_slot": (np.int64, -1),
    "org": (np.float64, 0.0), "hp": (np.float64, 0.0),
    "u_att": (np.int64, -1), "u_att_front": (bool, False),
    "u_def": (np.int64, -1), "u_def_front": (bool, False),
    "prev_enc": (bool, False),
}


class _Defines:
    """The NMilitary/NCountry numbers the hourly loop uses, read once."""

    def __init__(self, data: GameData):
        m = data.defines.get("NMilitary", {})
        g = lambda k, d: float(m.get(k, d))
        self.river_atk = np.array([0.0, g("RIVER_CROSSING_PENALTY", -0.3),
                                   g("RIVER_CROSSING_PENALTY_LARGE", -0.6)])
        self.lack_att_att = g("COMBAT_SUPPLY_LACK_ATTACKER_ATTACK", -0.25)
        self.lack_att_def = g("COMBAT_SUPPLY_LACK_ATTACKER_DEFEND", -0.65)
        self.lack_def_att = g("COMBAT_SUPPLY_LACK_DEFENDER_ATTACK", -0.35)
        self.lack_def_def = g("COMBAT_SUPPLY_LACK_DEFENDER_DEFEND", -0.15)
        self.encircled = g("ENCIRCLED_PENALTY", -0.3)
        self.dig_in = g("DIG_IN_FACTOR", 0.02)
        self.grace = g("SUPPLY_GRACE", 72)
        self.oos_days = g("MAX_OUT_OF_SUPPLY_DAYS", 30)
        self.infra_speed = g("INFRASTRUCTURE_MOVEMENT_SPEED_IMPACT", -0.05)
        self.river_speed = g("RIVER_CROSSING_SPEED_PENALTY", -0.25)
        self.river_speed_large = g("RIVER_CROSSING_SPEED_PENALTY_LARGE", -0.5)
        self.oos_speed = g("OUT_OF_SUPPLY_SPEED", -0.8)
        self.retreat_speed = g("RETREAT_SPEED_FACTOR", 0.25)
        self.low_org = g("LOW_ORG_FOR_ATTACK", 0.3)
        self.zero_org_move = g("ZERO_ORG_MOVEMENT_MODIFIER", -0.8)
        self.withdraw_speed = g("WITHDRAWING_SPEED_FACTOR", 0.15)
        self.combat_move = g("COMBAT_MOVEMENT_SPEED", 0.33)
        self.org_loss_conquer = g("ORG_LOSS_FACTOR_ON_CONQUER", 0.2)
        self.supply_org_cap = g("SUPPLY_ORG_MAX_CAP", 0.35)
        self.digin_per_hour = g("UNIT_DIGIN_SPEED", 1) / 24.0
        self.move_org = g("HOURLY_ORG_MOVEMENT_IMPACT", -0.2)
        self.faster_lvl = g("FASTER_ORG_REGAIN_LEVEL", 0.25)
        self.faster_mult = g("FASTER_ORG_REGAIN_MULT", 1.0)
        self.slower_lvl = g("SLOWER_ORG_REGAIN_LEVEL", 0.8)
        self.slower_mult = g("SLOWER_ORG_REGAIN_MULT", -0.5)
        self.infra_org = g("INFRA_ORG_IMPACT", 0.5)
        self.oos_morale = g("OUT_OF_SUPPLY_MORALE", -0.2)
        self.oos_attrition = g("OUT_OF_SUPPLY_ATTRITION", 0.2)
        self.surrender_limit = float(data.define("NCountry", "BASE_SURRENDER_LIMIT", 0.8))
        self.surrender_min_hours = float(data.define("NCountry", "DAYS_OF_WAR_BEFORE_SURRENDER", 7)) * 24


def random_round(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """floor(x) + Bernoulli(frac(x)); 0 for x <= 0."""
    x = np.maximum(x, 0.0)
    base = np.floor(x)
    return (base + (rng.random(x.shape) < x - base)).astype(np.int64)


# --------------------------------------------------------------------------
# Unit view (convenience; the simulation itself only touches arrays)
# --------------------------------------------------------------------------

class UnitView:
    __slots__ = ("w", "uid")

    def __init__(self, w: "World", uid: int):
        self.w, self.uid = w, int(uid)

    def __eq__(self, other):
        return isinstance(other, UnitView) and other.w is self.w and other.uid == self.uid

    def __hash__(self):
        return self.uid

    def __repr__(self):
        return (f"Unit({self.uid}, side={self.side}, loc={self.loc}, target={self.target}, "
                f"org={self.org:.1f}, hp={self.hp:.1f}{'' if self.alive else ', dead'})")

    def _get(self, k):
        return getattr(self.w, k)[self.uid]

    def _set(self, k, v):
        getattr(self.w, k)[self.uid] = v

    side = property(lambda s: int(s._get("side")))
    slot = property(lambda s: int(s._get("slot")))
    retreating = property(lambda s: bool(s._get("retreating")))
    progress = property(lambda s: float(s._get("progress")))
    hours_out_of_supply = property(lambda s: int(s._get("hoos")))
    stats = property(lambda s: s.w.tstats[s._get("tmpl")])
    max_org = property(lambda s: float(s.w.T_org[s._get("tmpl")]))
    max_hp = property(lambda s: float(s.w.T_hp[s._get("tmpl")]))
    path = property(lambda s: s.w.paths[s.uid], lambda s, v: s.w.paths.__setitem__(s.uid, list(v)))
    loc = property(lambda s: int(s._get("loc")), lambda s, v: s._set("loc", v))
    org = property(lambda s: float(s._get("org")), lambda s, v: s._set("org", v))
    hp = property(lambda s: float(s._get("hp")), lambda s, v: s._set("hp", v))
    entrench = property(lambda s: float(s._get("entrench")), lambda s, v: s._set("entrench", v))
    mode = property(lambda s: "auto" if s._get("auto") else "manual",
                    lambda s, v: s._set("auto", v == "auto"))

    @property
    def alive(self):
        return bool(self._get("alive"))

    @alive.setter
    def alive(self, v):
        self._set("alive", bool(v))
        if not v:
            self._set("u_att", -1)
            self._set("u_def", -1)

    @property
    def target(self):
        t = int(self._get("target"))
        return None if t < 0 else t

    @target.setter
    def target(self, v):
        self._set("target", -1 if v is None else v)

    @property
    def front_slot(self):
        t = int(self._get("front_slot"))
        return None if t < 0 else t


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------

class World:
    def __init__(self, data: Optional[GameData] = None, config: Optional[SimConfig] = None,
                 seed: Optional[int] = None):
        self.data = d = data or load_game_data()
        self.cfg = config or SimConfig()
        self.cdef: CombatDefines = self.cfg.combat_defines or combat_defines_from(d)
        self.K = _Defines(d)

        # ---- provinces
        self.pids = sorted(d.provinces)
        self.idx = {p: i for i, p in enumerate(self.pids)}
        n = self.n = len(self.pids)
        P = [d.provinces[p] for p in self.pids]
        self.terrain_names = list(d.terrains)
        tid = {t: k for k, t in enumerate(self.terrain_names)}
        self.terrain = np.array([tid[p.terrain] for p in P], dtype=np.int64)
        self.terrain_name = [p.terrain for p in P]
        self.infra = np.array([p.infra for p in P], dtype=np.float64)
        self.vp = np.array([p.vp for p in P], dtype=np.float64)
        self.owner = np.array([p.owner for p in P], dtype=np.int64)
        self.centroid = np.array([p.centroid for p in P], dtype=np.float64)
        self.capital_home = [self.idx[c] for c in d.capitals]
        T = [d.terrains[t] for t in self.terrain_names]
        self.t_width = np.array([t.combat_width for t in T])
        self.t_support = np.array([t.combat_support_width for t in T])
        self.t_attack = np.array([t.attack for t in T])
        self.t_move_cost = np.array([t.movement_cost for t in T])
        mk = {k: i for i, k in enumerate(MOD_KEYS)}
        self.mod_of_terrain = np.array([mk.get(t, 0) for t in self.terrain_names], dtype=np.int64)
        self.MOD_RIVER, self.MOD_AMPH = mk["river"], mk["amphibious"]

        # ---- adjacency (same ordering as sim.World: by neighbour province id)
        adj: list[list[tuple[int, float, int, str]]] = [[] for _ in range(n)]
        for e in d.edges:
            a, b = self.idx[e.a], self.idx[e.b]
            km = e.distance_px * self.cfg.km_per_pixel
            adj[a].append((b, km, e.river, e.kind))
            adj[b].append((a, km, e.river, e.kind))
        for lst in adj:
            lst.sort(key=lambda t: self.pids[t[0]])
        self.adj = adj
        self.moves = [[j for j, _, _, k in lst if k != "impassable"] for lst in adj]
        self.max_moves = max(len(m) for m in self.moves)
        Km = self.max_moves
        self.nbr = np.full((n, Km), n, dtype=np.int64)          # pad = n (dummy)
        self.nbr_edge = np.full((n, Km), -1, dtype=np.int64)
        self.edge_id = np.full((n + 1, n + 1), -1, dtype=np.int64)
        src, dst, km_, riv, sea = [], [], [], [], []
        for i, lst in enumerate(adj):
            k = 0
            for j, km, r, kind in lst:
                if kind == "impassable":
                    continue
                self.nbr[i, k] = j
                self.nbr_edge[i, k] = self.edge_id[i, j] = len(src)
                src.append(i), dst.append(j), km_.append(km), riv.append(r), sea.append(kind == "sea")
                k += 1
        self.nbr_valid = self.nbr < n
        self.degree = self.nbr_valid.sum(1)
        self.e_src = np.array(src, dtype=np.int64)
        self.e_dst = np.array(dst, dtype=np.int64)
        self.e_km = np.array(km_)
        self.e_river = np.array(riv, dtype=np.int64)
        self.e_sea = np.array(sea, dtype=bool)
        self.e_tkm = self.e_km * self.t_move_cost[self.terrain[self.e_dst]]
        self.n_edges = len(src)
        # incoming weights for shortest paths: w_in[j, k] = travel km nbr[j,k] -> j
        back = self.edge_id[self.nbr, np.arange(n)[:, None]]
        self.w_in = np.where(back >= 0, self.e_tkm[np.maximum(back, 0)], np.inf)
        # full adjacency (incl. impassable borders) for vision
        Ka = max(len(l) for l in adj)
        self.adj_all = np.full((n, Ka), n, dtype=np.int64)
        for i, lst in enumerate(adj):
            self.adj_all[i, :len(lst)] = [t[0] for t in lst]

        # ---- templates (global ids across both sides)
        self.tmpl_id: dict[tuple[int, str], int] = {}
        self.tstats = []
        for side in (0, 1):
            for name, st in d.templates[side].items():
                self.tmpl_id[(side, name)] = len(self.tstats)
                self.tstats.append(st)
        S = self.tstats
        arr = lambda f: np.array([f(s) for s in S], dtype=np.float64)
        self.T_width, self.T_org, self.T_hp = arr(lambda s: s.width), arr(lambda s: s.max_org), arr(lambda s: s.max_hp)
        self.T_sa, self.T_ha = arr(lambda s: s.soft_attack), arr(lambda s: s.hard_attack)
        self.T_def, self.T_bt = arr(lambda s: s.defense), arr(lambda s: s.breakthrough)
        self.T_armor, self.T_pierce = arr(lambda s: s.armor), arr(lambda s: s.piercing)
        self.T_hard, self.T_speed = arr(lambda s: s.hardness), arr(lambda s: s.speed)
        self.T_recovery, self.T_maxent = arr(lambda s: s.recovery_rate), arr(lambda s: s.max_entrenchment)
        self.T_mods = np.zeros((len(S), len(MOD_KEYS), 3))
        for t, s in enumerate(S):
            for k, key in enumerate(MOD_KEYS):
                m = s.mods(key)
                self.T_mods[t, k] = (m.attack, m.defence, m.movement)

        self.seed = seed
        self.reset(seed)

    # ------------------------------------------------------------------ setup

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        n = self.n
        self.hour = 0
        self.control = self.owner.copy()
        self._cap = 0
        self.n_units = 0
        for k, (dt, dv) in UNIT_FIELDS.items():
            setattr(self, k, np.full(0, dv, dtype=dt))
        self.paths: list[list[int]] = []
        self._grow(64)
        self.b_active = np.zeros(n, dtype=bool)
        self.b_att_side = np.zeros(n, dtype=np.int64)
        self.b_start = np.zeros(n, dtype=np.int64)
        self.b_broke = np.zeros(n, dtype=np.int64)
        self.b_rounds = np.zeros(n, dtype=np.int64)
        self.events: list[tuple] = []
        self.capitulated: Optional[int] = None
        self.supplied = np.zeros((2, n), dtype=bool)
        self.pocket = np.full((2, n), -1, dtype=np.int64)
        self._supply_key = None
        self._cap_key, self._cap_val = None, [0, 0]
        self.dist_cache: dict = {}
        self.front_dirty = True
        self.last_front_hour = -10**9
        self.spawn_queue = sorted(self.cfg.spawn_schedule, key=lambda t: t[0])

        for side in (0, 1):
            for od in self.data.oob[side]:
                loc = self.idx.get(od.location, self.capital_home[side])
                self.spawn(side, od.template, loc, mode="auto")
        self._update_supply(emit=False)
        from . import npfronts
        npfronts.run_front_ai(self, place_instantly=self.cfg.auto_initial_placement)
        U = self.n_units
        self.entrench[:U] = np.minimum(self.cfg.start_entrenchment, self.T_maxent[self.tmpl[:U]])
        self.events.clear()

    def _grow(self, need: int) -> None:
        if need <= self._cap:
            return
        cap = max(need, 2 * self._cap)
        for k, (dt, dv) in UNIT_FIELDS.items():
            old = getattr(self, k)
            new = np.full(cap, dv, dtype=dt)
            new[:len(old)] = old
            setattr(self, k, new)
        self._cap = cap

    def spawn(self, side: int, template: str, loc: Optional[int] = None, mode: str = "auto") -> int:
        t = self.tmpl_id[(side, template)]
        if loc is None:
            loc = self.capital(side)
        U = self.n_units
        used = set(self.slot[:U][self.alive[:U] & (self.side[:U] == side)].tolist())
        slot = next(i for i in range(10**6) if i not in used)
        self._grow(U + 1)
        u = U
        for k, (dt, dv) in UNIT_FIELDS.items():
            getattr(self, k)[u] = dv
        self.alive[u], self.side[u], self.slot[u], self.tmpl[u] = True, side, slot, t
        self.loc[u], self.auto[u] = loc, mode == "auto"
        self.org[u], self.hp[u] = self.T_org[t], self.T_hp[t]
        self.paths.append([])
        self.n_units += 1
        self.front_dirty = True
        return u

    def _reinforce(self) -> None:
        c = self.cfg
        for side in (0, 1):
            n = min(c.reinforce_count, c.reinforce_cap - len(self.alive_ids(side)))
            tank = self.rng.random() < c.reinforce_tank_chance
            for i in range(max(0, n)):
                if i == 0 and tank:
                    tmpl = c.reinforce_tank_template
                else:
                    tmpl = reinforcement_template(int(self.rng.choice(REINFORCE_INFANTRY)),
                                                  int(self.rng.choice(REINFORCE_ARTILLERY)))
                self.spawn(side, tmpl, mode="auto")

    # ------------------------------------------------------------------ queries

    def unit(self, uid: int) -> UnitView:
        return UnitView(self, uid)

    def alive_ids(self, side: Optional[int] = None) -> np.ndarray:
        U = self.n_units
        m = self.alive[:U]
        if side is not None:
            m = m & (self.side[:U] == side)
        return np.flatnonzero(m)

    def alive_units(self, side: Optional[int] = None) -> list[UnitView]:
        return [UnitView(self, u) for u in self.alive_ids(side)]

    def units_at(self, loc: int, side: Optional[int] = None) -> list[UnitView]:
        ids = self.alive_ids(side)
        return [UnitView(self, u) for u in ids[self.loc[ids] == loc]]

    @property
    def units(self) -> list[UnitView]:
        return [UnitView(self, u) for u in range(self.n_units)]

    @property
    def battles(self) -> set[int]:
        """Provinces with an ongoing battle."""
        return set(np.flatnonzero(self.b_active).tolist())

    def counts(self, retreating: bool = True) -> np.ndarray:
        """(2, N) number of alive divisions per side per province."""
        U = self.n_units
        m = self.alive[:U] if retreating else self.alive[:U] & ~self.retreating[:U]
        s, l = self.side[:U][m], self.loc[:U][m]
        return np.bincount(s * self.n + l, minlength=2 * self.n).reshape(2, self.n)

    def capital(self, side: int) -> int:
        """Home capital, or the best VP the side still controls if it's lost."""
        key = self.control.tobytes()
        if key != self._cap_key:
            self._cap_val = [self._capital(s) for s in (0, 1)]
            self._cap_key = key
        return self._cap_val[side]

    def _capital(self, side: int) -> int:
        c = self.capital_home[side]
        if self.control[c] == side:
            return c
        own = self.control == side
        best = np.flatnonzero((self.vp > 0) & (self.owner == side) & own)
        if not best.size:
            best = np.flatnonzero(own)
        if not best.size:
            return c
        dist = np.hypot(*(self.centroid[best] - self.centroid[c]).T)
        order = np.lexsort((dist, -self.vp[best]))
        return int(best[order[0]])

    def is_hostile(self, u: int, j: int) -> bool:
        s = self.side[u]
        if self.control[j] != s:
            return True
        ids = self.alive_ids(1 - s)
        return bool((self.loc[ids] == j).any())

    def visible_mask(self, side: int) -> np.ndarray:
        if not self.cfg.fog_of_war:
            return np.ones(self.n, dtype=bool)
        v = np.zeros(self.n + 1, dtype=bool)
        v[:self.n] = self.control == side
        v[self.loc[self.alive_ids(side)]] = True
        for _ in range(self.cfg.vision_radius):
            v[:self.n] |= v[self.adj_all].any(1)
        return v[:self.n]

    def visible(self, side: int) -> set[int]:
        return set(np.flatnonzero(self.visible_mask(side)).tolist())

    def surrender_progress(self, side: int) -> float:
        mine = (self.owner == side) * self.vp
        tot = mine.sum()
        return float((mine * (self.control != side)).sum() / tot) if tot else 0.0

    def supply_ramp(self, ids: np.ndarray) -> np.ndarray:
        over = self.hoos[ids] - self.K.grace
        return np.clip(over / (self.K.oos_days * 24), 0.0, 1.0)

    def travel_km(self, i: int, j: int) -> float:
        return float(self.e_tkm[self.edge_id[i, j]])

    # ------------------------------------------------------------------ orders

    def order(self, u, action) -> None:
        """action: None (keep), 'hold', 'auto', or ('move', province_index)."""
        u = int(getattr(u, "uid", u))
        if action is None or not self.alive[u] or self.retreating[u]:
            return
        if action == "hold":
            self.auto[u] = False
            self._set_target(u, -1)
            self.paths[u] = []
        elif action == "auto":
            if not self.auto[u]:
                self.auto[u] = True
                self.front_dirty = True
        else:
            _, j = action
            if self.edge_id[self.loc[u], j] < 0:
                return
            if self.auto[u]:
                self.front_dirty = True
            self.auto[u] = False
            self.paths[u] = []
            if self.target[u] != j:
                self._set_target(u, j)

    def _set_target(self, u: int, j: int) -> None:
        if self.target[u] != j:
            self.progress[u] = 0.0
        self.target[u] = j

    # ------------------------------------------------------------------ main loop

    def step_hour(self) -> list[tuple]:
        self.events = []
        if self.capitulated is not None:
            return self.events
        while self.spawn_queue and self.spawn_queue[0][0] <= self.hour:
            _, side, tmpl = self.spawn_queue.pop(0)
            if (side, tmpl) in self.tmpl_id:
                self.spawn(side, tmpl, mode="auto")
        c = self.cfg
        if c.reinforcements and self.hour > 0 and self.hour % (24 * c.reinforce_interval_days) == 0:
            self._reinforce()

        self._update_battles()
        self._fight()
        self._move()
        self._recover()
        self._update_supply(emit=True)
        self._check_capitulation()

        from . import npfronts
        if self.front_dirty or self.hour - self.last_front_hour >= self.cfg.front_ai_interval:
            npfronts.run_front_ai(self)
        npfronts.advance_auto_paths(self)

        self.hour += 1
        return self.events

    # ------------------------------------------------------------------ battles

    def _can_fight(self, ids):
        return self.alive[ids] & (self.org[ids] > 0) & (self.hp[ids] > 0)

    def _update_battles(self) -> None:
        n, U = self.n, self.n_units
        alive, side, loc = self.alive[:U], self.side[:U], self.loc[:U]
        tgt, retr = self.target[:U], self.retreating[:U]
        can = alive & (self.org[:U] > 0) & (self.hp[:U] > 0)
        nr = alive & ~retr
        cnt_nr = np.bincount(side[nr] * n + loc[nr], minlength=2 * n).reshape(2, n)
        ts = np.where(tgt >= 0, tgt, 0)
        wanted = can & (tgt >= 0) & ~retr & (cnt_nr[1 - side, ts] > 0)

        ua, ud = self.u_att[:U], self.u_def[:U]
        uas = np.where(ua >= 0, ua, 0)
        drop = (ua >= 0) & ~(wanted & (tgt == ua) & (side == self.b_att_side[uas]))
        ua[drop], self.u_att_front[:U][drop] = -1, False
        drop = (ud >= 0) & ~(alive & (loc == ud) & ~retr)
        ud[drop], self.u_def_front[:U][drop] = -1, False

        was_active = self.b_active.copy()
        # join battles that were already running (as reserves)
        add = wanted & was_active[ts] & (ua != tgt) & (side == self.b_att_side[ts])
        ua[add], self.u_att_front[:U][add] = tgt[add], False
        add = nr & was_active[loc] & (side != self.b_att_side[loc]) & (ud != loc)
        ud[add], self.u_def_front[:U][add] = loc[add], False

        # new battles
        new = wanted & ~was_active[ts]
        if new.any():
            ids = np.flatnonzero(new)
            for L in np.unique(tgt[ids]):
                cand = ids[tgt[ids] == L]
                s = side[cand[0]]
                atts = cand[(side[cand] == s) & can[cand]]
                dfn = np.flatnonzero(nr & (loc == L) & (side != s) & can)
                self._start_battle(int(L), int(s), atts, dfn)

        # end battles with an empty side
        self._end_empty_battles()

    def _start_battle(self, L: int, s: int, atts: np.ndarray, dfn: np.ndarray) -> None:
        self.b_active[L] = True
        self.b_att_side[L], self.b_start[L], self.b_broke[L], self.b_rounds[L] = s, self.hour, 0, 0
        dirs = len(np.unique(self.loc[atts]))
        tt = self.terrain[L]
        bw = self.t_width[tt] + self.t_support[tt] * max(0, dirs - 1)
        for ids, field, front in ((atts, self.u_att, self.u_att_front), (dfn, self.u_def, self.u_def_front)):
            field[ids] = L
            w = self.T_width[self.tmpl[ids]]
            before = np.cumsum(w) - w           # initial deployment: fill in order up to width
            front[ids] = before < bw

    def _fighters(self) -> tuple[np.ndarray, np.ndarray]:
        U = self.n_units
        can = self._can_fight(np.arange(U))
        ua, ud = self.u_att[:U], self.u_def[:U]
        a = np.bincount(ua[can & (ua >= 0)], minlength=self.n) > 0
        d = np.bincount(ud[can & (ud >= 0)], minlength=self.n) > 0
        return a, d

    def _end_empty_battles(self) -> None:
        if not self.b_active.any():
            return
        a, d = self._fighters()
        end = self.b_active & ~(a & d)
        if not end.any():
            return
        for L in np.flatnonzero(end):
            s = int(self.b_att_side[L])
            if a[L] and not d[L]:
                self.events.append(("battle_won", s, int(L)))
            elif d[L] and not a[L] and self.b_broke[L] > 0:
                self.events.append(("battle_won", 1 - s, int(L)))
        U = self.n_units
        for field, front in ((self.u_att, self.u_att_front), (self.u_def, self.u_def_front)):
            f = field[:U]
            m = (f >= 0) & end[np.maximum(f, 0)]
            f[m], front[:U][m] = -1, False
        self.b_active &= ~end

    def _fight(self) -> None:
        if not self.b_active.any():
            return
        n, U, d, rng, K = self.n, self.n_units, self.cdef, self.rng, self.K
        ea = np.flatnonzero(self.alive[:U] & (self.u_att[:U] >= 0))
        ed = np.flatnonzero(self.alive[:U] & (self.u_def[:U] >= 0))
        na = len(ea)
        e_u = np.concatenate([ea, ed])
        e_b = np.concatenate([self.u_att[ea], self.u_def[ed]])
        e_r = np.concatenate([np.zeros(na, np.int64), np.ones(len(ed), np.int64)])
        e_front = np.concatenate([self.u_att_front[ea], self.u_def_front[ed]])
        tm = self.tmpl[e_u]
        width = self.T_width[tm]
        g = e_b * 2 + e_r                                   # (battle, side) group

        # battle width and attack directions
        dk = np.unique(e_b[:na] * n + self.loc[ea])
        dirs = np.bincount(dk // n, minlength=n)
        tt = self.terrain
        bw = self.t_width[tt] + self.t_support[tt] * np.maximum(0, dirs - 1)
        adirs = np.maximum(1, dirs)

        # 1. reinforcement from reserves
        can = self._can_fight(e_u)
        fw = np.bincount(g[e_front], weights=width[e_front], minlength=2 * n)
        cand = np.flatnonzero(~e_front & can & (self.b_rounds[e_b] > 0))
        if cand.size:
            lucky = cand[rng.random(cand.size) < d.reinforce_chance]
            for c in lucky:
                if fw[g[c]] < bw[e_b[c]]:
                    e_front[c] = True
                    fw[g[c]] += width[c]
            self.u_att_front[ea] = e_front[:na]
            self.u_def_front[ed] = e_front[na:]

        # 2. per-division modifiers and side factors
        atk_mod, def_mod = self._mods(e_u, e_b, e_r)
        nf = np.bincount(g[e_front], minlength=2 * n)
        bwg, adg = np.repeat(bw, 2), np.repeat(adirs, 2)
        over = (fw > bwg) & (bwg > 0)
        wp = np.where(over, np.maximum(d.combat_over_width_penalty * (fw - bwg) / np.where(bwg > 0, bwg, 1),
                                       d.combat_over_width_penalty_max), 0.0)
        limit = d.combat_stacking_start + d.combat_stacking_extra * np.maximum(0, adg - 1)
        sp = d.combat_stacking_penalty * np.maximum(0, nf - limit)
        side_f = np.maximum(d.min_combat_factor, (1 + wp) * (1 + sp))   # attack and defense factor

        # 3. defenses for this hour
        F = np.flatnonzero(e_front & can)
        defenses = np.zeros(len(e_u), np.int64)
        stat = np.where(e_r[F] == 0, self.T_bt[tm[F]], self.T_def[tm[F]])
        defenses[F] = random_round(stat * side_f[g[F]] * def_mod[F] / 10.0, rng)

        # 4. targeting: pairs (attacker entry, target entry) in the same battle
        Fb, Fr = e_b[F], e_r[F]
        pa, pt = np.nonzero((Fb[:, None] == Fb[None, :]) & (Fr[:, None] != Fr[None, :]))
        if pa.size:
            A, Tg = F[pa], F[pt]
            o = np.lexsort((rng.random(A.size), A))         # shuffled engagement order
            A, Tg = A[o], Tg[o]
            wT = width[Tg]
            first = np.r_[True, A[1:] != A[:-1]]
            gs = np.maximum.accumulate(np.where(first, np.arange(A.size), 0))
            cum = np.cumsum(wT)
            before = cum - wT - (cum[gs] - wT[gs])
            eng = before < d.engagement_width_mult * width[A]
            tA, tT = tm[A], tm[Tg]
            uT = e_u[Tg]
            h = self.T_hard[tT]
            score = (self.T_sa[tA] * (1 - h) + d.hard_attack_priority_weight * self.T_ha[tA] * h)
            score = score * np.where(self.T_armor[tT] > self.T_pierce[tA], d.unpierced_priority_mult, 1.0)
            score = score * (2.0 - self.org[uT] / self.T_org[tT])
            sel = np.flatnonzero(eng)
            o2 = sel[np.lexsort((sel, -score[sel], A[sel]))]
            prim = np.zeros(A.size, bool)
            prim[o2[np.r_[True, A[o2][1:] != A[o2][:-1]]]] = True
            coord = min(d.max_coordinated_share, d.damage_split_on_first_target)
            totw = np.bincount(A[eng], weights=wT[eng], minlength=len(e_u))
            share = np.where(eng, (1 - coord) * wT / np.maximum(totw[A], 1e-9), 0.0) + prim * coord
            frac = self.hp[e_u[A]] / self.T_hp[tA]
            step = d.strength_output_step
            out_f = np.where(frac >= 1, 1.0, np.maximum(step, np.floor(frac / step + 1e-9) * step))
            blended = self.T_sa[tA] * (1 - h) + self.T_ha[tA] * h
            n_att = random_round(blended * share * side_f[g[A]] * atk_mod[A] * out_f / 10.0, rng)

            # 5. resolve hits: attacks on a target in random order use up its defenses
            rec = np.repeat(np.arange(A.size), n_att)
            if rec.size:
                rt = Tg[rec]
                o3 = np.lexsort((rng.random(rec.size), rt))
                rec, rt = rec[o3], rt[o3]
                first = np.r_[True, rt[1:] != rt[:-1]]
                gs = np.maximum.accumulate(np.where(first, np.arange(rec.size), 0))
                rank = np.arange(rec.size) - gs
                p = np.where(rank < defenses[rt], 1 - d.base_chance_to_avoid_hit / 100.0,
                             1 - d.chance_to_avoid_hit_at_no_def / 100.0)
                hit = rec[rng.random(rec.size) < p]
                if hit.size:
                    aT, tTh = tA[hit], tT[hit]
                    mult = d.damage_scale * self._armor_factor(self.T_pierce[aT], self.T_armor[tTh])
                    aar = self.T_armor[aT]
                    org_die = np.where((aar > 0) & (aar > self.T_pierce[tTh]),
                                       d.org_armor_on_soft_dice_size, d.org_dice_size)
                    hp_d = rng.integers(1, d.str_dice_size + 1, hit.size) * d.str_damage_modifier * mult
                    org_d = rng.integers(1, org_die + 1) * d.org_damage_modifier * mult
                    victim = uT[hit]
                    self.hp[:U] = np.maximum(0.0, self.hp[:U] - np.bincount(victim, hp_d, minlength=U))
                    self.org[:U] = np.maximum(0.0, self.org[:U] - np.bincount(victim, org_d, minlength=U))

        self.b_rounds[self.b_active] += 1

        # 6. broken frontline divisions leave the battle
        broke = e_front & ((self.org[e_u] <= 0) | (self.hp[e_u] <= 0))
        if broke.any():
            ia = np.flatnonzero(broke[:na])
            idf = np.flatnonzero(broke[na:]) + na
            np.add.at(self.b_broke, e_b[ia], 1)
            att_out, def_out = e_u[ia], e_u[idf]
            def_side = self.b_att_side[e_b[idf]]
            self.u_att[att_out], self.u_att_front[att_out] = -1, False
            self.u_def[def_out], self.u_def_front[def_out] = -1, False
            for u in att_out:
                if not self.alive[u]:
                    continue
                if self.hp[u] <= 0:
                    self._destroy(u, by=1 - self.side[u])
                else:                     # broken attacker: stop the attack, stay put
                    self._set_target(u, -1)
                    self.paths[u] = []
            for u, by in zip(def_out, def_side):
                if not self.alive[u]:
                    continue
                if self.hp[u] <= 0:
                    self._destroy(u, by=int(by))
                else:
                    self._start_retreat(u)
        self._end_empty_battles()

    def _armor_factor(self, piercing: np.ndarray, armor: np.ndarray) -> np.ndarray:
        d = self.cdef
        thr, val = d.piercing_thresholds, d.piercing_threshold_damage_values
        ratio = np.where(armor > 0, piercing / np.where(armor > 0, armor, 1.0), np.inf)
        res = np.full(ratio.shape, float(val[-1]))
        done = np.zeros(ratio.shape, bool)
        for i, t in enumerate(thr):
            m = ~done & (ratio >= t)
            if d.piercing_interpolate and i > 0:
                w = (ratio - t) / (thr[i - 1] - t)
                res = np.where(m, val[i] + w * (val[i - 1] - val[i]), res)
            else:
                res[m] = val[i]
            done |= m
        return np.where(armor > 0, res, 1.0)

    def _mods(self, e_u, e_b, e_r) -> tuple[np.ndarray, np.ndarray]:
        """Per-division attack/defense multipliers for this hour (see sim._set_mods)."""
        K = self.K
        tm = self.tmpl[e_u]
        tb = self.terrain[e_b]
        mk = self.mod_of_terrain[tb]
        att = e_r == 0
        TA, TD = self.T_mods[tm, mk, ATK], self.T_mods[tm, mk, DEF]
        eid = self.edge_id[self.loc[e_u], e_b]
        ok = att & (eid >= 0)
        es = np.maximum(eid, 0)
        sea = ok & self.e_sea[es]
        riv = np.where(ok & ~sea, self.e_river[es], 0)
        atk = TA + np.where(att, self.t_attack[tb], 0.0)
        atk = atk + np.where(sea, K.river_atk[2] + self.T_mods[tm, self.MOD_AMPH, ATK], 0.0)
        atk = atk + np.where(riv > 0, K.river_atk[riv] + self.T_mods[tm, self.MOD_RIVER, ATK], 0.0)
        any_river = np.bincount(e_b[sea | (riv > 0)], minlength=self.n) > 0
        dfn = TD + np.where(att, 0.0, self.entrench[e_u] * K.dig_in
                            + np.where(any_river[e_b], self.T_mods[tm, self.MOD_RIVER, DEF], 0.0))
        ramp = self.supply_ramp(e_u)
        atk = atk + ramp * np.where(att, K.lack_att_att, K.lack_def_att)
        dfn = dfn + ramp * np.where(att, K.lack_att_def, K.lack_def_def)
        enc = ~self.supplied[self.side[e_u], self.loc[e_u]]
        atk = atk + enc * K.encircled
        dfn = dfn + enc * K.encircled
        return np.maximum(0.01, 1 + atk), np.maximum(0.01, 1 + dfn)

    # ------------------------------------------------------------------ retreat / destroy

    def _retreat_target(self, u: int) -> int:
        s = self.side[u]
        nb = self.nbr[self.loc[u]]
        nb = nb[nb < self.n]
        enemy = self.counts()[1 - s, nb] > 0
        ok = (self.control[nb] == s) & ~enemy
        if not ok.any():
            return -1
        nb = nb[ok]
        c = self.centroid[self.capital(s)]
        dist = np.hypot(*(self.centroid[nb] - c).T)
        k = np.lexsort((dist, ~self.supplied[s, nb], self.b_active[nb]))[0]
        return int(nb[k])

    def _start_retreat(self, u: int) -> None:
        j = self._retreat_target(u)
        if j < 0:
            self._destroy(u, by=1 - self.side[u])     # nowhere to go: shattered
            return
        self.retreating[u] = True
        self.org[u] = 0.0
        self.paths[u] = []
        self._set_target(u, j)

    def _destroy(self, u: int, by: int) -> None:
        if not self.alive[u]:
            return
        enc = not self.supplied[self.side[u], self.loc[u]]
        self.alive[u] = False
        self.u_att[u] = self.u_def[u] = -1
        self.u_att_front[u] = self.u_def_front[u] = False
        self.events.append(("division_destroyed", int(by), int(u), bool(enc)))
        if enc:
            self.events.append(("encircled_destroyed", int(by), 1))
        self.front_dirty = True

    # ------------------------------------------------------------------ movement

    def _speeds(self, ids: np.ndarray, j: np.ndarray, eid: np.ndarray) -> np.ndarray:
        """km/h of divisions `ids` towards adjacent provinces `j` (see sim._speed)."""
        K = self.K
        tm = self.tmpl[ids]
        s = self.side[ids]
        mod = K.infra_speed * (5 - self.infra[j])
        riv, sea = self.e_river[eid], self.e_sea[eid]
        big = (riv == 2) | sea
        crossing = (riv > 0) | sea
        mod = mod + np.where(crossing, np.where(big, K.river_speed_large, K.river_speed)
                             + self.T_mods[tm, self.MOD_RIVER, MOV], 0.0)
        mod = mod + self.T_mods[tm, self.mod_of_terrain[self.terrain[j]], MOV]
        mod = mod + self.supply_ramp(ids) * K.oos_speed
        hostile = (self.control[j] != s) | (self.counts()[1 - s, j] > 0)
        frac = self.org[ids] / self.T_org[tm]
        low = np.where(frac < K.low_org, K.zero_org_move * (1 - frac / K.low_org), 0.0)
        mod = mod + np.where(self.retreating[ids], K.retreat_speed,
                             np.where(hostile, low, np.where(self.u_def[ids] >= 0, K.withdraw_speed, 0.0)))
        return self.T_speed[tm] * np.maximum(0.1, 1 + mod)

    def _move(self) -> None:
        U = self.n_units
        ids = np.flatnonzero(self.alive[:U] & (self.target[:U] >= 0))
        if not ids.size:
            return
        j = self.target[ids]
        eid = self.edge_id[self.loc[ids], j]
        bad = eid < 0
        if bad.any():                       # target no longer adjacent: drop the order
            self.target[ids[bad]] = -1
            ids, j, eid = ids[~bad], j[~bad], eid[~bad]
        need = self.e_tkm[eid]
        step = self._speeds(ids, j, eid)
        attacking = self.u_att[ids] >= 0
        prog = self.progress[ids] + np.where(attacking, step * self.K.combat_move, step)
        # ASSUMPTION (as sim.py): attackers creep forward but can't enter until the battle is won
        prog = np.where(attacking, np.minimum(prog, need * 0.99), prog)
        self.progress[ids] = prog
        arr = ids[~attacking & (prog >= need)]
        if not arr.size:
            return
        for u in self.rng.permutation(arr):
            if not self.alive[u] or self.target[u] < 0:
                continue
            jj = int(self.target[u])
            s = self.side[u]
            others = self.alive_ids(1 - s)
            if ((self.loc[others] == jj) & ~self.retreating[others]).any():
                self.progress[u] = self.e_tkm[self.edge_id[self.loc[u], jj]] * 0.99   # blocked
                continue
            if self.retreating[u] and self.control[jj] != s:
                nxt = self._retreat_target(u)
                if nxt < 0:
                    self._destroy(u, by=1 - s)
                else:
                    self._set_target(u, nxt)
                continue
            self._arrive(u, jj)

    def _arrive(self, u: int, j: int) -> None:
        s = self.side[u]
        if self.control[j] != s:
            self._capture(s, j)
            self.org[u] = max(0.0, self.org[u] - self.T_org[self.tmpl[u]] * self.K.org_loss_conquer)
        self.loc[u] = j
        self.entrench[u] = 0.0
        self.progress[u] = 0.0
        self.target[u] = -1
        if self.retreating[u]:
            self.retreating[u] = False
            self.front_dirty = True
        if self.paths[u]:
            self.target[u] = self.paths[u].pop(0)

    def _capture(self, side: int, j: int) -> None:
        loser = int(self.control[j])
        pocket = self.pocket[loser, j]
        if pocket >= 0:
            ids = self.alive_ids(loser)
            n_in = int((self.pocket[loser, self.loc[ids]] == pocket).sum())
            if n_in:
                self.events.append(("pocket_shrunk", side, n_in))
        self.control[j] = side
        self.events.append(("capture", side, j, int(self.vp[j])))
        # loser units still in j are retreating: they finish leaving if their
        # destination is still theirs, else they're overrun (as sim.py)
        ids = self.alive_ids(loser)
        for v in ids[self.loc[ids] == j]:
            t = self.target[v]
            dest = t if t >= 0 and self.control[t] == loser else self._retreat_target(v)
            if dest < 0:
                self._destroy(v, by=side)
            else:
                self.loc[v], self.target[v], self.progress[v] = dest, -1, 0.0
                self.paths[v] = []
                self.retreating[v], self.entrench[v] = False, 0.0
        self.front_dirty = True

    # ------------------------------------------------------------------ recovery

    def _recover(self) -> None:
        K, U = self.K, self.n_units
        ids = self.alive_ids()
        if not ids.size:
            return
        tm = self.tmpl[ids]
        max_org = self.T_org[tm]
        ramp = self.supply_ramp(ids)
        org_cap = max_org * (1 - (1 - K.supply_org_cap) * ramp)
        in_battle = (self.u_att[ids] >= 0) | (self.u_def[ids] >= 0)
        retr = self.retreating[ids]
        has_t = self.target[ids] >= 0
        moving = has_t & ~in_battle & ~retr
        idle = ~retr & ~has_t & ~in_battle
        org = self.org[ids]
        org = np.where(moving, np.maximum(0.0, org + K.move_org), org)
        frac = org / max_org
        mult = 1.0 + np.where(frac < K.faster_lvl, K.faster_mult, np.where(frac > K.slower_lvl, K.slower_mult, 0.0))
        mult = mult * (1 - K.infra_org * (5 - self.infra[self.loc[ids]]) / 5)
        mult = mult * (1 + ramp * K.oos_morale)
        regen = np.minimum(org_cap, org + self.T_recovery[tm] * self.cfg.org_regain_scale * mult)
        org = np.where(idle, regen, org)
        self.org[ids] = np.minimum(org, org_cap)
        hp = self.hp[ids]
        heal = idle & (ramp == 0) & (self.hoos[ids] == 0)
        hp = np.where(heal, np.minimum(self.T_hp[tm], hp + self.T_hp[tm] * self.cfg.reinforce_rate_per_hour), hp)
        dig = ~has_t & ~retr
        self.entrench[ids] = np.where(dig, np.minimum(self.T_maxent[tm], self.entrench[ids] + K.digin_per_hour),
                                      self.entrench[ids])
        hp = hp - np.where(ramp > 0, self.T_hp[tm] * K.oos_attrition * self.cfg.attrition_scale * ramp / 24, 0.0)
        dead = (ramp > 0) & (hp <= 0)
        self.hp[ids] = np.maximum(hp, 0.0)
        for u in ids[dead]:
            self._destroy(u, by=1 - self.side[u])

    # ------------------------------------------------------------------ supply

    def _reach(self, side: int, start: int) -> np.ndarray:
        own = self.control == side
        r = np.zeros(self.n + 1, dtype=bool)
        if own[start]:
            r[start] = True
            while True:
                new = r[self.nbr].any(1) & own & ~r[:self.n]
                if not new.any():
                    break
                r[:self.n] |= new
        return r[:self.n]

    def _label(self, mask: np.ndarray) -> np.ndarray:
        """Connected components of `mask` over passable borders; -1 outside."""
        n = self.n
        big = n + 1
        lab = np.where(mask, np.arange(n), big)
        while True:
            lp = np.append(lab, big)
            new = np.where(mask, np.minimum(lab, lp[self.nbr].min(1)), big)
            if np.array_equal(new, lab):
                break
            lab = new
        out = np.full(n, -1, dtype=np.int64)
        roots = np.unique(lab[mask])
        out[mask] = np.searchsorted(roots, lab[mask])
        return out

    def _update_supply(self, emit: bool) -> None:
        """Supply = connected to the capital through own-controlled provinces."""
        key = self.control.tobytes()
        if key != self._supply_key:
            for side in (0, 1):
                self.supplied[side] = self._reach(side, self.capital(side))
                self.pocket[side] = self._label((self.control == side) & ~self.supplied[side])
            self._supply_key = key
        ids = self.alive_ids()
        sup = self.supplied[self.side[ids], self.loc[ids]]
        self.hoos[ids] = np.where(sup, 0, self.hoos[ids] + 1)
        enc = np.zeros(self.n_units, dtype=bool)
        enc[ids] = ~sup
        if emit:
            new = enc & ~self.prev_enc[:self.n_units]
            if new.any():
                by = np.bincount(1 - self.side[:self.n_units][new], minlength=2)
                for s in (0, 1):
                    if by[s]:
                        self.events.append(("encircled", s, int(by[s])))
        self.prev_enc[:self.n_units] = enc

    def _check_capitulation(self) -> None:
        if self.hour < self.K.surrender_min_hours:
            return
        for side in (0, 1):
            if self.surrender_progress(side) >= self.K.surrender_limit:
                self.capitulated = side
                self.events.append(("capitulation", 1 - side, side))
                return
