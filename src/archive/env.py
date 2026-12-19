"""Two-player environment with per-division actions (PettingZoo Parallel API shape).

    env = Hoi4MicroEnv()
    obs, infos = env.reset(seed=0)
    while env.agents:
        actions = {a: policy(obs[a]) for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)

Pure Python (no numpy needed): observations are nested lists, ready for
np.asarray. Agents are "west" (side 0) and "east" (side 1).

Actions: one int per division slot (`max_divisions` slots per side).
    0  NOOP   keep the current order
    1  HOLD   stop and stay (division becomes manually controlled)
    2  AUTO   hand the division to the front-line AI
    3+k MOVE  move/attack into the k-th neighbor of the division's province
              (env.neighbors[province], ordered by province id)
Invalid actions are masked in obs["action_mask"]; an invalid action is treated
as NOOP.

Rewards (see RewardConfig): +1 battle won, +10 province captured, +100 VP
province captured, +25 per enemy division newly encircled, +25 per enemy
division in a pocket that loses a province, +25 per encircled enemy division
destroyed, +300 enemy capitulation.
The winner is paid for a capture only the first time it takes that tile in an
episode. The loser of every event gets the same amount negated, every time
(losing a tile you already lost once still costs -10).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..gamedata import LAND_TERRAINS, GameData, load_game_data
from .sim import SimConfig, World
from . import fronts

AGENTS = ("west", "east")
NOOP, HOLD, AUTO, MOVE0 = 0, 1, 2, 3


@dataclass
class RewardConfig:
    battle_won: float = 1.0
    capture: float = 10.0
    capture_vp: float = 100.0            # instead of `capture` for a VP province
    encircled_per_division: float = 25.0
    pocket_shrunk_per_division: float = 25.0
    encircled_destroyed_per_division: float = 25.0
    capitulation: float = 300.0
    capture_once_per_tile: bool = True   # winner paid only for its first capture of each tile
    loser_penalty: bool = True           # loser of each event gets -reward, every time
    zero_sum: bool = False               # True: each side also gets minus the other's reward


@dataclass
class EnvConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    hours_per_step: int = 1
    max_divisions: int = 48              # action/observation slots per side


def reward_terms(e: tuple, rc: RewardConfig, captured: list[set[int]]):
    """Yield (side, breakdown key, reward) for one sim event.

    Every rewarded event has a winner (e[1]) and a loser (the other side).
    `captured[side]` is the set of tiles that side has already been paid for;
    it is updated here.
    """
    kind, winner = e[0], e[1]
    paid = True
    if kind == "battle_won":
        r = rc.battle_won
    elif kind == "capture":
        kind = "capture_vp" if e[3] else "capture"
        r = rc.capture_vp if e[3] else rc.capture
        if rc.capture_once_per_tile:
            paid = e[2] not in captured[winner]
            captured[winner].add(e[2])
    elif kind == "encircled":
        r = rc.encircled_per_division * e[2]
    elif kind == "pocket_shrunk":
        r = rc.pocket_shrunk_per_division * e[2]
    elif kind == "encircled_destroyed":
        r = rc.encircled_destroyed_per_division * e[2]
    elif kind == "capitulation":
        r = rc.capitulation
    else:
        return
    if paid:
        yield winner, kind, r
    if rc.loser_penalty:
        yield 1 - winner, "lost_" + kind, -r


PROVINCE_FEATURES = (
    [f"terrain_{t}" for t in LAND_TERRAINS] +
    ["infra", "vp", "my_capital", "enemy_capital", "owned_by_me", "controlled_by_me",
     "visible", "front", "in_my_supply", "enemy_pocket",
     "my_divisions", "my_org", "my_hp", "my_entrench",
     "enemy_divisions", "enemy_org", "enemy_hp",
     "battle", "i_attack_here", "i_defend_here"]
)
DIVISION_FEATURES = (
    "valid", "org", "hp", "entrench", "moving", "progress", "retreating",
    "attacking", "defending", "auto", "out_of_supply", "supply_penalty",
    "width", "speed", "soft_attack", "defense", "breakthrough",
)
GLOBAL_FEATURES = ("time", "my_surrender_progress", "enemy_surrender_progress",
                   "my_divisions", "enemy_divisions_visible", "my_controlled", "enemy_controlled")


class Hoi4MicroEnv:
    metadata = {"name": "hoi4_micro_v0"}

    def __init__(self, config: Optional[EnvConfig] = None, data: Optional[GameData] = None):
        self.cfg = config or EnvConfig()
        self.world = World(data or load_game_data(), self.cfg.sim)
        w = self.world
        self.possible_agents = list(AGENTS)
        self.agents: list[str] = []
        self.n_provinces = w.n
        self.province_ids = list(w.pids)
        self.neighbors = [list(m) for m in w.moves]           # action k -> neighbors[loc][k]
        self.max_neighbors = w.max_moves
        self.n_actions = MOVE0 + self.max_neighbors
        # static edge list: (i, j, river 0/1/2, kind) with i < j, local indices
        self.edges = sorted({(min(i, j), max(i, j), r, k)
                             for i in range(w.n) for j, _, r, k in w.adj[i]})
        self.province_features = PROVINCE_FEATURES
        self.division_features = DIVISION_FEATURES
        self.global_features = GLOBAL_FEATURES

    # ------------------------------------------------------------------ API

    def reset(self, seed: Optional[int] = None, options=None):
        self.world.reset(seed)
        self.agents = list(self.possible_agents)
        self._captured: list[set[int]] = [set(), set()]   # tiles each side has been paid for
        self._check_slots()
        obs = {a: self.observe(a) for a in self.agents}
        return obs, {a: {} for a in self.agents}

    def step(self, actions: dict):
        w = self.world
        for a, acts in actions.items():
            side = AGENTS.index(a)
            if acts is None:
                continue
            by_slot = {u.slot: u for u in w.alive_units(side)}
            for slot, act in enumerate(acts):
                u = by_slot.get(slot)
                if u is None or act == NOOP:
                    continue
                w.order(u, self._decode(u, int(act)))

        rewards = {a: 0.0 for a in self.agents}
        breakdown = {a: {} for a in self.agents}
        events = []
        for _ in range(self.cfg.hours_per_step):
            ev = w.step_hour()
            events += ev
            for e in ev:
                for side, key, r in self._reward(e):
                    a = AGENTS[side]
                    if a not in rewards:
                        continue
                    rewards[a] += r
                    breakdown[a][key] = breakdown[a].get(key, 0.0) + r
            if w.capitulated is not None or w.hour >= self.cfg.sim.max_hours:
                break
        if self.cfg.rewards.zero_sum:
            r0, r1 = rewards["west"], rewards["east"]
            rewards = {"west": r0 - r1, "east": r1 - r0}

        self._check_slots()
        done = w.capitulated is not None
        trunc = not done and w.hour >= self.cfg.sim.max_hours
        terms = {a: done for a in self.agents}
        truncs = {a: trunc for a in self.agents}
        obs = {a: self.observe(a) for a in self.agents}
        infos = {a: {"reward_breakdown": breakdown[a], "events": events, "hour": w.hour}
                 for a in self.agents}
        if done or trunc:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    # ------------------------------------------------------------------ helpers

    def _check_slots(self) -> None:
        for side in (0, 1):
            for u in self.world.alive_units(side):
                if u.slot >= self.cfg.max_divisions:
                    raise RuntimeError(f"more than max_divisions={self.cfg.max_divisions} divisions")

    def _decode(self, u, act: int):
        if act == HOLD:
            return "hold"
        if act == AUTO:
            return "auto"
        k = act - MOVE0
        nb = self.world.moves[u.loc]
        if 0 <= k < len(nb) and self._move_ok(u, nb[k]):
            return ("move", nb[k])
        return None

    def _move_ok(self, u, j: int) -> bool:
        return not (self.world.is_hostile(u, j) and u.org <= 0)

    def _reward(self, e: tuple):
        return reward_terms(e, self.cfg.rewards, self._captured)

    # ------------------------------------------------------------------ observation

    def observe(self, agent: str) -> dict:
        w = self.world
        me = AGENTS.index(agent)
        en = 1 - me
        vis = w.visible(me)
        front = fronts.front_provinces(w, me)
        my_cap, en_cap = w.capital(me), w.capital(en)
        sup = w.supplied[me]
        en_pocket = w.pocket_of[en]

        mine = [[] for _ in range(w.n)]
        theirs = [[] for _ in range(w.n)]
        for u in w.alive_units():
            (mine if u.side == me else theirs)[u.loc].append(u)
        attack_by = {}
        defending, attacking = set(), set()
        for loc, mb in w.battles.items():
            attack_by[loc] = mb.attacker_side
            for u in mb.battle.attacker.frontline + mb.battle.attacker.reserves:
                attacking.add(u.uid)
            for u in mb.battle.defender.frontline + mb.battle.defender.reserves:
                defending.add(u.uid)

        prov = []
        for i in range(w.n):
            row = [1.0 if w.terrain[i] == t else 0.0 for t in LAND_TERRAINS]
            mu, eu = mine[i], theirs[i] if i in vis else []
            row += [
                w.infra[i] / 5.0, w.vp[i] / 100.0,
                float(i == my_cap), float(i == en_cap),
                float(w.owner[i] == me), float(w.control[i] == me),
                float(i in vis), float(i in front), float(i in sup),
                float(i in en_pocket and i in vis),
                len(mu) / 5.0,
                sum(u.org for u in mu) / max(1e-6, sum(u.max_org for u in mu)) if mu else 0.0,
                sum(u.hp for u in mu) / max(1e-6, sum(u.max_hp for u in mu)) if mu else 0.0,
                max((u.entrench for u in mu), default=0.0) / 10.0,
                len(eu) / 5.0,
                sum(u.org for u in eu) / max(1e-6, sum(u.max_org for u in eu)) if eu else 0.0,
                sum(u.hp for u in eu) / max(1e-6, sum(u.max_hp for u in eu)) if eu else 0.0,
                float(i in attack_by and i in vis),
                float(attack_by.get(i) == me),
                float(attack_by.get(i) == en),
            ]
            prov.append(row)

        nd, A = self.cfg.max_divisions, self.n_actions
        div = [[0.0] * len(DIVISION_FEATURES) for _ in range(nd)]
        loc = [-1] * nd
        target = [-1] * nd
        mask = [[1] + [0] * (A - 1) for _ in range(nd)]
        for u in w.alive_units(me):
            s = u.slot
            st = u.stats
            need = w.travel_km(u.loc, u.target) if u.target is not None else 1.0
            div[s] = [
                1.0, u.org / u.max_org if u.max_org else 0.0, u.hp / u.max_hp,
                u.entrench / max(1e-6, st.max_entrenchment),
                float(u.target is not None), min(1.0, u.progress / need) if need else 0.0,
                float(u.retreating), float(u.uid in attacking), float(u.uid in defending),
                float(u.mode == "auto"), float(u.hours_out_of_supply > 0), w._supply_ramp(u),
                st.width / 20.0, st.speed / 10.0, st.soft_attack / 100.0,
                st.defense / 200.0, st.breakthrough / 100.0,
            ]
            loc[s] = u.loc
            target[s] = u.target if u.target is not None else -1
            if u.retreating:
                continue
            m = mask[s]
            m[HOLD] = m[AUTO] = 1
            for k, j in enumerate(w.moves[u.loc]):
                if self._move_ok(u, j):
                    m[MOVE0 + k] = 1

        n_en_vis = sum(1 for u in w.alive_units(en) if u.loc in vis)
        glob = [w.hour / max(1, self.cfg.sim.max_hours),
                w.surrender_progress(me), w.surrender_progress(en),
                len(w.alive_units(me)) / 40.0, n_en_vis / 40.0,
                w.control.count(me) / w.n, w.control.count(en) / w.n]
        return {"province": prov, "division": div, "division_loc": loc,
                "division_target": target, "action_mask": mask, "global": glob}

    # ------------------------------------------------------------------ misc

    def render(self, path: str) -> str:
        from ..render import render_png
        return render_png(self.world, path)
