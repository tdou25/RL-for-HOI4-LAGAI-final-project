"""Graph-shaped two-player environment on the NumPy simulator (src/npsim.py).

    from src.npenv import GraphEnv
    env = GraphEnv()
    g = env.graph                        # static graph, same for every step and game
    obs, infos = env.reset(seed=0)
    while env.agents:
        actions = {a: policy(obs[a], g) for a in env.agents}   # (D,) int arrays
        obs, rewards, terms, truncs, infos = env.step(actions)

Same game, actions and rewards as the original list-based env (src/archive/env.py) (PettingZoo Parallel API
shape), but observations are numpy arrays laid out for a graph neural network.
N = 384 provinces, E = directed passable borders (both directions), K = max
neighbours, D = `max_divisions` slots per side, A = 3 + K actions.

Static, in `env.graph` (computed once):
    edge_index      (2, E) int64     source, destination province of each edge
    static_edge     (E, len(EDGE_STATIC_FEATURES)) float32
    static_node     (N, len(NODE_STATIC_FEATURES)) float32
    neighbor_table  (N, K) int64     move action 3+k from province i goes to
                                     neighbor_table[i, k]; -1 = padding
    neighbor_edge   (N, K) int64     edge id of that move; -1 = padding
    province_ids    (N,)   int64     game province id per index

Per step, per agent (from that agent's point of view, so one network can
play both sides):
    node            (N, len(NODE_FEATURES)) float32
    edge            (E, len(EDGE_FEATURES)) float32
    division        (D, len(DIVISION_FEATURES)) float32   row 0 "valid" = slot in use
    division_loc    (D,) int64   province index, -1 for empty slots
    division_target (D,) int64   province being moved into, -1 for none
    action_mask     (D, A) bool
    global          (len(GLOBAL_FEATURES),) float32

Fog of war: enemy numbers are zero outside `visible`. The enemy_seen_*
features remember the last sighting of each province (age in units of
`memory_hours`, 1 = never seen or older).

`VecGraphEnv` runs several games and stacks everything on a leading batch axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .gamedata import LAND_TERRAINS, GameData, load_game_data
from .npsim import SimConfig, World
from .npfronts import front_mask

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



NODE_STATIC_FEATURES = tuple(f"terrain_{t}" for t in LAND_TERRAINS) + (
    "infra", "vp", "combat_width", "movement_cost", "degree")
EDGE_STATIC_FEATURES = ("small_river", "large_river", "sea_crossing", "distance", "travel_cost")
NODE_FEATURES = (
    "owned_by_me", "controlled_by_me", "my_capital", "enemy_capital", "visible", "front",
    "in_my_supply", "enemy_pocket",
    "my_divisions", "my_org", "my_hp", "my_entrench",
    "enemy_divisions", "enemy_org", "enemy_hp",
    "battle", "i_attack_here", "i_defend_here",
    "enemy_seen_age", "enemy_seen_divisions", "enemy_seen_org",
)
EDGE_FEATURES = ("front", "my_attack", "enemy_attack", "my_moving", "my_progress")
DIVISION_FEATURES = (
    "valid", "org", "hp", "entrench", "moving", "progress", "retreating",
    "attacking", "defending", "frontline", "auto", "out_of_supply", "supply_penalty",
    "width", "speed", "soft_attack", "hard_attack", "defense", "breakthrough",
    "armor", "piercing", "hardness",
)
GLOBAL_FEATURES = ("time", "my_surrender_progress", "enemy_surrender_progress",
                   "my_divisions", "enemy_divisions_visible", "my_controlled", "enemy_controlled")

F32 = np.float32


@dataclass
class GraphEnvConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    hours_per_step: int = 1
    max_divisions: int = 100             # action/observation slots per side
    memory_hours: float = 168.0          # enemy_seen_age = hours since last seen / this, capped at 1
    include_static: bool = False         # also put env.graph's arrays in every observation


class GraphEnv:
    metadata = {"name": "hoi4_micro_graph_v0"}

    def __init__(self, config: Optional[GraphEnvConfig] = None, data: Optional[GameData] = None):
        self.cfg = config or GraphEnvConfig()
        sc = self.cfg.sim
        if sc.reinforcements and sc.reinforce_cap > self.cfg.max_divisions:
            raise ValueError(f"reinforce_cap={sc.reinforce_cap} > max_divisions={self.cfg.max_divisions}")
        self.world = w = World(data or load_game_data(), self.cfg.sim)
        self.possible_agents = list(AGENTS)
        self.agents: list[str] = []
        self.n_provinces = w.n
        self.n_edges = w.n_edges
        self.max_neighbors = w.max_moves
        self.n_actions = MOVE0 + self.max_neighbors
        self.node_features, self.edge_features = NODE_FEATURES, EDGE_FEATURES
        self.division_features, self.global_features = DIVISION_FEATURES, GLOBAL_FEATURES
        self.node_static_features, self.edge_static_features = NODE_STATIC_FEATURES, EDGE_STATIC_FEATURES
        self.graph = self._static_graph()
        self.neighbors = [list(m) for m in w.moves]      # list form, for scripted policies

    def _static_graph(self) -> dict:
        w = self.world
        tn = np.array(w.terrain_name)
        node = np.zeros((w.n, len(NODE_STATIC_FEATURES)), F32)
        for k, t in enumerate(LAND_TERRAINS):
            node[:, k] = tn == t
        o = len(LAND_TERRAINS)
        node[:, o] = w.infra / 5.0
        node[:, o + 1] = w.vp / 100.0
        node[:, o + 2] = w.t_width[w.terrain] / 100.0
        node[:, o + 3] = w.t_move_cost[w.terrain]
        node[:, o + 4] = w.degree / w.max_moves
        edge = np.stack([w.e_river == 1, w.e_river == 2, w.e_sea,
                         w.e_km / 100.0, w.e_tkm / 100.0], 1).astype(F32)
        nt = np.where(w.nbr_valid, w.nbr, -1)
        g = {
            "edge_index": np.stack([w.e_src, w.e_dst]).astype(np.int64),
            "static_edge": edge,
            "static_node": node,
            "neighbor_table": nt.astype(np.int64),
            "neighbor_edge": w.nbr_edge.astype(np.int64),
            "province_ids": np.array(w.pids, dtype=np.int64),
        }
        for v in g.values():
            v.setflags(write=False)
        return g

    # ------------------------------------------------------------------ API

    def reset(self, seed: Optional[int] = None, options=None):
        self.world.reset(seed)
        self.agents = list(self.possible_agents)
        self._captured: list[set[int]] = [set(), set()]
        n = self.world.n
        self._seen_hour = np.full((2, n), -np.inf)
        self._seen_cnt = np.zeros((2, n))
        self._seen_org = np.zeros((2, n))
        self._check_slots()
        self._update_memory()
        obs = {a: self.observe(a) for a in self.agents}
        return obs, {a: {} for a in self.agents}

    def step(self, actions: dict):
        w = self.world
        for a, acts in actions.items():
            if acts is not None and a in self.agents:
                self._apply(AGENTS.index(a), np.asarray(acts, dtype=np.int64))

        rewards = {a: 0.0 for a in self.agents}
        breakdown = {a: {} for a in self.agents}
        events = []
        for _ in range(self.cfg.hours_per_step):
            ev = w.step_hour()
            events += ev
            for e in ev:
                for side, key, r in reward_terms(e, self.cfg.rewards, self._captured):
                    a = AGENTS[side]
                    if a in rewards:
                        rewards[a] += r
                        breakdown[a][key] = breakdown[a].get(key, 0.0) + r
            self._update_memory()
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

    def _slot_uids(self, side: int) -> np.ndarray:
        w = self.world
        ids = w.alive_ids(side)
        out = np.full(self.cfg.max_divisions, -1, dtype=np.int64)
        out[w.slot[ids]] = ids
        return out

    def _check_slots(self) -> None:
        w = self.world
        ids = w.alive_ids()
        if ids.size and w.slot[ids].max() >= self.cfg.max_divisions:
            raise RuntimeError(f"more than max_divisions={self.cfg.max_divisions} divisions")

    def _apply(self, side: int, acts: np.ndarray) -> None:
        w = self.world
        uids = self._slot_uids(side)
        for slot in np.flatnonzero(acts[:len(uids)] != NOOP):
            u = uids[slot]
            if u < 0:
                continue
            a = int(acts[slot])
            if a == HOLD:
                w.order(u, "hold")
            elif a == AUTO:
                w.order(u, "auto")
            else:
                k = a - MOVE0
                if 0 <= k < w.max_moves:
                    j = int(w.nbr[w.loc[u], k])
                    if j < w.n and not (w.is_hostile(u, j) and w.org[u] <= 0):
                        w.order(u, ("move", j))

    def _update_memory(self) -> None:
        w = self.world
        cnt = w.counts()
        orgs = self._org_sums()
        for me in (0, 1):
            en = 1 - me
            vis = w.visible_mask(me)
            self._seen_hour[me, vis] = w.hour
            self._seen_cnt[me, vis] = cnt[en, vis]
            o, mo = orgs[en]
            self._seen_org[me, vis] = np.where(mo[vis] > 0, o[vis] / np.maximum(mo[vis], 1e-9), 0.0)

    def _org_sums(self):
        """Per side: (sum org, sum max org) per province."""
        w = self.world
        out = []
        for s in (0, 1):
            ids = w.alive_ids(s)
            l = w.loc[ids]
            out.append((np.bincount(l, w.org[ids], minlength=w.n),
                        np.bincount(l, w.T_org[w.tmpl[ids]], minlength=w.n)))
        return out

    # ------------------------------------------------------------------ observation

    def observe(self, agent: str) -> dict:
        w = self.world
        n, E = w.n, w.n_edges
        me = AGENTS.index(agent)
        en = 1 - me
        vis = w.visible_mask(me)
        ctrl = w.control == me
        U = w.n_units
        alive = w.alive[:U]

        def per_prov(ids):
            l = w.loc[ids]
            tm = w.tmpl[ids]
            cnt = np.bincount(l, minlength=n).astype(np.float64)
            org = np.bincount(l, w.org[ids], minlength=n) / np.maximum(np.bincount(l, w.T_org[tm], minlength=n), 1e-6)
            hp = np.bincount(l, w.hp[ids], minlength=n) / np.maximum(np.bincount(l, w.T_hp[tm], minlength=n), 1e-6)
            return cnt, org, hp

        mine, theirs = w.alive_ids(me), w.alive_ids(en)
        m_cnt, m_org, m_hp = per_prov(mine)
        e_cnt, e_org, e_hp = per_prov(theirs)
        m_ent = np.zeros(n)
        np.maximum.at(m_ent, w.loc[mine], w.entrench[mine])
        age = np.where(np.isfinite(self._seen_hour[me]),
                       np.clip((w.hour - self._seen_hour[me]) / self.cfg.memory_hours, 0.0, 1.0), 1.0)
        battle = w.b_active
        cap = np.zeros(n, bool)
        cap[w.capital(me)] = True
        ecap = np.zeros(n, bool)
        ecap[w.capital(en)] = True
        node = np.stack([
            w.owner == me, ctrl, cap, ecap, vis, front_mask(w, me),
            w.supplied[me], (w.pocket[en] >= 0) & vis,
            m_cnt / 5.0, m_org, m_hp, m_ent / 10.0,
            e_cnt * vis / 5.0, e_org * vis, e_hp * vis,
            battle & vis, battle & (w.b_att_side == me), battle & (w.b_att_side == en),
            age, self._seen_cnt[me] / 5.0, self._seen_org[me],
        ], 1).astype(F32)

        # edges
        src, dst = w.e_src, w.e_dst
        ef = np.zeros((E, len(EDGE_FEATURES)), F32)
        ef[:, 0] = ctrl[src] & ~ctrl[dst]
        att = mine[w.u_att[mine] >= 0]
        eid = w.edge_id[w.loc[att], w.u_att[att]]
        ef[:, 1] = np.bincount(eid[eid >= 0], minlength=E)[:E] / 5.0
        eatt = theirs[(w.u_att[theirs] >= 0) & vis[w.loc[theirs]]]
        eid = w.edge_id[w.loc[eatt], w.u_att[eatt]]
        ef[:, 2] = np.bincount(eid[eid >= 0], minlength=E)[:E] / 5.0
        mv = mine[w.target[mine] >= 0]
        mid = w.edge_id[w.loc[mv], w.target[mv]]
        ok = mid >= 0
        mv, mid = mv[ok], mid[ok]
        walk = w.u_att[mv] < 0
        ef[:, 3] = np.bincount(mid[walk], minlength=E)[:E] / 5.0
        prog = np.zeros(E)
        np.maximum.at(prog, mid, np.minimum(1.0, w.progress[mv] / w.e_tkm[mid]))
        ef[:, 4] = prog

        # divisions
        D, A = self.cfg.max_divisions, self.n_actions
        div = np.zeros((D, len(DIVISION_FEATURES)), F32)
        loc = np.full(D, -1, np.int64)
        target = np.full(D, -1, np.int64)
        mask = np.zeros((D, A), bool)
        mask[:, NOOP] = True
        if mine.size:
            u = mine
            s = w.slot[u]
            tm = w.tmpl[u]
            t = w.target[u]
            has_t = t >= 0
            tid = w.edge_id[w.loc[u], np.where(has_t, t, w.n)]
            need = np.where(tid >= 0, w.e_tkm[np.maximum(tid, 0)], 1.0)
            div[s] = np.stack([
                np.ones(len(u)), w.org[u] / w.T_org[tm], w.hp[u] / w.T_hp[tm],
                w.entrench[u] / np.maximum(1e-6, w.T_maxent[tm]),
                has_t, np.where(has_t, np.minimum(1.0, w.progress[u] / need), 0.0),
                w.retreating[u], w.u_att[u] >= 0, w.u_def[u] >= 0,
                (w.u_att_front[u] & (w.u_att[u] >= 0)) | (w.u_def_front[u] & (w.u_def[u] >= 0)),
                w.auto[u], w.hoos[u] > 0, w.supply_ramp(u),
                w.T_width[tm] / 20.0, w.T_speed[tm] / 10.0, w.T_sa[tm] / 100.0, w.T_ha[tm] / 100.0,
                w.T_def[tm] / 200.0, w.T_bt[tm] / 100.0, w.T_armor[tm] / 100.0,
                w.T_pierce[tm] / 100.0, w.T_hard[tm],
            ], 1)
            loc[s] = w.loc[u]
            target[s] = t
            ok = ~w.retreating[u]
            mask[s, HOLD] = ok
            mask[s, AUTO] = ok
            nb = w.nbr[w.loc[u]]                                   # (n_mine, K), pad = n
            cpad = np.append(w.control, me)
            epad = np.append(w.counts()[en], 0)
            hostile = (cpad[nb] != me) | (epad[nb] > 0)
            broken = (w.org[u] <= 0)[:, None]
            mask[s, MOVE0:] = ok[:, None] & (nb < w.n) & ~(hostile & broken)

        glob = np.array([
            w.hour / max(1, self.cfg.sim.max_hours),
            w.surrender_progress(me), w.surrender_progress(en),
            len(mine) / 40.0, vis[w.loc[theirs]].sum() / 40.0,
            ctrl.mean(), (w.control == en).mean(),
        ], F32)
        obs = {"node": node, "edge": ef, "division": div, "division_loc": loc,
               "division_target": target, "action_mask": mask, "global": glob}
        if self.cfg.include_static:
            obs.update(self.graph)
        return obs

    # ------------------------------------------------------------------ spaces / misc

    def observation_space(self, agent: str = "west"):
        from gymnasium import spaces
        n, E, D, A = self.n_provinces, self.n_edges, self.cfg.max_divisions, self.n_actions
        box = lambda *s: spaces.Box(-np.inf, np.inf, s, F32)
        d = {
            "node": box(n, len(NODE_FEATURES)), "edge": box(E, len(EDGE_FEATURES)),
            "division": box(D, len(DIVISION_FEATURES)),
            "division_loc": spaces.Box(-1, n - 1, (D,), np.int64),
            "division_target": spaces.Box(-1, n - 1, (D,), np.int64),
            "action_mask": spaces.MultiBinary((D, A)),
            "global": box(len(GLOBAL_FEATURES)),
        }
        return spaces.Dict(d)

    def action_space(self, agent: str = "west"):
        from gymnasium import spaces
        return spaces.MultiDiscrete([self.n_actions] * self.cfg.max_divisions)

    def render(self, path: str) -> str:
        from .render import render_png
        return render_png(self.world, path)


class VecGraphEnv:
    """B independent games stepped together; every array gets a leading B axis.

        venv = VecGraphEnv(8)
        obs = venv.reset(seed=0)          # obs["west"]["node"].shape == (8, N, F)
        obs, rew, term, trunc, infos = venv.step({"west": acts_w, "east": acts_e})  # acts (8, D)

    rew[agent], term, trunc have shape (B,). A finished game is reset straight
    away with the next seed; its last observation is in
    infos[b]["final_observation"], its rewards still count in this step.
    """

    def __init__(self, n_envs: int, config: Optional[GraphEnvConfig] = None,
                 data: Optional[GameData] = None):
        data = data or load_game_data()
        self.envs = [GraphEnv(config, data) for _ in range(n_envs)]
        self.n_envs = n_envs
        e0 = self.envs[0]
        self.graph, self.n_actions, self.cfg = e0.graph, e0.n_actions, e0.cfg
        self.agents = list(AGENTS)
        self._next_seed = 0

    def _stack(self, obs_list: list[dict]) -> dict:
        return {a: {k: np.stack([o[a][k] for o in obs_list]) for k in obs_list[0][a]}
                for a in self.agents}

    def _seed(self) -> int:
        s = self._next_seed
        self._next_seed += 1
        return s

    def reset(self, seed: int = 0):
        self._next_seed = seed
        return self._stack([e.reset(self._seed())[0] for e in self.envs])

    def step(self, actions: dict):
        B = self.n_envs
        obs_l, infos = [], []
        rew = {a: np.zeros(B, F32) for a in self.agents}
        term, trunc = np.zeros(B, bool), np.zeros(B, bool)
        for b, e in enumerate(self.envs):
            o, r, te, tr, info = e.step({a: np.asarray(actions[a])[b] for a in self.agents})
            for a in self.agents:
                rew[a][b] = r[a]
            term[b], trunc[b] = te["west"], tr["west"]
            info = dict(info["west"])
            if not e.agents:
                info["final_observation"] = o
                o, _ = e.reset(self._seed())
            obs_l.append(o)
            infos.append(info)
        return self._stack(obs_l), rew, term, trunc, infos
