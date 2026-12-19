"""Tests for the NumPy simulator and graph env. Needs numpy; from the project root:

    venv/bin/python -m unittest src.test_npsim -v

Deterministic rules (fronts, supply, pockets, vision, movement times, initial
placement) are checked against the original pure-Python simulator (src/archive/sim.py) exactly.
Combat is random, so it is compared on averages in test_battle_statistics.
"""
import unittest
from collections import Counter

import numpy as np

from src import npfronts
from src.archive import fronts, sim
from src.gamedata import load_game_data
from src.npenv import (AUTO, HOLD, MOVE0, NOOP, DIVISION_FEATURES, EDGE_FEATURES,
                       EDGE_STATIC_FEATURES, GLOBAL_FEATURES, NODE_FEATURES, NODE_STATIC_FEATURES, GraphEnv, GraphEnvConfig, VecGraphEnv)
from src.npsim import SimConfig, World
from src.nppolicies import greedy_attack, hold_the_line, random_policy

DATA = load_game_data()


def scramble_control(n, seed):
    """Random but plausible control: flip a few blobs of provinces each way."""
    rng = np.random.default_rng(seed)
    ref = sim.World(DATA, seed=0)
    ctrl = list(ref.owner)
    for _ in range(6):
        i = int(rng.integers(n))
        blob = {i} | set(ref.moves[i])
        for j in blob:
            ctrl[j] = 1 - ref.owner[i]
    return ctrl


class TestAgainstReference(unittest.TestCase):
    def test_initial_placement_matches(self):
        r, w = sim.World(DATA, seed=0), World(DATA, seed=0)
        self.assertEqual(r.pids, w.pids)
        self.assertEqual(r.moves, w.moves)
        for s in (0, 1):
            self.assertEqual(fronts.compute_fronts(r, s), npfronts.compute_fronts(w, s))
            self.assertEqual(sorted(u.loc for u in r.alive_units(s)),
                             sorted(u.loc for u in w.alive_units(s)))
            fr = npfronts.compute_fronts(w, s)
            front_of = {i: k for k, f in enumerate(fr) for i in f}
            got = Counter(len(fr[front_of[u.loc]]) for u in w.alive_units(s))
            self.assertEqual(got, {9: 10, 6: 7, 3: 3})

    def test_supply_pockets_vision_fronts_match(self):
        r, w = sim.World(DATA, seed=0), World(DATA, seed=0)
        for seed in range(20):
            ctrl = scramble_control(w.n, seed)
            r.control = list(ctrl)
            w.control[:] = ctrl
            r._update_supply(emit=False)
            w._update_supply(emit=False)
            for s in (0, 1):
                self.assertEqual(r.capital(s), w.capital(s))
                self.assertEqual(r.supplied[s], set(np.flatnonzero(w.supplied[s]).tolist()))
                # same partition into pockets (ids may differ)
                rp = sorted(sorted(i for i, p in r.pocket_of[s].items() if p == k)
                            for k in set(r.pocket_of[s].values()))
                wp = sorted(np.flatnonzero(w.pocket[s] == k).tolist() for k in range(w.pocket[s].max() + 1))
                self.assertEqual(rp, wp)
                self.assertEqual(r.visible(s), w.visible(s))
                self.assertEqual(fronts.front_provinces(r, s), npfronts.front_provinces(w, s))
                self.assertEqual(fronts.compute_fronts(r, s), npfronts.compute_fronts(w, s))
                self.assertAlmostEqual(r.surrender_progress(s), w.surrender_progress(s))

    def test_shortest_paths_match_dijkstra(self):
        r, w = sim.World(DATA, seed=0), World(DATA, seed=0)
        for s in (0, 1):
            srcs = [u.loc for u in r.alive_units(s)][:6]
            rows = npfronts.own_dist(w, s, srcs)
            for src in srcs:
                ref = fronts.travel_hours(r, s, src, 1.0)
                km, _ = rows[src]
                got = {i: float(km[i]) for i in np.flatnonzero(np.isfinite(km))}
                self.assertEqual(set(ref), set(got))
                for i, (h, _) in ref.items():
                    self.assertAlmostEqual(h, got[i], places=6)

    def _capture_hours(self, world_cls):
        w = world_cls(DATA, seed=0)
        u = w.alive_units(0)[0]
        j = next(j for j in w.moves[u.loc] if w.control[j] == 1)
        for v in w.units_at(j, 1):
            v.alive = False
        for v in w.alive_units(1):
            v.mode = "manual"
            v.target, v.path = None, []
        w.order(u, ("move", j))
        events = []
        for h in range(24 * 5):
            events += w.step_hour()
            if w.control[j] == 0:
                return h, j, events, u, w
        self.fail("no capture")

    def test_capture_empty_province_same_time(self):
        h_ref, j_ref, _, _, _ = self._capture_hours(sim.World)
        h, j, events, u, w = self._capture_hours(World)
        self.assertEqual((h, j), (h_ref, j_ref))
        self.assertIn(("capture", 0, j, int(w.vp[j])), events)
        self.assertEqual(u.loc, j)

    def test_battle_statistics(self):
        """Three West divisions attack one dug-in East division: win rate and
        length should be close to the reference over 40 seeds."""
        def run(world_cls, seed):
            w = world_cls(DATA, seed=seed)
            for v in w.alive_units():
                v.mode = "manual"
                v.target, v.path = None, []
            # attack the front province of East with most West neighbours
            east_front = sorted(fronts.front_provinces(w, 1) if world_cls is sim.World
                                else npfronts.front_provinces(w, 1))
            j = max(east_front, key=lambda i: (sum(w.control[k] == 0 for k in w.moves[i]), -i))
            attackers = [u for u in w.alive_units(0) if j in w.moves[u.loc]][:3]
            for v in w.units_at(j, 1)[1:]:
                v.alive = False
            for v in w.alive_units(1):
                if v.loc == j:
                    v.entrench = 5.0
            for u in attackers:
                w.order(u, ("move", j))
            for h in range(24 * 20):
                w.step_hour()
                if w.control[j] == 0:
                    return 1, h
                if all(u.org <= 0 or u.target is None for u in attackers):
                    return 0, h
            return 0, h
        ref = [run(sim.World, s) for s in range(40)]
        got = [run(World, s) for s in range(40)]
        wr_ref, wr = np.mean([r[0] for r in ref]), np.mean([g[0] for g in got])
        h_ref, h = np.mean([r[1] for r in ref]), np.mean([g[1] for g in got])
        self.assertLess(abs(wr - wr_ref), 0.25, (wr, wr_ref))
        self.assertLess(abs(h - h_ref) / max(h_ref, 1), 0.25, (h, h_ref))


class TestWorld(unittest.TestCase):
    def test_deterministic(self):
        def run(seed):
            w = World(DATA, seed=seed)
            for u in w.alive_units(0):
                hs = [j for j in w.moves[u.loc] if w.control[j] != 0]
                if hs:
                    w.order(u, ("move", hs[0]))
            for _ in range(24 * 15):
                w.step_hour()
            return np.round(w.org[:w.n_units], 6).tolist(), w.control.tolist()
        self.assertEqual(run(3), run(3))
        self.assertNotEqual(run(3), run(4))

    def test_encirclement(self):
        w = World(DATA, seed=0)
        victim = w.alive_units(1)[0]
        loc = victim.loc
        for v in w.alive_units(1):
            v.mode = "manual"
        for j in w.moves[loc]:
            w.control[j] = 0
            for v in w.units_at(j, 1):
                v.alive = False
        events = w.step_hour()
        cut_off = [v for v in w.alive_units(1) if not w.supplied[1, v.loc]]
        self.assertIn(victim, cut_off)
        self.assertIn(("encircled", 0, len(cut_off)), events)
        self.assertFalse(w.supplied[1, loc])
        self.assertEqual(victim.hours_out_of_supply, 1)

    def test_spawn_goes_to_front(self):
        w = World(DATA, SimConfig(spawn_schedule=[(0, 0, "Reserve Unit")]), seed=0)
        w.step_hour()
        u = w.alive_units(0)[-1]
        self.assertEqual(w.n_units, 41)
        self.assertIn(u.front_slot, npfronts.front_provinces(w, 0))

    def test_reinforcements(self):
        tname = lambda w, t: next(k[1] for k, v in w.tmpl_id.items() if v == t)
        cfg = SimConfig(reinforcements=True, reinforce_interval_days=2, reinforce_cap=33)
        w = World(DATA, cfg, seed=0)
        self.assertEqual(w.n_units, 40)
        for _ in range(48):
            w.step_hour()
        self.assertEqual(w.n_units, 40)                 # nothing before day 2
        w.step_hour()
        self.assertEqual(w.n_units, 50)                 # 5 per side at hour 48
        new = np.arange(40, 50)
        self.assertTrue(w.auto[new].all())
        names = {tname(w, t) for t in w.tmpl[new]}
        ok = {f"Infantry {i}/{a}" for i in range(6, 10) for a in range(3)} | {"Starting Medium Tank"}
        self.assertTrue(names <= ok, names)
        for side in (0, 1):                             # at most one tank per wave
            t = w.tmpl[new[w.side[new] == side]]
            self.assertLessEqual(sum(tname(w, x) == "Starting Medium Tank" for x in t), 1)
        for _ in range(48 * 3):
            w.step_hour()
        self.assertLessEqual(len(w.alive_ids(0)), 33)    # capped
        # off by default
        w = World(DATA, seed=0)
        for _ in range(24 * 46):
            w.step_hour()
        self.assertEqual(w.n_units, 40)
        # tank chance: about half the waves
        tanks = 0
        for seed in range(40):
            w = World(DATA, SimConfig(reinforcements=True, reinforce_interval_days=1), seed=seed)
            for _ in range(25):
                w.step_hour()
            tanks += sum(tname(w, t) == "Starting Medium Tank" for t in w.tmpl[40:w.n_units])
        self.assertTrue(20 <= tanks <= 60, tanks)       # 80 waves, expect 40

    def test_capitulation(self):
        env = GraphEnv(GraphEnvConfig(sim=SimConfig(max_hours=24 * 30)), data=DATA)
        obs, _ = env.reset(seed=0)
        w = env.world
        for i in [i for i in range(w.n) if w.owner[i] == 0 and w.vp[i]][:7]:
            w.control[i] = 1
            for v in w.units_at(i, 0):
                v.alive = False
        total = {"west": 0.0, "east": 0.0}
        while env.agents:
            obs, r, te, tr, info = env.step({a: hold_the_line(obs[a]) for a in env.agents})
            for a in r:
                total[a] += r[a]
        self.assertEqual(w.capitulated, 0)
        self.assertTrue(te["east"])
        self.assertGreaterEqual(total["east"], 300)
        self.assertEqual(w.hour, 7 * 24 + 1)


class TestGraphEnv(unittest.TestCase):
    def setUp(self):
        self.env = GraphEnv(data=DATA)
        self.obs, _ = self.env.reset(seed=0)

    def test_static_graph(self):
        g, env = self.env.graph, self.env
        N, E, K = 384, env.n_edges, env.max_neighbors
        self.assertEqual(g["edge_index"].shape, (2, E))
        self.assertEqual(E, 1926)
        self.assertEqual(K, 9)
        self.assertEqual(g["static_node"].shape, (N, len(NODE_STATIC_FEATURES)))
        self.assertEqual(g["static_edge"].shape, (E, len(EDGE_STATIC_FEATURES)))
        # neighbor_table / neighbor_edge agree with edge_index and env.neighbors
        nt, ne, ei = g["neighbor_table"], g["neighbor_edge"], g["edge_index"]
        for i in range(N):
            k = env.neighbors[i]
            self.assertEqual(nt[i, :len(k)].tolist(), k)
            self.assertTrue((nt[i, len(k):] == -1).all())
            self.assertEqual(ei[0, ne[i, :len(k)]].tolist(), [i] * len(k))
            self.assertEqual(ei[1, ne[i, :len(k)]].tolist(), k)
        # every edge has its reverse
        fwd = set(zip(*ei.tolist()))
        self.assertTrue(all((b, a) in fwd for a, b in fwd))
        self.assertEqual(g["static_edge"][:, EDGE_STATIC_FEATURES.index("sea_crossing")].sum(), 8)

    def test_shapes_dtypes_masks(self):
        o, env = self.obs["west"], self.env
        D, A = env.cfg.max_divisions, env.n_actions
        self.assertEqual(o["node"].shape, (384, len(NODE_FEATURES)))
        self.assertEqual(o["edge"].shape, (env.n_edges, len(EDGE_FEATURES)))
        self.assertEqual(o["division"].shape, (D, len(DIVISION_FEATURES)))
        self.assertEqual(o["action_mask"].shape, (D, A))
        self.assertEqual(o["global"].shape, (len(GLOBAL_FEATURES),))
        self.assertEqual(o["node"].dtype, np.float32)
        self.assertEqual(o["action_mask"].dtype, bool)
        self.assertEqual(o["division_loc"].dtype, np.int64)
        self.assertEqual(o["division"][:, 0].sum(), 20)
        nt = env.graph["neighbor_table"]
        for slot in range(D):
            m = o["action_mask"][slot]
            if not o["division"][slot, 0]:
                self.assertEqual(m.tolist(), [True] + [False] * (A - 1))
                self.assertEqual(o["division_loc"][slot], -1)
            else:
                loc = o["division_loc"][slot]
                self.assertEqual(m[MOVE0:].tolist(), (nt[loc] >= 0).tolist())
        self.assertTrue(env.observation_space("west").contains(o))
        self.assertTrue(env.action_space("west").contains(hold_the_line(o)))

    def test_fog_of_war_and_memory(self):
        env = self.env
        F = NODE_FEATURES
        vis, ed = F.index("visible"), F.index("enemy_divisions")
        age, seen = F.index("enemy_seen_age"), F.index("enemy_seen_divisions")
        node = self.obs["west"]["node"]
        self.assertTrue((node[node[:, vis] == 0, ed] == 0).all())
        self.assertLess(node[:, vis].sum(), 384)
        self.assertTrue(0 < node[:, ed].sum() * 5 <= 20)
        self.assertTrue((node[node[:, vis] == 0, age] == 1).all())     # never seen
        self.assertTrue((node[node[:, vis] == 1, age] == 0).all())
        # an enemy seen once stays remembered after it is out of sight
        w = env.world
        i = int(np.flatnonzero((node[:, vis] == 1) & (node[:, ed] > 0))[0])
        n_seen = node[i, ed]
        for v in w.alive_units(0):            # West goes blind except at home
            v.alive = False
        w.control[:] = np.where(np.arange(w.n) == w.capital(0), 0, 1)
        obs, *_ = env.step({"west": None, "east": None})
        node = obs["west"]["node"]
        self.assertEqual(node[i, vis], 0)
        self.assertEqual(node[i, ed], 0)
        self.assertEqual(node[i, seen], n_seen)
        self.assertAlmostEqual(node[i, age], 1 / env.cfg.memory_hours, places=5)

    def test_edge_features(self):
        env = self.env
        w = env.world
        g = env.graph
        o = self.obs["west"]
        fi = EDGE_FEATURES.index("front")
        src, dst = g["edge_index"]
        expect = (w.control[src] == 0) & (w.control[dst] == 1)
        self.assertTrue((o["edge"][:, fi] == expect).all())
        # order one division to attack: my_attack / enemy_attack light up on that edge
        edivs = NODE_FEATURES.index("enemy_divisions")
        slot, k = next((s, k) for s in range(len(o["division"])) if o["division"][s, 0]
                       for k, j in enumerate(g["neighbor_table"][o["division_loc"][s]])
                       if j >= 0 and o["node"][j, edivs] > 0)
        acts = np.zeros(env.cfg.max_divisions, np.int64)
        acts[slot] = MOVE0 + k
        e = g["neighbor_edge"][o["division_loc"][slot], k]
        obs, *_ = env.step({"west": acts, "east": None})
        self.assertGreater(obs["west"]["edge"][e, EDGE_FEATURES.index("my_attack")], 0)
        self.assertGreater(obs["east"]["edge"][e, EDGE_FEATURES.index("enemy_attack")], 0)

    def test_hold_and_auto_actions(self):
        env = self.env
        acts = np.zeros(env.cfg.max_divisions, np.int64)
        acts[0] = HOLD
        obs, *_ = env.step({"west": acts, "east": None})
        auto = DIVISION_FEATURES.index("auto")
        self.assertEqual(obs["west"]["division"][0, auto], 0)
        acts[0] = AUTO
        obs, *_ = env.step({"west": acts, "east": None})
        self.assertEqual(obs["west"]["division"][0, auto], 1)

    def test_rewards_once_per_tile(self):
        env = self.env
        w = env.world
        u = w.alive_units(0)[0]
        j = next(j for j in w.moves[u.loc] if w.control[j] == 1 and not w.vp[j])
        for v in w.units_at(j, 1):
            v.alive = False
        for v in w.alive_units(1):
            v.mode = "manual"
            v.target, v.path = None, []
        w.order(u, ("move", j))
        got = Counter()
        while w.control[j] != 0:
            obs, r, *_, info = env.step({"west": None, "east": None})
            for a in r:
                for k, v in info[a]["reward_breakdown"].items():
                    got[a + ":" + k] += v
        self.assertEqual(got["west:capture"], 10.0)
        self.assertEqual(got["east:lost_capture"], -10.0)
        self.assertEqual(env._captured[0], {j})

    def test_episode_runs_and_policies(self):
        env = GraphEnv(GraphEnvConfig(sim=SimConfig(max_hours=24 * 10)), data=DATA)
        obs, _ = env.reset(seed=1)
        rng = np.random.default_rng(0)
        steps = 0
        while env.agents:
            acts = {"west": greedy_attack(obs["west"], env.graph),
                    "east": random_policy(obs["east"], rng, p_act=0.05)}
            for a, x in acts.items():
                m = obs[a]["action_mask"]
                self.assertTrue(m[np.arange(len(x)), x].all())      # policies pick valid actions
            obs, r, te, tr, info = env.step(acts)
            steps += 1
        self.assertEqual(steps, 24 * 10)
        self.assertTrue(tr["west"])

    def test_vec_env(self):
        cfg = GraphEnvConfig(sim=SimConfig(max_hours=5), hours_per_step=2)
        venv = VecGraphEnv(3, cfg, data=DATA)
        obs = venv.reset(seed=0)
        self.assertEqual(obs["west"]["node"].shape, (3, 384, len(NODE_FEATURES)))
        self.assertEqual(obs["east"]["action_mask"].shape, (3, 100, venv.n_actions))
        zeros = np.zeros((3, 100), np.int64)
        dones = []
        for _ in range(3):
            obs, rew, term, trunc, infos = venv.step({"west": zeros, "east": zeros})
            self.assertEqual(rew["west"].shape, (3,))
            dones.append(trunc.copy())
        self.assertEqual([d.all() for d in dones], [False, False, True])   # 2+2+1 hours
        self.assertIn("final_observation", infos[0])
        self.assertEqual(obs["west"]["global"][0, 0], 0.0)                 # auto-reset


if __name__ == "__main__":
    unittest.main()
