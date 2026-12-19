"""Run from the project root:  python3 -m unittest src.archive.test_sim -v"""
import unittest
from collections import Counter

from src.archive import fronts
from src.archive.env import AGENTS as AGENTS_, AUTO, HOLD, MOVE0, NOOP, EnvConfig, Hoi4MicroEnv
from src.gamedata import load_game_data
from src.archive.policies import greedy_attack, hold_the_line
from src.archive.sim import SimConfig, World

DATA = load_game_data()


class TestData(unittest.TestCase):
    def test_map(self):
        self.assertEqual(len(DATA.provinces), 384)
        self.assertEqual(Counter(p.owner for p in DATA.provinces.values()), {0: 192, 1: 192})
        self.assertEqual(DATA.capitals, [942, 934])
        self.assertEqual(sum(1 for p in DATA.provinces.values() if p.vp), 16)

    def test_starting_division(self):
        st = DATA.templates[0]["Garrison Infantry Unit"]
        self.assertAlmostEqual(st.soft_attack, 95.0)
        self.assertAlmostEqual(st.defense, 198.2)
        self.assertAlmostEqual(st.breakthrough, 37.5)
        self.assertEqual(st.width, 20)
        self.assertAlmostEqual(st.max_org, 44.0)
        self.assertAlmostEqual(st.max_hp, 178.2)
        self.assertEqual(st.speed, 4.0)
        self.assertEqual(len(DATA.oob[0]), 20)
        self.assertEqual(len(DATA.oob[1]), 20)


class TestWorld(unittest.TestCase):
    def test_initial_front_split(self):
        w = World(DATA, seed=0)
        for side in (0, 1):
            fr = fronts.compute_fronts(w, side)
            self.assertEqual(sorted(len(f) for f in fr), [3, 6, 9])
            front_of = {i: k for k, f in enumerate(fr) for i in f}
            got = Counter(len(fr[front_of[u.loc]]) for u in w.alive_units(side))
            self.assertEqual(got, {9: 10, 6: 7, 3: 3})      # 20 split by length
            # every front province is covered
            self.assertTrue(all(any(u.loc == i for u in w.alive_units(side)) for f in fr for i in f))

    def test_deterministic(self):
        def run(seed):
            w = World(DATA, seed=seed)
            for u in w.alive_units(0):
                hs = [j for j in w.moves[u.loc] if w.control[j] != 0]
                if hs:
                    w.order(u, ("move", hs[0]))
            for _ in range(24 * 15):
                w.step_hour()
            return [round(u.org, 6) for u in w.units], list(w.control)
        self.assertEqual(run(3), run(3))

    def test_capture_empty_province(self):
        w = World(DATA, seed=0)
        u = w.alive_units(0)[0]
        j = next(j for j in w.moves[u.loc] if w.control[j] == 1)
        for v in w.units_at(j, 1):
            v.alive = False
        for v in w.alive_units(1):          # keep East from walking back in
            v.mode = "manual"
            v.target, v.path = None, []
        w.order(u, ("move", j))
        events = []
        for _ in range(24 * 5):
            events += w.step_hour()
            if w.control[j] == 0:
                break
        self.assertEqual(w.control[j], 0)
        self.assertIn(("capture", 0, j, w.vp[j]), events)
        self.assertEqual(u.loc, j)

    def test_encirclement(self):
        w = World(DATA, seed=0)
        victim = w.alive_units(1)[0]
        loc = victim.loc
        for v in w.alive_units(1):
            if v is not victim:
                v.mode = "manual"
        for j in w.moves[loc]:
            w.control[j] = 0
            for v in w.units_at(j, 1):
                v.alive = False
        victim.mode = "manual"
        events = w.step_hour()
        cut_off = [v for v in w.alive_units(1) if v.loc not in w.supplied[1]]
        self.assertIn(victim, cut_off)
        self.assertIn(("encircled", 0, len(cut_off)), events)
        self.assertNotIn(loc, w.supplied[1])
        self.assertEqual(victim.hours_out_of_supply, 1)

    def test_capitulation(self):
        env = Hoi4MicroEnv(EnvConfig(sim=SimConfig(max_hours=24 * 30)), data=DATA)
        obs, _ = env.reset(seed=0)
        w = env.world
        west_vps = [i for i in range(w.n) if w.owner[i] == 0 and w.vp[i]]
        for i in west_vps[:7]:              # 7 of 8 VPs = 87.5% >= 80%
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
        self.assertEqual(w.hour, 7 * 24 + 1)   # DAYS_OF_WAR_BEFORE_SURRENDER = 7


class TestEnv(unittest.TestCase):
    def test_shapes_and_masks(self):
        env = Hoi4MicroEnv(data=DATA)
        obs, _ = env.reset(seed=0)
        o = obs["west"]
        self.assertEqual(len(o["province"]), 384)
        self.assertEqual(len(o["province"][0]), len(env.province_features))
        self.assertEqual(len(o["division"]), env.cfg.max_divisions)
        self.assertEqual(len(o["action_mask"][0]), env.n_actions)
        self.assertEqual(sum(row[0] for row in o["division"]), 20)
        for slot, (row, m) in enumerate(zip(o["division"], o["action_mask"])):
            if not row[0]:
                self.assertEqual(m, [1] + [0] * (env.n_actions - 1))
            else:
                loc = o["division_loc"][slot]
                self.assertEqual(sum(m[MOVE0:]), len(env.neighbors[loc]))

    def test_fog_of_war(self):
        env = Hoi4MicroEnv(data=DATA)
        obs, _ = env.reset(seed=0)
        F = env.province_features
        vis, ed = F.index("visible"), F.index("enemy_divisions")
        rows = obs["west"]["province"]
        self.assertTrue(all(r[ed] == 0 for r in rows if not r[vis]))
        self.assertLess(sum(r[vis] for r in rows), 384)
        seen = round(sum(r[ed] for r in rows) * 5)
        self.assertGreater(seen, 0)
        self.assertLessEqual(seen, 20)

    def test_capture_paid_once_loser_penalised_every_time(self):
        env = Hoi4MicroEnv(data=DATA)
        env.reset(seed=0)
        tally = lambda e: {k: r for k, r in
                           ((AGENTS_[s] + ":" + k, r) for s, k, r in env._reward(e))}
        first = tally(("capture", 0, 5, 0))
        self.assertEqual(first, {"west:capture": 10.0, "east:lost_capture": -10.0})
        again = tally(("capture", 0, 5, 0))          # West retakes the same tile
        self.assertEqual(again, {"east:lost_capture": -10.0})
        east = tally(("capture", 1, 5, 0))           # East's first capture of it is paid
        self.assertEqual(east, {"east:capture": 10.0, "west:lost_capture": -10.0})
        vp = tally(("capture", 1, 7, 100))
        self.assertEqual(vp, {"east:capture_vp": 100.0, "west:lost_capture_vp": -100.0})
        battle = tally(("battle_won", 1, 3))
        self.assertEqual(battle, {"east:battle_won": 1.0, "west:lost_battle_won": -1.0})
        env.reset(seed=0)                            # new episode: tiles pay again
        self.assertEqual(tally(("capture", 0, 5, 0))["west:capture"], 10.0)

    def test_episode_runs(self):
        env = Hoi4MicroEnv(EnvConfig(sim=SimConfig(max_hours=24 * 20)), data=DATA)
        obs, _ = env.reset(seed=1)
        steps = 0
        while env.agents:
            acts = {"west": greedy_attack(obs["west"], env.neighbors), "east": hold_the_line(obs["east"])}
            obs, r, te, tr, info = env.step(acts)
            steps += 1
        self.assertEqual(steps, 24 * 20)
        self.assertTrue(tr["west"])


if __name__ == "__main__":
    unittest.main()
