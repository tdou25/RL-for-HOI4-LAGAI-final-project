# Quickstart: HOI4 micro simulator

A (rough draft) report for this project is included in this repo: ```LAGAI_final_paper```

A two-player simulator of HOI4 land combat on the 1v1 mod map, for training RL agents. Its observations are NumPy arrays laid out as a graph, for graph neural networks. For how the mechanics work and which numbers are assumptions, see [src/SIMULATOR.md](src/SIMULATOR.md).

## Requirements

- Python 3.9 or newer, with NumPy. The project's `venv/` already has NumPy, Gymnasium and PettingZoo, so the commands below use `venv/bin/python`.
- Gymnasium, only for `env.observation_space()` / `env.action_space()`.
- Pillow, only for rendering pictures and for rebuilding the map cache after the map files change.
- Run every command from the project root (the folder containing `src/` and `sim_ref/`).

Check that everything works:

```bash
venv/bin/python -m unittest src.test_npsim
```

## Run a game

```python
from src.npenv import GraphEnv
from src.nppolicies import greedy_attack, hold_the_line

env = GraphEnv()
g = env.graph                            # static graph: the same every step and every game
obs, infos = env.reset(seed=0)

while env.agents:                        # empty once the game ends
    actions = {
        "west": greedy_attack(obs["west"], g),
        "east": hold_the_line(obs["east"]),
    }
    obs, rewards, terminated, truncated, infos = env.step(actions)

print(env.world.hour // 24, "days, capitulated:", env.world.capitulated)
env.render("end.png")                    # picture of the final state
```

The API has the same shape as PettingZoo's Parallel API. The agents are `"west"` and `"east"`. The game ends when one side capitulates (`terminated`) or time runs out (`truncated`; 90 days by default). A 90-day game at 1 hour per step takes about 0.5–2.5 seconds, depending on how much fighting there is.

## Actions

Each side sends an array with one int per division slot (100 slots):

| Action | Meaning |
|---|---|
| `0` NOOP | keep the current order |
| `1` HOLD | stop where it is (the division is now under your control) |
| `2` AUTO | hand the division to the front-line AI |
| `3 + k` | move into, or attack, neighbour `k` of the division's province |

- **Neighbours:** move `3 + k` from province `p` goes to `env.graph["neighbor_table"][p, k]`, where `p` is `obs[agent]["division_loc"][slot]`.
- **Masks:** `obs[agent]["action_mask"][slot]` marks the valid actions; anything invalid is treated as NOOP.
- **Auto mode:** every division starts on the front-line AI, which holds the line, fills holes and sends new divisions to the front. If you send all NOOPs (or `None`), your side just defends.

## Observations

**Static graph** (`env.graph`, never changes; build it into your model once):

| Key | Shape | Contents |
|---|---|---|
| `edge_index` | 2 × 1926 int64 | directed passable borders, both directions (impassable borders left out) |
| `static_edge` | 1926 × 5 | river (small/large), sea crossing, distance, travel cost (`env.edge_static_features`) |
| `static_node` | 384 × 13 | terrain one-hot, infrastructure, VP, combat width, movement cost, degree (`env.node_static_features`) |
| `neighbor_table` | 384 × 9 int64 | target province of move `3 + k`; -1 = none |
| `neighbor_edge` | 384 × 9 int64 | edge id of that move; -1 = none |
| `province_ids` | 384 int64 | in-game province ID of each index |

**Per step, per side** (`obs[agent]`, from that side's point of view, so one network can play both sides):

| Key | Shape | Contents |
|---|---|---|
| `node` | 384 × 21 float32 | control, front, supply, own and visible enemy strength, battles, last enemy sighting (`env.node_features`) |
| `edge` | 1926 × 5 float32 | front border, my attacks, visible enemy attacks, my divisions moving, move progress (`env.edge_features`) |
| `division` | 100 × 22 float32 | your divisions (`env.division_features`); column 0 = slot in use |
| `division_loc` | 100 int64 | province index of each division, -1 if the slot is empty |
| `division_target` | 100 int64 | province it's moving into, -1 if none |
| `action_mask` | 100 × 12 bool | valid actions |
| `global` | 7 float32 | time, surrender progress, unit counts, territory share (`env.global_features`) |

There's fog of war: enemy numbers are zero outside provinces next to your territory or your divisions. The `enemy_seen_*` node features remember the last sighting: `enemy_seen_age` is hours since then divided by `memory_hours` (168 by default), and is 1 if never seen.

`GraphEnvConfig(include_static=True)` also copies `env.graph`'s arrays into every observation.

## Write a policy

A policy takes one side's observation (and the static graph) and returns 100 ints. Here's one that sends every healthy division at the first enemy province it can reach:

```python
import numpy as np
from src.npenv import MOVE0, NOOP, NODE_FEATURES, DIVISION_FEATURES

CTRL = NODE_FEATURES.index("controlled_by_me")
ORG = DIVISION_FEATURES.index("org")

def first_enemy(obs, graph):
    acts = np.full(len(obs["division"]), NOOP)
    for slot, loc in enumerate(obs["division_loc"]):
        if loc < 0 or obs["division"][slot, ORG] <= 0.7:
            continue
        for k, j in enumerate(graph["neighbor_table"][loc]):
            if j >= 0 and obs["action_mask"][slot, MOVE0 + k] and obs["node"][j, CTRL] == 0:
                acts[slot] = MOVE0 + k
                break
    return acts
```

A GNN policy can score move `k` of a division from the embeddings of `division_loc` and `neighbor_table[division_loc, k]` (and edge `neighbor_edge[division_loc, k]`), then apply `action_mask`.

The built-in baselines are in `src/nppolicies.py`: `hold_the_line`, `random_policy` and `greedy_attack`. `greedy_attack` keeps going with a move it has started, advances into empty enemy provinces at any organisation, and attacks defended ones from 80% organisation (giving up below 60%). `greedy_attack_naive` is the first version, which re-decided every step and so abandoned most of its moves; `ppo.py --opponent greedy-naive` still trains against it.

## Many games at once

`VecGraphEnv` runs several games and puts a leading batch axis on every array:

```python
import numpy as np
from src.npenv import VecGraphEnv

venv = VecGraphEnv(8)
obs = venv.reset(seed=0)                                  # obs["west"]["node"].shape == (8, 384, 21)
acts = np.zeros((8, 100), dtype=np.int64)
obs, rew, term, trunc, infos = venv.step({"west": acts, "east": acts})   # rew["west"].shape == (8,)
```

Finished games restart by themselves with the next seed; the last observation is in `infos[b]["final_observation"]`. `env.observation_space(agent)` and `env.action_space(agent)` give Gymnasium spaces.

## Rewards

Each side's reward per step is in `rewards[agent]`, and `infos[agent]["reward_breakdown"]` shows where it came from.

| Event | Winner | Loser |
|---|---|---|
| Battle won | +1 | -1 |
| Tile captured | +10 (first capture of that tile only) | -10 (every time) |
| VP tile captured | +100 (first capture of that tile only) | -100 (every time) |
| Enemy division newly encircled | +25 each | -25 each |
| Pocket loses a tile | +25 per enemy division in the pocket | -25 each |
| Encircled enemy division destroyed | +25 each | -25 each |
| Enemy capitulates | +300 | -300 |

## Settings

```python
from src.npenv import GraphEnv, GraphEnvConfig, RewardConfig
from src.npsim import SimConfig

env = GraphEnv(GraphEnvConfig(
    hours_per_step=6,                          # decide every 6 game hours (default 1)
    memory_hours=168,                          # scale of enemy_seen_age
    sim=SimConfig(
        max_hours=24 * 120,                    # game length
        fog_of_war=True,
        start_entrenchment=5.0,                # start dug in
        spawn_schedule=[(24 * 10, 0, "Marine Unit"),   # (hour, side, template)
                        (24 * 10, 1, "Marine Unit")],
        reinforcements=True,                   # new divisions every 45 days (off by default)
    ),
    rewards=RewardConfig(capture=5.0, battle_won=0.5),
))
```

With `reinforcements=True`, every 45 days each side gets 5 new divisions at its capital, in auto mode. Each one is infantry with a random 6–9 infantry and 0–2 artillery battalions (templates `"Infantry 6/0"` to `"Infantry 9/2"`), except that in half the waves one of the 5 is a `"Starting Medium Tank"`. The interval, count, tank chance, tank template and a cap of 100 divisions per side are `reinforce_*` settings in `SimConfig`. With the default 90-day game only one wave arrives (day 45), since the day-90 wave would land as the game ends.

The available templates are in `env.world.data.templates[side]` (side 0 = West, 1 = East). Every other setting, with a comment on each, is in `SimConfig` (`src/npsim.py`) and `RewardConfig` / `GraphEnvConfig` (`src/npenv.py`).

## Train with PPO

`train/ppo.py` trains the GNN + transformer model from `train/gradient.py` against a scripted opponent:

```
venv/bin/python train/ppo.py                                   # West vs greedy_attack, 500k steps, 548-day games, reinforcements on
venv/bin/python train/ppo.py --opponent hold --num-envs 16 --total-steps 2000000
venv/bin/python train/ppo.py --help                            # every setting
```

Each run writes to `runs/<name>/`: `progress.csv`, TensorBoard logs (`venv/bin/tensorboard --logdir runs`) and the model in `agent.pt`. The printed line per update shows the average return, win and loss rates and territory share of the last 100 finished games. Games last 548 days (`--max-days`), and the default decision interval is 6 hours (`--hours-per-step`), so a game is 2192 steps. To continue a stopped run, or start a new one from a trained model:

```
venv/bin/python train/ppo.py --resume runs/<name>                         # same folder and settings
venv/bin/python train/ppo.py --resume runs/<name> --total-steps 2000000   # train for longer
venv/bin/python train/ppo.py --init-from runs/<name> --opponent hold      # new run, starts from those weights
```

The checkpoint is saved every 10 updates, at the end, and when you press Ctrl+C. Games in progress aren't saved, so a resumed run starts new games.

To plot return over training steps (saved as `return.png` in the run's folder):

```
venv/bin/python train/plot_returns.py                          # latest run
venv/bin/python train/plot_returns.py --all --metric games/win_rate
venv/bin/python train/plot_returns.py --metric eval/territory
```

The `games/` numbers average the last 100 training games, which are sampled and very noisy (one batch of 8 games can swing by thousands). The `eval/` numbers are cleaner: after the first update and then every 50 (`--eval-every`), the model plays 4 full games (`--eval-games`) from the same fixed seeds, taking its most likely action. The same games are replayed each time, so the numbers change only when the model does. Each evaluation takes about 45 seconds.

PPO limits how far the policy can move in one update by clipping each sample's probability ratio. By default this is done per division (`--ratio division`). With one ratio for all ~100 divisions together (`--ratio joint`, the first version), most samples hit the limit and stop contributing to learning. Runs started before this option existed resume with `joint`.

It uses the Mac's GPU (MPS) when available, at about 85 steps per second with 8 games.

## Going below the environment

`env.world` is the simulator itself. You can use it directly for scripted tests. Its state is NumPy arrays (`w.control`, `w.loc`, `w.org`, ...), and `alive_units()` / `units_at()` return views of divisions you can read and set by attribute:

```python
from src.npsim import World

w = World(seed=0)
u = w.alive_units(0)[0]                        # a West division
enemy = [j for j in w.moves[u.loc] if w.control[j] == 1]
w.order(u, ("move", enemy[0]))                 # or "hold" / "auto"
for _ in range(48):
    events = w.step_hour()                     # e.g. ("capture", side, province, vp)
print(u.org, u.hp, len(w.battles))
```

## Archive

The first, pure-Python version of the simulator and environment (list observations, no NumPy needed) is in `src/archive/`. It still runs, and the tests use it as the reference:

```bash
python3 -m unittest src.archive.test_sim
```

## Other tools

| Command | What it does |
|---|---|
| `venv/bin/python -m src.demo` | combat-only sanity checks (no map) |
| `venv/bin/python src/build_adjacency_list.py` | rewrite `src/adjacency_list.txt` (needs Pillow) |
| `venv/bin/python -c "from src import mapdata; mapdata.load(rebuild=True)"` | rebuild the map cache after editing `src/map/` (needs Pillow) |
