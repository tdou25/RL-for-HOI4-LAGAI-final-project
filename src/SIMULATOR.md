# HOI4 micro simulator

A NumPy simulator of land combat and movement on the 1v1 mod's map, with a two-player environment for RL whose observations are laid out for graph neural networks. Pillow is needed only to rebuild the map cache or render. The original pure-Python version is in `archive/` (see [Archive](#archive)).

```bash
venv/bin/python -m unittest src.test_npsim -v          # tests
venv/bin/python -c "
from src.npenv import GraphEnv
from src.nppolicies import greedy_attack, hold_the_line
env = GraphEnv(); obs, _ = env.reset(seed=0)
while env.agents:
    obs, r, term, trunc, info = env.step({'west': greedy_attack(obs['west'], env.graph),
                                          'east': hold_the_line(obs['east'])})
env.render('end.png')"
```

## Files

| File | What it does |
|---|---|
| `pdx.py` | Parser for Paradox script and `00_defines.lua` |
| `mapdata.py` | Province graph from `map/` (borders, river crossings, centroids, `adjacencies.csv`); cached in `data/mapgraph.json` |
| `gamedata.py` | Loads `sim_ref/`: defines, terrain, units, equipment, templates, OOBs, states, capitals; computes division stats |
| `combat.py` | One-hour combat round (unchanged rules; per-division `atk_mod`/`def_mod` added) |
| `npsim.py` | `World`: hourly loop (battles, movement, retreat, capture, supply, encirclement, recovery, capitulation) on array state; `SimConfig` |
| `npfronts.py` | Front detection and the front-line AI for divisions in auto mode |
| `npenv.py` | `GraphEnv` / `VecGraphEnv`: two-player, per-division actions, masks, fog of war, rewards (`RewardConfig`), graph-shaped observations |
| `nppolicies.py` | Baselines: `hold_the_line`, `random_policy`, `greedy_attack` (and the first version, `greedy_attack_naive`) |
| `render.py` | PNG of the current state over the real province shapes |
| `test_npsim.py` | Tests, including checks against the archived pure-Python version |
| `archive/` | The original pure-Python `sim.py`, `fronts.py`, `env.py`, `policies.py` and `test_sim.py` |

## What's loaded from the game files

- **Map:** the 384 land provinces in WST/EST-owned states (192 each), 986 edges (48 small-river crossings, 4 strait crossings, 23 impassable). Terrain from `definition.csv`; infrastructure and VPs (8 per side, 100 each) from `history/states`.
- **Starting forces:** 20 divisions per side from `WEST_STARTING`/`EAST_STARTING` (template "Garrison Infantry Unit", same composition as "Reserve Unit": 7 infantry, 2 artillery, engineer). Their stats: 95 soft attack, 198.2 defence, 37.5 breakthrough, width 20, 44 org, 178.2 HP, 4 km/h, max entrenchment 8.4.
- **Other templates** from the other OOB files (marines, mountaineers, paratroopers, motorized) are available for spawning. Tank templates load but their stats are wrong: tanks need chassis variants (`create_equipment_variant`), which aren't modelled.
- **Reinforcements** (`SimConfig.reinforcements`, off by default): every 45 days, 5 divisions per side at the capital in auto mode, infantry with 6–9 infantry and 0–2 artillery battalions plus an engineer (generated templates `"Infantry 6/0"` … `"Infantry 9/2"`), and in half the waves one `"Starting Medium Tank"` among them. Capped at 100 divisions per side.
- **Numbers** from `00_defines.lua` (combat, movement, org, supply, surrender) and `00_terrain.txt`.

## Mechanics per hour

1. **Battles.** A division ordered into a province holding enemy divisions attacks. Defenders are all enemy divisions there. The battle width is the terrain width plus the support width for each attack direction beyond the first.
2. **Combat round** (`combat.py`) with per-division modifiers, summed:
   - attacker: terrain attack penalty, battalion terrain modifiers, river (-30% small, -60% large) or strait crossing, supply, encirclement
   - defender: entrenchment (+2%/level), battalion terrain modifiers, engineer river bonus, supply, encirclement
3. **Breaking.** A defender at 0 org retreats to the adjacent own province that is safest and closest to its capital. If there is none, it's destroyed (shattered). An attacker at 0 org stops attacking and stays put. 0 HP means destroyed. A battle is won when the other side has no fighters left; for a defender win, at least one attacker must have broken.
4. **Movement.** Time to cross = distance between province centres × terrain movement cost ÷ speed. Speed is modified by infrastructure (-5% per missing level), river crossing, battalion terrain modifiers, supply, low org on hostile moves, and the retreat/withdraw bonus. Attackers advance at 33% speed during a battle but can't enter until it's won. Entering enemy territory captures it and costs 20% max org.
5. **Recovery.** Not moving and not fighting: org regenerates at the division's recovery rate, doubled below 25% org, halved above 80%, scaled by infrastructure and supply. HP reinforces at a fixed rate when in supply. Moving costs 0.2 org/hour. Divisions that stand still dig in at 1 level/day.
6. **Supply.** A division is in supply if connected to its capital through own territory. If cut off, after 72 h grace its org cap falls to 35%, it takes attrition, and speed and combat penalties ramp up over 30 days. Encirclement means out of supply.
7. **Capitulation.** A side capitulates when the enemy holds at least 80% of its VP value (7 of 8 VPs), from day 7 on.

## Front lines and auto mode

- **Fronts:** a front is a connected run of own provinces bordering enemy territory. At the start each side has three, of 3, 9 and 6 provinces (18 in total), separated by the lakes.
- **Auto divisions:** every division starts in auto. The front-line AI:
  - places all of them on the front at the start, split by front length (3 / 10 / 7)
  - puts one on every front province first, then stacks extras where the most visible enemy divisions are
  - sends new divisions from the capital to the front furthest below its length-proportional share
  - keeps divisions on their own front; if a front shifts, its divisions follow it to the nearest front
  - when a front has no divisions left, moves in the nearest division from a front that has two or more
- **Never attacks:** auto divisions only defend.
- **Manual control:** any `HOLD` or `MOVE` action takes a division out of auto; `AUTO` hands it back. With all-NOOP actions the side just holds the line.

The province-level front matches the game's, because both use the border between controlled territory. How the game spreads divisions along a front isn't public, so that part is an approximation.

## Environment

- **Agents:** `west` and `east`. One step is `hours_per_step` hours (default 1).
- **Actions per division slot** (`max_divisions` = 100): `0 NOOP`, `1 HOLD`, `2 AUTO`, and `3+k` move or attack into the k-th neighbour (`env.graph["neighbor_table"][loc, k]`, at most 9).
- **Masks:** `obs["action_mask"]` masks invalid actions. Retreating divisions can't be ordered, and divisions at 0 org can't attack.
- **Observation:** `node` (384 × 21), `edge` (1926 × 5), `division` (100 × 22), `division_loc`, `division_target`, `action_mask` (100 × 12) and `global` (7). Feature names are in `env.node_features` and the other `*_features` lists. The static graph (`edge_index`, static node and edge features, neighbour tables) is in `env.graph`. Shapes and contents are in the QUICKSTART.
- **Fog of war:** enemy divisions are visible only in provinces you control, provinces your divisions occupy, and their neighbours. Who controls each province is always visible. The `enemy_seen_*` features keep the last sighting of each province.
- **Rewards** (`RewardConfig`, all adjustable):

| Event | Reward |
|---|---|
| Battle won (as attacker or defender) | +1 |
| Province captured, no VP | +10 |
| VP province captured | +100 |
| Enemy division newly encircled | +25 each |
| Pocket loses a province | +25 per enemy division in that pocket |
| Encircled enemy division destroyed | +25 each |
| Enemy capitulates (episode ends) | +300 |

  A capture pays the winner only the first time that side takes that tile in an episode, so trading a tile back and forth earns nothing (`capture_once_per_tile`). The loser of every event gets the same amount negated, and that has no limit: losing a tile you've lost before still costs -10, and losing a battle costs -1 (`loser_penalty`). In the info breakdown the loser's entries appear as `lost_<event>`. `zero_sum=True` is still there, but with the loser penalty on it double-counts, so leave it off.

## Archive

`archive/` holds the first version: pure Python, standard library only, observations as nested lists (`province` 384 × 28, `division` 48 × 17, no edge features). It still runs (`python3 -m unittest src.archive.test_sim`), and `test_npsim.py` uses it as the reference. The NumPy version keeps its rules. The differences:

- All battles fight their hour at the same time. In the archive, a division fighting two battles took the first battle's damage before fighting the second.
- Every division's speed is computed before anyone arrives. Arrivals are then handled one by one in random order, as in the archive.
- Shortest paths for the front AI use Bellman-Ford over many start provinces at once, cached until control changes. The distances are the same as the archive's Dijkstra; on ties, a different but equally short path may be chosen.
- There is one NumPy random generator. A given seed plays out differently from the archive, with the same distributions.

`test_npsim.py` checks fronts, supply, pockets, vision, shortest paths, movement times and starting placement against the archive exactly, and battles statistically.

## Not modelled (by request or for now)

- **Excluded at your request:** air, generals, battle planning, forts.
- **Not built yet:**
  - night
  - experience
  - techs and the `doctrine_spirit` idea (its definition isn't in `sim_ref`)
  - equipment stockpiles (reinforcement doesn't consume equipment)
  - railways and supply hubs (supply is connectivity only)
  - strategic redeployment
  - weather (the strategic regions have none)

## Assumptions to check against the real game

Everything marked `# ASSUMPTION` in the code. The ones most likely to matter:

1. **Distance scale:** `km_per_pixel = 7.1`, so an average border crossing is about 90 km, or about 23 h for infantry on plains with infrastructure 5. Check with timed moves.
2. **Combat damage:** combat damage scale and battle length (see `combat.py`). Calibrate with `combat_analyzer`.
3. **Modifier stacking:** modifiers on the same stat are added, then applied as (1 + sum).
4. **Division stats:** the division's terrain modifiers are the mean over line battalions plus the sum over support companies. Max entrenchment is 5 plus the division's entrenchment stat.
5. **Equipment:** the model is the newest one with year ≤ 1936. There are no technology files, so this is checked against the starting techs.
6. **Reinforcement and attrition rates:** HP reinforcement is 0.2% of max HP per hour; out-of-supply attrition is 2%/day at full effect.
7. **Strait crossings:** attacking over one counts as a large river plus the battalions' amphibious modifiers.
8. **Overrun:** a retreating division whose province is captured finishes its retreat if its destination is still friendly; otherwise it's overrun.
9. **River detection:** a border counts as a river crossing if at least 2 river pixels touch it.
