# HOI4 Micro RL: Project Handoff

Summary of a planning and research conversation (Nov 30 – Dec 10, 2026) about training a reinforcement-learning agent to do Hearts of Iron IV land-combat micro. Intended as context for a Claude Code session.

---

## 1. Goal and decisions so far

- **Goal:** train an RL agent for HOI4 *micro* (division movement and attacks), not economy/production.
- **Map:** a **1v1 competition map mod**. The user inspected its `map/definition.csv`: the map has **384 provinces** (not yet confirmed how many are land vs. sea/lake; row 0 is a placeholder).
- **Core approach (agreed):** build a **custom simulator** of HOI4 land combat and movement, train in it (fast, parallel), and only use the real game for validation/deployment later.
- **Main concern:** reproducing combat stats and dynamics *faithfully enough*. Plan is to calibrate against the in-game `combat_analyzer` console command.

### Why not train in the real game
- No API, no headless mode, closed-source Clausewitz engine.
- Observation would need screen reading, memory reading, or a mod that logs state to `game.log` (the mod route is most practical).
- Mod scripts/console can't issue per-division move orders, so actions require simulated mouse/keyboard input.
- Throughput: max speed 5, GUI per instance, hard to parallelize → far too few episodes for RL from scratch.

---

## 2. Combat model (what the community has worked out)

Source: HOI4 wiki "Land battle" page (v1.19.4.1) plus `common/defines/00_defines.lua`. Numbers should be loaded from **the mod's own defines**, since they change between patches.

**Hourly loop**
- Combat resolves in one-hour rounds; attacks and defenses reset each hour.
- Attacks per hour = `round(hardness-blended attack / 10)`; defenses per hour = `round(defense / 10)` (defender) or `round(breakthrough / 10)` (attacker).
- `round(x) = floor(x) + Bernoulli(frac(x))` (random rounding).
- Hardness blend: `(1 - hardness) * soft_attack + hardness * hard_attack` (hardness of the *target*).

**Hits**
- Each attack consumes one of the target's defenses if any remain.
- Hit chance 10% while defenses remain (`BASE_CHANCE_TO_AVOID_HIT = 90`), 40% once exhausted (`CHANCE_TO_AVOID_HIT_AT_NO_DEF = 60`).

**Damage per hit**
- Strength: `d2 × 0.06 × modifiers` (`LAND_COMBAT_STR_DICE_SIZE = 2`, `LAND_COMBAT_STR_DAMAGE_MODIFIER = 0.06`).
- Organization: `d4 × 0.053 × modifiers` (`LAND_COMBAT_ORG_DICE_SIZE = 4`, `LAND_COMBAT_ORG_DAMAGE_MODIFIER = 0.053`).
- Org die becomes d6 if an armored attacker hits a target with insufficient piercing (`LAND_COMBAT_ORG_ARMOR_ON_SOFT_DICE_SIZE = 6`).
- Armor vs piercing reduces damage taken by armored targets (thresholds/values in defines; exact application unclear).
- Damage output scales down in 10% HP steps (90–99% HP → 90% output).

**Targeting**
- Coordinated share to a priority target = `35% + coordination × (1 + initiative)`, capped at 90%; rest spread over an engagement list by width.
- Priority favors effective attack (hard attack weighted 1.2), penalizes unpierced armor, favors low-org targets.

**Width / reserves / stacking**
- Overwidth penalty `-100% × (front_width − battle_width) / battle_width`, capped at -33%.
- Reserves join with 2%/hour chance (`REINFORCE_CHANCE = 0.02`).
- Stacking: -2% per division over `5 + 3 × (extra attack directions)`.

**Modifiers (multiplicative)**
- River -30% / -60% (attacker), night -50%, fort -15%/level (attacker; extra directions cancel levels), encirclement -30% (defender), low supply (various), planning up to +30%, entrenchment +2%/point, commander +2.5%/skill.

**Known gaps in the public math**
- Org-ratio and collateral formulas (shown only as images on the wiki), exact piercing-threshold application, detailed retreat/shatter rules, tactics.

**Calibration tool:** `combat_analyzer [tag] [tag] [oob1] [oob2] [num_runs] [num_days]` runs battles in the real engine and prints averages. Plan: write matching OOB files for standard matchups and build a test suite comparing simulator averages (org/str loss, battle length) to the game.

---

## 3. Code written so far

Location in the chat workspace: `hoi4sim/combat.py` and `hoi4sim/demo.py` (delivered to the user as files).

### `combat.py`
- `CombatDefines` (frozen dataclass): all numbers above as parameters, plus `damage_scale` (calibration knob) and `piercing_interpolate` (alternative armor rule).
- `Division`: width, max_org, max_hp, soft/hard attack, defense, breakthrough, armor, piercing, hardness, coordination, initiative, reinforce_chance_mult; runtime org/hp/status.
- `Side`: divisions, `is_attacker`, external `attack_mult`, `defense_mult`, `damage_mult`; frontline/reserves/out lists.
- `Battle`: `battle_width`, `attack_directions`, seeded RNG. `combat_round()` does one hour:
  1. reserves try to join (width rules)
  2. side factors = external mults × width penalty × stacking penalty
  3. per-division defenses for the hour
  4. attacks per target (coordinated + width-split shares), random rounding
  5. attacks against each target shuffled together, then resolved against its defense pool
  6. damage applied simultaneously; 0 org → retreated, 0 HP → destroyed
- `Battle.run()` loops until one side has no fighters. Helpers: `combine_modifiers`, `random_round`, `width_penalty`, `stacking_penalty`, `armor_damage_factor`, `priority_score`, `assign_targets`.

**Assumptions (marked `# ASSUMPTION` in code), all to verify via `combat_analyzer`:**
- `damage_scale = 1.0` (literal wiki); battle lengths may be too long.
- Piercing/armor: step function on piercing/armor ratio, applied to both org and HP damage.
- Output floor of one 10% step at very low HP.
- Priority score org term: placeholder `2 - org/max_org`.
- Engagement list: random subset of enemy frontline covering 2× own width.
- Width and stacking penalties applied to both attack and defense/breakthrough.
- Retreat destination left to the (future) map layer.

### `demo.py` results (illustrative made-up stats, not from game files)
- 4 inf vs 4 inf, plains: ~8 days; defender keeps ~80–95% HP.
- 6 inf vs 3 inf: ~16 days.
- River (-30%) hurts the attacker; outnumbering wins.
- Tanks vs infantry: faster win when infantry can't pierce (4.2 vs 5.8 days).
- Speed: ~13 ms per battle in plain Python.
- **Suspicion:** battles last too long → calibrate `damage_scale` against `combat_analyzer`.

---

## 4. Simulator / environment design (planned)

**Data extraction from the mod** (plain-text Paradox files)
- `map/definition.csv` (province id, RGB, land/sea/lake, terrain), `provinces.bmp` (scan adjacent pixels for adjacency), `adjacencies.csv` (straits/impassable), rivers bitmap (river crossings as edge features), `history/states` (VPs, supply), supply nodes/railways.
- Units: `common/units`, `common/units/equipment`, mod templates. Defines: `00_defines.lua`.
- Next step requested from user: attach `definition.csv`, `provinces.bmp`, `adjacencies.csv`, rivers bitmap → write extraction script that builds the province graph and draws it for visual check.

**Staged mechanics**
1. Graph + movement (travel time from terrain/speed/infrastructure; hourly ticks).
2. Core land combat (done as v0 above).
3. Encirclement and supply (cut-off pockets lose supply/org; fully surrounded pockets destroyed).
4. Later/maybe: air as flat modifiers, planning, entrenchment, generals; skip naval and production initially.

**Observation:** per-province feature row (~20–40 features): static (terrain, width, VPs, supply, infrastructure, forts) + dynamic (owner/controller, aggregated own/enemy division stats, battle flag, entrenchment). ~384 × 32 per player per step. Edges ~1,000 with river-size feature.

**Interface:** two-player PettingZoo environment → self-play. Keep state as fixed-size arrays so a later port to JAX (JaxMARL/SMAX-style) is mechanical.

**Reward:** win condition (VPs/territory) + shaped rewards for enemy strength destroyed and encirclements, annealed over training.

**Training regimen:** self-play against a pool of past versions (AlphaStar-style league: main agents + exploiters, prioritized fictitious self-play) to avoid strategy cycling.

---

## 5. Action-space discussion

**Palma et al. (hex wargame):** one fixed tensor `(9S + 3) × H × W` (S = stack limit): 6S move planes (per hex direction × stack level), S+2 attack planes (target, select attackers one by one, confirm), 1 reinforcement plane, S "don't move", S "don't attack". Moves one hex per action; attacks take several steps. **User dislikes this setup.** Problems: tied to grid geometry and stack slots, mostly masked, coordinated orders take many steps.

**AlphaStar (Vinyals et al.):** autoregressive "function call with typed arguments": action type (MLP) → delay (when to act next) → queued → selected units (pointer network over unit list, any subset) → target unit (attention) or target point (256×256 via deconv ResNet). ~10²⁶ actions per step, never enumerated. Heads treated as independent for V-trace.

**Proposed for HOI4 (AlphaStar-style "what / who / where / when"):**
- What: small set (move/attack, hold, retreat, reinforce).
- Who: pointer network selecting a subset of divisions (enables multi-direction attacks in one action).
- Where: attention over province embeddings from the graph network, masked to sensible targets.
- When: delay head (e.g., "act again in 12 game hours") to handle time-extended orders and credit assignment.

**Caveats / alternatives:**
- AlphaStar relied heavily on supervised pretraining from 971k human replays; we have none → bootstrap with a scripted opponent, a few recorded games, or start with single-division selection and grow (Growing Action Spaces).
- One order per step may bottleneck repositioning a whole front → hybrid: Gym-µRTS-style per-division head (hold / move to neighbor k, masked) + autoregressive head for coordinated attacks. Compare both in the simulator.
- Use invalid action masking (Huang & Ontañón), not negative rewards for illegal actions.

---

## 6. Network / recurrence notes

- Graph neural network (or transformer with provinces as tokens) over the province graph; GNNs beat CNNs on long-range board dependencies (Hex study).
- **Palma's recurrence** is *depth* recurrence ("Recall" architecture from Deep Thinking): a weight-shared conv block applied n times in one forward pass, with the input re-concatenated each pass; trained with progressive loss `L = (1-α)·L_maxIters + α·L_progressive`. Intended to extrapolate to bigger maps with more passes; **it failed** (worse than a 12-block ResNet; more passes didn't help).
- **Idea for HOI4:** encirclement detection is maze-like reachability, where Deep Thinking *did* extrapolate. Try a weight-shared message-passing layer run a variable number of passes, with input recall. Separate from temporal recurrence (LSTM/GRU across steps), which is still needed for fog of war and in-progress battles.

---

## 7. What makes HOI4 interesting (possible research angle)

- Encirclement = global supply-path reachability → tests long-range reasoning in GNNs. **Most promising publishable angle**, with real-engine validation.
- Orders are time-extended (hours/days) → options / semi-MDP, "how often to act".
- Units retreat and recover org rather than die → push/recover rhythm, timing.
- Colonel Blotto-like force allocation across a front → mixed strategies, feints; argues for league/DeepNash methods.
- Low reflex ceiling vs. other RTS.
- Sim-to-real gap is measurable via `combat_analyzer`.

---

## 8. Related project: noahsabaj/HOI4-AI

- Plays the real game from pixels (Qwen3.5-0.8B vision tower), outputs mouse/keyboard (32×32 cell then sub-position), GRU memory; behaviour cloning, inverse dynamics, recurrent PPO, hierarchical intents. Rust Windows capture/input worker. MIT or Apache-2.0.
- Status (early Oct 2026 copies): research prototype, **no trained combat agent**. Learned policy 0/8 live games. Scripted player beats built-in AI 11/13 recently (26/41 overall); timing-sensitive (hold ≥90 s before attacking).
- Useful to us: (a) its `game.log` "state channel" (0 parse errors, ~0.5 s latency, ~1.6 KB/game day) validates the mod-log bridge idea; (b) its scripted player as an opponent baseline; (c) its win predictor (75/84/89% accuracy by game third) as a value-function sanity check; (d) its capture/input worker for deploying policies in the real game; (e) evidence that real-game evaluation is very expensive (~430 games/arm to separate 90% vs 95%).

---

## 9. Literature list (with relevance)

**Action spaces**
- Huang & Ontañón 2022, invalid action masking (masking is a valid policy gradient; scales better than negative rewards).
- Huang et al. 2021, Gym-µRTS (unit vs. player action space; GridNet; single-GPU training).
- Farquhar et al. 2020, Growing Action Spaces (curriculum of restricted → full action space; StarCraft micro).
- Vinyals et al. 2019, AlphaStar (autoregressive heads, pointer network, league training).

**Training regimens**
- AlphaStar League (main agents, main/league exploiters, PFSP).
- OpenAI 2019, Dota 2 / OpenAI Five (self-play with past versions; "surgery").
- Perolat et al. 2022, DeepNash/Stratego (R-NaD converges instead of cycling).
- Yu et al. 2022, MAPPO (strong PPO baseline for multi-agent).

**State modeling**
- Zambaldi et al. 2019, Relational deep RL (self-attention over entities).
- Jiang et al. 2020, DGN (graph convolutional multi-agent RL).
- GNNs vs CNNs for Hex (arXiv 2311.13414).

**Wargames / environments / tooling**
- Palma et al. 2025, Hex and Counter Wargames (AlphaZero + Recall recurrent CNN; code: github.com/guilherme439/NuZero).
- Hierarchical RL wargaming (arXiv 2408.13333).
- Alan Turing Institute wargaming AI survey (arXiv 2009.08922).
- CivRealm (ICLR 2024): RL fine in mini-games, struggles in full game → keep scope tight.
- JaxMARL (SMAX = JAX reimplementation of SMAC without the game engine; template for our JAX port).

---

## 10. ACM citations (for slides)

```
Shengyi Huang and Santiago Ontañón. 2022. A Closer Look at Invalid Action Masking in Policy Gradient Algorithms. The International FLAIRS Conference Proceedings 35 (2022). https://doi.org/10.32473/flairs.v35i.130584

noahsabaj. 2026. HOI4-AI. GitHub repository. Retrieved December 9, 2026 from https://github.com/noahsabaj/HOI4-AI

Guilherme Palma, Pedro A. Santos, and João Dias. 2025. Playing Hex and Counter Wargames using Reinforcement Learning and Recurrent Neural Networks. arXiv:2502.13918. Retrieved from https://doi.org/10.48550/arXiv.2502.13918

Oriol Vinyals, Igor Babuschkin, Wojciech M. Czarnecki, et al. 2019. Grandmaster level in StarCraft II using multi-agent reinforcement learning. Nature 575, 7782 (November 2019), 350–354. https://doi.org/10.1038/s41586-019-1724-z
```
(To confirm: repo author's real name, Nature issue number, whether Palma has a proceedings version.)

---

## 11. Next steps (suggested order)

1. **Map extraction script:** parse `definition.csv`, scan `provinces.bmp` for adjacency, apply `adjacencies.csv` and rivers; filter sea/lake; output province graph + feature tables; render it for visual comparison with the in-game map.
2. **Load real stats:** parse the mod's `00_defines.lua`, unit/equipment files, and templates into `CombatDefines` and `Division` objects.
3. **Calibration harness:** generate `combat_analyzer` OOB files for standard matchups (infantry vs infantry on plains, tanks vs under-piercing infantry, river crossing, overwidth), run in-game, and write tests comparing simulator averages; tune `damage_scale` and the `# ASSUMPTION` choices.
4. **Movement + map layer:** travel times, retreat destinations, battles attached to provinces.
5. **Supply + encirclement.**
6. **PettingZoo two-player env** with masked actions; scripted "hold the line" opponent.
7. **First training run:** PPO vs scripted opponent on a small scenario; then self-play with a pool of past versions.
8. **Profile, then port hot paths to NumPy/JAX** for thousands of parallel games.
9. Later: real-game bridge (mod logging to `game.log` for state; input automation, possibly reusing HOI4-AI's worker).
