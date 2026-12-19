"""Baseline policies for Hoi4MicroEnv. Each takes one agent's observation and
returns a list of per-slot actions."""
from __future__ import annotations

import random

from .env import AUTO, HOLD, MOVE0, NOOP


def hold_the_line(obs: dict) -> list[int]:
    """Do nothing: every division stays with the front-line AI (defensive)."""
    return [NOOP] * len(obs["action_mask"])


def random_policy(obs: dict, rng: random.Random, p_act: float = 0.02) -> list[int]:
    """Each hour, each division issues a random valid order with probability p_act."""
    acts = []
    for m, row in zip(obs["action_mask"], obs["division"]):
        if not row[0] or rng.random() >= p_act:
            acts.append(NOOP)
            continue
        valid = [a for a, ok in enumerate(m) if ok and a != NOOP]
        acts.append(rng.choice(valid) if valid else NOOP)
    return acts


def greedy_attack(obs: dict, neighbors: list[list[int]], min_org: float = 0.7) -> list[int]:
    """Scripted attacker: any division above min_org attacks the weakest visible
    adjacent enemy-held province; broken divisions go back to auto."""
    prov = obs["province"]
    from .env import PROVINCE_FEATURES as F
    ctrl = F.index("controlled_by_me")
    edivs = F.index("enemy_divisions")
    acts = []
    for slot, (m, row) in enumerate(zip(obs["action_mask"], obs["division"])):
        if not row[0]:
            acts.append(NOOP)
            continue
        loc = obs["division_loc"][slot]
        org, attacking, auto = row[1], row[7], row[9]
        if attacking:
            acts.append(NOOP)
            continue
        if org < min_org:
            acts.append(NOOP if auto else AUTO)
            continue
        best, best_k = None, None
        for k, j in enumerate(neighbors[loc]):
            if not m[MOVE0 + k] or prov[j][ctrl] > 0:
                continue
            key = prov[j][edivs]
            if best is None or key < best:
                best, best_k = key, k
        acts.append(MOVE0 + best_k if best_k is not None else NOOP)
    return acts
