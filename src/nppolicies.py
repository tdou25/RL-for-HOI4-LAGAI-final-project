"""Baseline policies for GraphEnv (src/npenv.py). Each takes one agent's
observation (and the static graph) and returns a (D,) int array of actions.
hold_the_line, random_policy and greedy_attack_naive behave like
src/archive/policies.py; greedy_attack is the improved scripted attacker."""
from __future__ import annotations

import numpy as np

from .npenv import AUTO, MOVE0, NOOP
from .npenv import DIVISION_FEATURES as DF
from .npenv import NODE_FEATURES as NF

_VALID, _ORG, _ATTACKING, _AUTO = (DF.index(k) for k in ("valid", "org", "attacking", "auto"))
_RETREATING = DF.index("retreating")
_CTRL, _EDIVS = NF.index("controlled_by_me"), NF.index("enemy_divisions")


def hold_the_line(obs: dict, graph: dict = None) -> np.ndarray:
    """Do nothing: every division stays with the front-line AI."""
    return np.zeros(len(obs["action_mask"]), np.int64)


def random_policy(obs: dict, rng: np.random.Generator, p_act: float = 0.02) -> np.ndarray:
    """Each step, each division issues a random valid non-NOOP order with probability p_act."""
    m = obs["action_mask"].copy()
    m[:, NOOP] = False
    act = (obs["division"][:, _VALID] > 0) & m.any(1) & (rng.random(len(m)) < p_act)
    # pick uniformly among valid actions: random scores, invalid -> -1
    score = np.where(m, rng.random(m.shape), -1.0)
    return np.where(act, score.argmax(1), NOOP).astype(np.int64)


def greedy_attack(obs: dict, graph: dict, start_org: float = 0.8, stop_org: float = 0.6) -> np.ndarray:
    """Scripted attacker.

    - A division that is already moving keeps going (NOOP) while the move is
      still possible and the target is still enemy-held. It only gives up on an
      attack into defended ground if its organisation falls below stop_org.
    - An idle division next to an empty enemy-held province advances into it at
      any organisation (no fight needed).
    - Otherwise an idle division with organisation >= start_org attacks the
      adjacent enemy-held province with the fewest visible enemy divisions.
    - The rest are left to the front AI (AUTO).
    The gap between start_org and stop_org stops divisions flipping between
    attacking and auto around a single threshold.
    """
    div, mask, node = obs["division"], obs["action_mask"], obs["node"]
    D = len(div)
    rows = np.arange(D)
    valid = div[:, _VALID] > 0
    org = div[:, _ORG]
    loc = np.maximum(obs["division_loc"], 0)
    nb = graph["neighbor_table"][loc]                       # (D, K)
    nbs = np.maximum(nb, 0)
    hostile = (nb >= 0) & (node[nbs, _CTRL] <= 0)
    edivs = node[nbs, _EDIVS]
    ok = mask[:, MOVE0:] & hostile                          # attacks the mask allows
    empty = ok & (edivs <= 0)

    # new attacks: empty provinces first (any org), then the weakest defended one
    key = np.where(empty, -1.0, np.where(ok, edivs, np.inf))
    best = key.argmin(1)
    has_empty = empty.any(1)
    can_attack = ok.any(1) & (org >= start_org)
    acts = np.where(has_empty | can_attack, MOVE0 + best, np.where(div[:, _AUTO] > 0, NOOP, AUTO))

    # keep going with a move already under way
    tgt = obs["division_target"]
    slot = (nb == tgt[:, None]) & (tgt[:, None] >= 0)       # (D, K) which neighbour is the target
    on_way = slot.any(1)
    k = slot.argmax(1)
    # A move into an empty province keeps going even at 0 organisation: the mask forbids
    # *ordering* that move, but the sim still carries it out (slowly). Without this the
    # division went to auto, lost its progress, recovered a little and started over, forever.
    still_ok = on_way & hostile[rows, k] & (mask[rows, MOVE0 + k] | (edivs[rows, k] <= 0))
    still_ok &= (edivs[rows, k] <= 0) | (org >= stop_org)   # give up a defended target only when worn out
    acts = np.where(still_ok, NOOP, acts)

    acts = np.where((div[:, _ATTACKING] > 0) | (div[:, _RETREATING] > 0) | ~valid, NOOP, acts)
    acts = np.where(mask[rows, acts], acts, NOOP)           # e.g. AUTO while retreating
    return acts.astype(np.int64)


def greedy_attack_naive(obs: dict, graph: dict, min_org: float = 0.7) -> np.ndarray:
    """The first scripted attacker, kept for comparison. Divisions above min_org
    attack the adjacent enemy-held province with the fewest visible enemy
    divisions; others go back to auto. It re-decides every step, so most moves
    (about 28 h per border for infantry) are abandoned part-way."""
    div, mask, node = obs["division"], obs["action_mask"], obs["node"]
    D = len(div)
    acts = np.zeros(D, np.int64)
    valid = div[:, _VALID] > 0
    loc = np.maximum(obs["division_loc"], 0)
    nb = graph["neighbor_table"][loc]                       # (D, K)
    nbs = np.maximum(nb, 0)
    ok = mask[:, MOVE0:] & (nb >= 0) & (node[nbs, _CTRL] <= 0)
    key = np.where(ok, node[nbs, _EDIVS], np.inf)
    best = key.argmin(1)
    has = ok.any(1)
    low = div[:, _ORG] < min_org
    attacking = div[:, _ATTACKING] > 0
    acts = np.where(has, MOVE0 + best, NOOP)
    acts = np.where(low, np.where(div[:, _AUTO] > 0, NOOP, AUTO), acts)
    acts = np.where(attacking | ~valid, NOOP, acts)
    acts = np.where(mask[np.arange(D), acts], acts, NOOP)    # e.g. AUTO while retreating
    return acts.astype(np.int64)
