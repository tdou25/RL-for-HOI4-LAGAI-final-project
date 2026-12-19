"""
HOI4-style land combat: a one-hour combat round plus a small battle driver.

Structure follows the HOI4 wiki "Land battle" page (v1.19.4.1) and NDefines.
Every number lives in CombatDefines so it can be overwritten from the mod's
00_defines.lua and calibrated against the in-game `combat_analyzer` command.

Places where the wiki is silent or ambiguous are marked  # ASSUMPTION  and are
the first things to check against combat_analyzer output.

Per hour:
  1. Reserves try to join the frontline (REINFORCE_CHANCE, width limits).
  2. Side-wide combat factor = external modifiers x width penalty x stacking.
  3. Each frontline division gets round(defense/10) defenses (defender) or
     round(breakthrough/10) (attacker) for this hour.
  4. Each division splits its attack across targets (coordinated share to a
     priority target, rest by width over an engagement list). Attacks on a
     target = round(hardness-blended attack * share * factor / 10).
  5. Attacks against a target are shuffled together; each consumes one of the
     target's defenses if available (10% hit chance), otherwise 40%.
  6. Each hit rolls d2 x 0.06 strength and d4 (d6 if armor beats piercing)
     x 0.053 organization damage, times armor reduction and damage modifiers.
  7. Damage applies simultaneously; divisions at 0 org leave combat
     (retreat), at 0 HP are destroyed.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------
# Defines
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CombatDefines:
    # Hit chance
    base_chance_to_avoid_hit: float = 90.0          # % while target has defenses left
    chance_to_avoid_hit_at_no_def: float = 60.0     # % once defenses are used up

    # Damage per hit
    str_dice_size: int = 2
    str_damage_modifier: float = 0.06
    org_dice_size: int = 4
    org_armor_on_soft_dice_size: int = 6
    org_damage_modifier: float = 0.053
    # ASSUMPTION: global scale on per-hit damage. 1.0 matches the wiki literally.
    # Calibrate battle length against combat_analyzer; the wiki formula alone
    # may not reproduce in-game org loss rates.
    damage_scale: float = 1.0

    # Armor vs piercing: ratio = piercing / armor, first threshold met wins.
    # ASSUMPTION: step function on piercing/armor ratio, applied to both org
    # and strength damage taken by the armored target. Wiki lists the defines
    # but not how they're applied. Set piercing_interpolate=True to try the
    # 1.11 dev-diary reading (linear between thresholds) instead.
    piercing_thresholds: tuple[float, ...] = (1.0, 0.75, 0.5, 0.0)
    piercing_threshold_damage_values: tuple[float, ...] = (1.0, 0.8, 0.65, 0.5)
    piercing_interpolate: bool = False

    # Targeting
    damage_split_on_first_target: float = 0.35
    max_coordinated_share: float = 0.90
    hard_attack_priority_weight: float = 1.2
    unpierced_priority_mult: float = 0.5
    engagement_width_mult: float = 2.0

    # Width / reinforcement / stacking
    combat_over_width_penalty: float = -1.0
    combat_over_width_penalty_max: float = -0.33
    reinforce_chance: float = 0.02
    combat_stacking_start: int = 5
    combat_stacking_extra: int = 3                   # per attack direction beyond the first
    combat_stacking_penalty: float = -0.02

    # Misc
    strength_output_step: float = 0.10               # output scales in 10% HP steps
    min_combat_factor: float = 0.01                  # final factor floor


DEFAULT_DEFINES = CombatDefines()


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Division:
    """Division-level combat stats, as shown in the division designer."""
    name: str
    width: float
    max_org: float
    max_hp: float
    soft_attack: float
    hard_attack: float
    defense: float
    breakthrough: float
    armor: float = 0.0
    piercing: float = 0.0
    hardness: float = 0.0            # 0..1
    coordination: float = 0.0        # from commander / doctrine, 0..~0.5
    initiative: float = 0.0
    reinforce_chance_mult: float = 1.0   # radio tech, signal company, etc.
    # Per-division factors for the current hour (terrain, river, entrenchment,
    # supply...). Set by the map layer before each round; 1.0 = no effect.
    atk_mod: float = 1.0                 # multiplies number of attacks
    def_mod: float = 1.0                 # multiplies defense / breakthrough
    org: Optional[float] = None
    hp: Optional[float] = None
    status: str = "ready"            # ready | front | reserve | retreated | destroyed

    def __post_init__(self) -> None:
        if self.org is None:
            self.org = self.max_org
        if self.hp is None:
            self.hp = self.max_hp

    @property
    def can_fight(self) -> bool:
        return self.org > 0 and self.hp > 0

    def output_factor(self, d: CombatDefines) -> float:
        """Attack output scales down in 10% HP steps (90-99% HP -> 90%)."""
        frac = self.hp / self.max_hp
        if frac >= 1.0:
            return 1.0
        step = d.strength_output_step
        # ASSUMPTION: floor at one step so a 5%-HP division still deals some damage.
        return max(step, math.floor(frac / step + 1e-9) * step)


@dataclass(eq=False)
class Side:
    divisions: list[Division]
    is_attacker: bool
    # Product of all external factors, e.g. combine_modifiers(-0.3, -0.5) for
    # a river + night. Applies to the number of attacks.
    attack_mult: float = 1.0
    # Applies to defense (defender) or breakthrough (attacker).
    defense_mult: float = 1.0
    # Multiplies damage per hit (tactics etc.). Wiki: other modifiers change
    # number of attacks, not damage per hit.
    damage_mult: float = 1.0
    frontline: list[Division] = field(default_factory=list)
    reserves: list[Division] = field(default_factory=list)
    out: list[Division] = field(default_factory=list)

    def front_width(self) -> float:
        return sum(dv.width for dv in self.frontline)

    def has_fighters(self) -> bool:
        return any(dv.can_fight for dv in self.frontline + self.reserves)


@dataclass
class RoundReport:
    hour: int
    attacks: dict[str, int] = field(default_factory=dict)       # by attacker name
    hits_taken: dict[str, int] = field(default_factory=dict)    # by target name
    org_damage: dict[str, float] = field(default_factory=dict)
    hp_damage: dict[str, float] = field(default_factory=dict)
    joined: list[str] = field(default_factory=list)
    left: list[tuple[str, str]] = field(default_factory=list)   # (name, status)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def combine_modifiers(*pcts: float, floor: float = DEFAULT_DEFINES.min_combat_factor) -> float:
    """Multiplicative stacking of percentage modifiers: combine_modifiers(-0.3, 0.2) = 0.7*1.2."""
    f = 1.0
    for p in pcts:
        f *= 1.0 + p
    return max(floor, f)


def random_round(x: float, rng: random.Random) -> int:
    """floor(x) + Bernoulli(frac(x)), as the game does."""
    if x <= 0:
        return 0
    base = math.floor(x)
    return base + (1 if rng.random() < x - base else 0)


def width_penalty(front_width: float, battle_width: float, d: CombatDefines) -> float:
    if front_width <= battle_width or battle_width <= 0:
        return 0.0
    p = d.combat_over_width_penalty * (front_width - battle_width) / battle_width
    return max(p, d.combat_over_width_penalty_max)


def stacking_penalty(n_front: int, attack_directions: int, d: CombatDefines) -> float:
    limit = d.combat_stacking_start + d.combat_stacking_extra * max(0, attack_directions - 1)
    return d.combat_stacking_penalty * max(0, n_front - limit)


def blended_attack(att: Division, target: Division) -> float:
    h = target.hardness
    return att.soft_attack * (1.0 - h) + att.hard_attack * h


def armor_damage_factor(attacker_piercing: float, target_armor: float, d: CombatDefines) -> float:
    """Damage multiplier on an armored target given the attacker's piercing."""
    if target_armor <= 0:
        return 1.0
    ratio = attacker_piercing / target_armor
    thr, val = d.piercing_thresholds, d.piercing_threshold_damage_values
    for i, t in enumerate(thr):
        if ratio >= t:
            if not d.piercing_interpolate or i == 0:
                return val[i]
            # linear between threshold i and i-1
            hi_t, lo_t = thr[i - 1], t
            w = (ratio - lo_t) / (hi_t - lo_t)
            return val[i] + w * (val[i - 1] - val[i])
    return val[-1]


def priority_score(att: Division, target: Division, d: CombatDefines) -> float:
    h = target.hardness
    score = att.soft_attack * (1.0 - h) + d.hard_attack_priority_weight * att.hard_attack * h
    if target.armor > att.piercing:
        score *= d.unpierced_priority_mult
    # ASSUMPTION: the wiki's org term is an image. Placeholder: favor low org
    # linearly, up to 2x for a target at 0 org.
    score *= 2.0 - target.org / target.max_org
    return score


def assign_targets(att: Division, enemies: list[Division], d: CombatDefines,
                   rng: random.Random) -> list[tuple[Division, float]]:
    """Return [(target, share_of_attack)] with shares summing to 1."""
    enemies = [e for e in enemies if e.can_fight]
    if not enemies:
        return []
    if len(enemies) == 1:
        return [(enemies[0], 1.0)]

    # ASSUMPTION: engagement list = random subset of enemy frontline covering
    # 2x own width (the wiki doesn't say how the list is ordered).
    order = enemies[:]
    rng.shuffle(order)
    cap = d.engagement_width_mult * att.width
    engaged, w = [], 0.0
    for e in order:
        engaged.append(e)
        w += e.width
        if w >= cap:
            break

    primary = max(engaged, key=lambda e: priority_score(att, e, d))
    coord = min(d.max_coordinated_share,
                d.damage_split_on_first_target + att.coordination * (1.0 + att.initiative))

    shares: dict[Division, float] = defaultdict(float)
    shares[primary] += coord
    total_w = sum(e.width for e in engaged)
    for e in engaged:
        shares[e] += (1.0 - coord) * e.width / total_w
    return list(shares.items())


# --------------------------------------------------------------------------
# Battle
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Battle:
    attacker: Side
    defender: Side
    battle_width: float                # terrain width + flanking width
    attack_directions: int = 1
    defines: CombatDefines = DEFAULT_DEFINES
    seed: Optional[int] = None
    hour: int = 0

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        for side in (self.attacker, self.defender):
            side.reserves = [dv for dv in side.divisions if dv.can_fight]
            for dv in side.reserves:
                dv.status = "reserve"
            # Initial deployment: fill the frontline deterministically.
            for dv in list(side.reserves):
                if self._can_join(side, dv):
                    self._join(side, dv)

    # -- frontline management ---------------------------------------------

    def _can_join(self, side: Side, dv: Division) -> bool:
        cur = side.front_width()
        if cur >= self.battle_width:
            return False
        after = width_penalty(cur + dv.width, self.battle_width, self.defines)
        return after >= self.defines.combat_over_width_penalty_max

    def _join(self, side: Side, dv: Division) -> None:
        side.reserves.remove(dv)
        side.frontline.append(dv)
        dv.status = "front"

    def _reinforce(self, side: Side, report: RoundReport) -> None:
        for dv in list(side.reserves):
            if not dv.can_fight:
                continue
            if self._can_join(side, dv) and \
                    self.rng.random() < self.defines.reinforce_chance * dv.reinforce_chance_mult:
                self._join(side, dv)
                report.joined.append(dv.name)

    def _side_factors(self, side: Side) -> tuple[float, float]:
        d = self.defines
        wp = width_penalty(side.front_width(), self.battle_width, d)
        sp = stacking_penalty(len(side.frontline), self.attack_directions, d)
        # ASSUMPTION: width and stacking penalties hit both attack and
        # defense/breakthrough.
        atk = max(d.min_combat_factor, side.attack_mult * (1 + wp) * (1 + sp))
        dfn = max(d.min_combat_factor, side.defense_mult * (1 + wp) * (1 + sp))
        return atk, dfn

    # -- the round ------------------------------------------------------------

    def combat_round(self) -> RoundReport:
        d, rng = self.defines, self.rng
        report = RoundReport(hour=self.hour)

        # 1. reinforcement (initial fill happened in __post_init__)
        if self.hour > 0:
            self._reinforce(self.attacker, report)
            self._reinforce(self.defender, report)

        sides = (self.attacker, self.defender)
        factors = {id(s): self._side_factors(s) for s in sides}

        # 2. defenses for this hour
        defenses: dict[Division, int] = {}
        for s in sides:
            _, dfn = factors[id(s)]
            for dv in s.frontline:
                stat = dv.breakthrough if s.is_attacker else dv.defense
                defenses[dv] = random_round(stat * dfn * dv.def_mod / 10.0, rng)

        # 3. generate attacks, grouped by target
        incoming: dict[Division, list[tuple[Division, Side]]] = defaultdict(list)
        for s, enemy in ((self.attacker, self.defender), (self.defender, self.attacker)):
            atk_factor, _ = factors[id(s)]
            for dv in s.frontline:
                out = dv.output_factor(d)
                n_total = 0
                for target, share in assign_targets(dv, enemy.frontline, d, rng):
                    n = random_round(blended_attack(dv, target) * share * atk_factor * dv.atk_mod
                                     * out / 10.0, rng)
                    incoming[target].extend([(dv, s)] * n)
                    n_total += n
                report.attacks[dv.name] = n_total

        # 4. resolve hits
        p_hit_def = 1.0 - d.base_chance_to_avoid_hit / 100.0
        p_hit_nodef = 1.0 - d.chance_to_avoid_hit_at_no_def / 100.0
        org_dmg: dict[Division, float] = defaultdict(float)
        hp_dmg: dict[Division, float] = defaultdict(float)
        hits: dict[Division, int] = defaultdict(int)

        for target, attacks in incoming.items():
            rng.shuffle(attacks)   # interleave attackers fairly against the defense pool
            for att, att_side in attacks:
                if defenses[target] > 0:
                    defenses[target] -= 1
                    p = p_hit_def
                else:
                    p = p_hit_nodef
                if rng.random() >= p:
                    continue
                hits[target] += 1
                mult = d.damage_scale * att_side.damage_mult * \
                    armor_damage_factor(att.piercing, target.armor, d)
                org_die = d.org_armor_on_soft_dice_size \
                    if (att.armor > 0 and att.armor > target.piercing) else d.org_dice_size
                hp_dmg[target] += rng.randint(1, d.str_dice_size) * d.str_damage_modifier * mult
                org_dmg[target] += rng.randint(1, org_die) * d.org_damage_modifier * mult

        # 5. apply simultaneously
        for dv in set(org_dmg) | set(hp_dmg):
            dv.org = max(0.0, dv.org - org_dmg[dv])
            dv.hp = max(0.0, dv.hp - hp_dmg[dv])
            report.org_damage[dv.name] = org_dmg[dv]
            report.hp_damage[dv.name] = hp_dmg[dv]
            report.hits_taken[dv.name] = hits[dv]

        # 6. remove broken divisions
        for s in sides:
            for dv in list(s.frontline):
                if dv.hp <= 0:
                    dv.status = "destroyed"
                elif dv.org <= 0:
                    # ASSUMPTION: retreat/shatter destination is handled by the
                    # map layer; here the division just leaves the battle.
                    dv.status = "retreated"
                else:
                    continue
                s.frontline.remove(dv)
                s.out.append(dv)
                report.left.append((dv.name, dv.status))

        self.hour += 1
        return report

    # -- driver -----------------------------------------------------------

    def winner(self) -> Optional[str]:
        if not self.defender.has_fighters():
            return "attacker"
        if not self.attacker.has_fighters():
            return "defender"
        return None

    def run(self, max_hours: int = 24 * 60, log: bool = False) -> tuple[Optional[str], int]:
        while self.hour < max_hours:
            w = self.winner()
            if w:
                return w, self.hour
            rep = self.combat_round()
            if log and (rep.left or rep.joined):
                print(f"h{rep.hour}: joined={rep.joined} left={rep.left}")
        return self.winner(), self.hour
