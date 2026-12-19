"""Monte Carlo sanity checks. Stats are rough illustrative numbers, not from game files."""
import statistics
import sys
from dataclasses import replace

from src.combat import Battle, CombatDefines, Division, Side, combine_modifiers


def infantry(name):  # roughly a 20-width 7/2 infantry division
    return Division(name, width=20, max_org=60, max_hp=200, soft_attack=95, hard_attack=8,
                    defense=270, breakthrough=40, piercing=15, hardness=0.0)


def tank(name):      # roughly a 40-width medium tank division
    return Division(name, width=40, max_org=30, max_hp=220, soft_attack=420, hard_attack=180,
                    defense=150, breakthrough=600, armor=55, piercing=60, hardness=0.75)


def sim(make_att, make_def, n_att, n_def, width=90, runs=200, att_mods=(), defines=CombatDefines()):
    wins, hours, def_hp = 0, [], []
    for seed in range(runs):
        a = Side([make_att(f"A{i}") for i in range(n_att)], is_attacker=True,
                 attack_mult=combine_modifiers(*att_mods), defense_mult=combine_modifiers(*att_mods))
        d = Side([make_def(f"D{i}") for i in range(n_def)], is_attacker=False)
        b = Battle(a, d, battle_width=width, defines=defines, seed=seed)
        w, h = b.run()
        wins += w == "attacker"
        hours.append(h)
        def_hp.append(sum(dv.hp for dv in d.divisions) / sum(dv.max_hp for dv in d.divisions))
    return wins / runs, statistics.median(hours), statistics.mean(def_hp)


def show(label, res):
    win, h, hp = res
    print(f"{label:<48} attacker wins {win:5.0%}   median {h:5.0f} h ({h/24:4.1f} d)   defender HP left {hp:4.0%}")


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    show("4 inf attack 4 inf, plains",            sim(infantry, infantry, 4, 4, runs=runs))
    show("4 inf attack 4 inf, across river -30%", sim(infantry, infantry, 4, 4, runs=runs, att_mods=(-0.3,)))
    show("6 inf attack 3 inf, plains",            sim(infantry, infantry, 6, 3, runs=runs))
    show("2 tanks attack 4 inf, plains",          sim(tank, infantry, 2, 4, runs=runs))
    good_at = lambda n: replace(infantry(n), piercing=60)
    show("2 tanks attack 4 inf that can pierce them", sim(tank, good_at, 2, 4, runs=runs))

    show("8 tanks attack 1 inf that can pierce them", sim(tank, good_at, 8, 1, runs=runs))
