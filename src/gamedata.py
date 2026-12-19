"""Load everything static the simulator needs from sim_ref/ and src/map/.

    data = load_game_data()
    data.provinces      # playable land provinces (owned states only)
    data.templates      # {side: {template name: DivisionStats}}
    data.defines        # {section: {KEY: value}} from 00_defines.lua

Division stats are computed from the unit (battalion) and equipment files the
way the division designer adds them up. Things the files don't cover are
marked # ASSUMPTION.
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from . import mapdata
from .pdx import Block, parse_file, parse_lua_defines

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_REF_DIR = os.path.join(ROOT, "sim_ref")

LAND_TERRAINS = ("plains", "forest", "hills", "mountain", "urban", "jungle", "marsh", "desert")
SIDE_TAGS = ("WST", "EST")      # side 0 = West, side 1 = East
START_YEAR = 1936


# --------------------------------------------------------------------------
# Static records
# --------------------------------------------------------------------------

@dataclass
class TerrainInfo:
    name: str
    movement_cost: float = 1.0
    combat_width: float = 70.0
    combat_support_width: float = 35.0
    attack: float = 0.0            # units = { attack = ... }: attacker modifier
    attrition: float = 0.0


@dataclass
class ProvinceInfo:
    pid: int
    terrain: str
    state: int
    owner: int                     # side index
    infra: int
    vp: int
    centroid: tuple[float, float]
    coastal: bool


@dataclass
class EdgeInfo:
    a: int
    b: int
    distance_px: float
    river: int                     # 0 none, 1 small, 2 large
    kind: str                      # land | sea (strait crossing) | impassable
    through: int = -1


@dataclass
class TerrainMods:
    attack: float = 0.0
    defence: float = 0.0
    movement: float = 0.0


@dataclass
class DivisionStats:
    template: str
    width: float
    max_org: float
    max_hp: float
    soft_attack: float
    hard_attack: float
    defense: float
    breakthrough: float
    armor: float
    piercing: float
    hardness: float
    speed: float                   # km/h
    recovery_rate: float           # org regained per hour at base
    max_entrenchment: float
    supply_use: float
    terrain_mods: dict[str, TerrainMods] = field(default_factory=dict)
    battalions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def mods(self, key: str) -> TerrainMods:
        return self.terrain_mods.get(key, TerrainMods())


# --------------------------------------------------------------------------
# Equipment and units
# --------------------------------------------------------------------------

STAT_KEYS = ("soft_attack", "hard_attack", "defense", "breakthrough", "ap_attack",
             "armor_value", "hardness", "maximum_speed", "reliability")


def load_equipment(ref_dir: str) -> dict[str, dict]:
    raw: dict[str, Block] = {}
    for path in glob.glob(os.path.join(ref_dir, "units", "equipment", "*.txt")):
        root = parse_file(path)
        eqs = root.get("equipments")
        if isinstance(eqs, Block):
            for k, v in eqs:
                if k and isinstance(v, Block):
                    raw[k] = v

    resolved: dict[str, dict] = {}

    def resolve(name: str, depth: int = 0) -> dict:
        if name in resolved:
            return resolved[name]
        blk = raw.get(name)
        if blk is None or depth > 20:
            return {}
        base: dict = {}
        arch = blk.get("archetype")
        parent = blk.get("parent")
        if isinstance(arch, str):
            base.update(resolve(arch, depth + 1))
        if isinstance(parent, str):
            base.update(resolve(parent, depth + 1))
        for k in STAT_KEYS + ("year",):
            v = blk.get(k)
            if isinstance(v, (int, float)):
                base[k] = float(v)
        base["archetype"] = arch if isinstance(arch, str) else name
        base["is_archetype"] = blk.get("is_archetype") == "yes"
        resolved[name] = base
        return base

    for name in raw:
        resolve(name)
    return resolved


def pick_equipment(equipment: dict[str, dict], archetype: str, year: int = START_YEAR) -> Optional[str]:
    """Newest model of an archetype available by `year`.

    ASSUMPTION: we don't have common/technologies, so "available" means the
    model's `year` <= start year. West/East start with infantry_weapons1 and
    gw/interwar artillery, consistent with infantry_equipment_1 and
    artillery_equipment_1.
    """
    best, best_year = None, -1.0
    for name, e in equipment.items():
        if e.get("is_archetype") or e.get("archetype") != archetype:
            continue
        y = e.get("year", 0.0)
        if y <= year and y > best_year:
            best, best_year = name, y
    if best is None and archetype in equipment:
        return archetype
    return best


def load_units(ref_dir: str) -> dict[str, Block]:
    units: dict[str, Block] = {}
    for path in glob.glob(os.path.join(ref_dir, "units", "*.txt")):
        root = parse_file(path)
        su = root.get("sub_units")
        if isinstance(su, Block):
            for k, v in su:
                if k and isinstance(v, Block):
                    units[k] = v
    return units


def _num(blk: Block, key: str, default: float = 0.0) -> float:
    v = blk.get(key)
    return float(v) if isinstance(v, (int, float)) else default


def compute_division_stats(name: str, regiments: list[str], support: list[str],
                           units: dict[str, Block], equipment: dict[str, dict],
                           terrains: dict[str, TerrainInfo], defines: dict) -> DivisionStats:
    warnings: list[str] = []
    mil = defines.get("NMilitary", {})
    armor_vs_avg = float(mil.get("ARMOR_VS_AVERAGE", 0.4))

    totals = {k: 0.0 for k in ("soft_attack", "hard_attack", "defense", "breakthrough")}
    hp = org_sum = morale_sum = width = supply = entrench = 0.0
    hardness, armors, pierces, speeds = [], [], [], []
    n_bat = 0
    line_mods: dict[str, list[TerrainMods]] = {}
    support_mods: dict[str, TerrainMods] = {}
    terrain_keys = list(LAND_TERRAINS) + ["river", "amphibious", "fort"]
    categories_count: dict[str, int] = {}

    all_bats = [(u, False) for u in regiments] + [(u, True) for u in support]
    for uname, _ in all_bats:
        u = units.get(uname)
        if u is None:
            continue
        cats = u.get("categories")
        if isinstance(cats, Block):
            for c in cats.values():
                categories_count[str(c)] = categories_count.get(str(c), 0) + 1

    for uname, is_support in all_bats:
        u = units.get(uname)
        if u is None:
            warnings.append(f"unknown sub-unit {uname}")
            continue
        n_bat += 1
        # equipment stats: sum over the equipment types the battalion needs
        st = {k: 0.0 for k in ("soft_attack", "hard_attack", "defense", "breakthrough",
                               "ap_attack", "armor_value", "hardness")}
        bat_speed = None
        need = u.get("need")
        if isinstance(need, Block):
            for eq_arch, _amount in need:
                if eq_arch is None:
                    continue
                model = pick_equipment(equipment, eq_arch)
                e = equipment.get(model or "", {})
                if not e:
                    warnings.append(f"{uname}: no equipment model for {eq_arch}")
                    continue
                for k in st:
                    st[k] += e.get(k if k != "armor_value" else "armor_value", 0.0)
                if "maximum_speed" in e:
                    # the transport sets the pace (motorized = trucks, not rifles)
                    s = e["maximum_speed"]
                    bat_speed = s if bat_speed is None else max(bat_speed, s)
        # battalion modifiers on its own stats (e.g. engineer soft_attack = -0.5)
        for k, uk in (("soft_attack", "soft_attack"), ("hard_attack", "hard_attack"),
                      ("defense", "defense"), ("breakthrough", "breakthrough"),
                      ("ap_attack", "ap_attack"), ("armor_value", "armor_value")):
            m = u.get(uk)
            if isinstance(m, (int, float)):
                st[k] *= 1.0 + float(m)
        for k in totals:
            totals[k] += st[k]
        hardness.append(st["hardness"] if st["hardness"] else _num(u, "hardness"))
        armors.append(st["armor_value"])
        pierces.append(st["ap_attack"])
        hp += _num(u, "max_strength")
        org_sum += _num(u, "max_organisation")
        morale_sum += _num(u, "default_morale")
        width += _num(u, "combat_width")
        supply += _num(u, "supply_consumption")
        entrench += _num(u, "entrenchment")
        bm = u.get("battalion_mult")
        if isinstance(bm, Block) and isinstance(bm.get("category"), str):
            per = _num(bm, "entrenchment")
            entrench += per * categories_count.get(bm.get("category"), 0)
        if u.get("affects_speed") != "no" and bat_speed is not None:
            speeds.append(bat_speed * (1.0 + _num(u, "maximum_speed")))
        for tk in terrain_keys:
            tb = u.get(tk)
            if isinstance(tb, Block):
                tm = TerrainMods(_num(tb, "attack"), _num(tb, "defence"), _num(tb, "movement"))
            else:
                tm = TerrainMods()
            if is_support:
                s = support_mods.setdefault(tk, TerrainMods())
                s.attack += tm.attack
                s.defence += tm.defence
                s.movement += tm.movement
            else:
                line_mods.setdefault(tk, []).append(tm)

    if n_bat == 0:
        raise ValueError(f"template {name} has no known battalions")
    # ASSUMPTION: division terrain modifier = mean over line battalions + sum of
    # support companies (that's how the designer appears to combine them).
    tmods: dict[str, TerrainMods] = {}
    for tk in terrain_keys:
        lm = line_mods.get(tk, [])
        a = sum(m.attack for m in lm) / len(lm) if lm else 0.0
        d = sum(m.defence for m in lm) / len(lm) if lm else 0.0
        mv = sum(m.movement for m in lm) / len(lm) if lm else 0.0
        s = support_mods.get(tk, TerrainMods())
        tmods[tk] = TerrainMods(a + s.attack, d + s.defence, mv + s.movement)

    def blend(vals: list[float]) -> float:
        if not vals:
            return 0.0
        return armor_vs_avg * max(vals) + (1 - armor_vs_avg) * (sum(vals) / len(vals))

    base_cap = float(mil.get("UNIT_DIGIN_CAP", 5))
    return DivisionStats(
        template=name, width=width, max_org=org_sum / n_bat, max_hp=hp,
        soft_attack=totals["soft_attack"], hard_attack=totals["hard_attack"],
        defense=totals["defense"], breakthrough=totals["breakthrough"],
        armor=blend(armors), piercing=blend(pierces),
        hardness=sum(hardness) / n_bat,
        speed=min(speeds) if speeds else float(mil.get("SLOWEST_SPEED", 4)),
        recovery_rate=morale_sum / n_bat,
        # ASSUMPTION: max entrenchment = UNIT_DIGIN_CAP + division entrenchment stat.
        max_entrenchment=base_cap + entrench,
        supply_use=supply, terrain_mods=tmods,
        battalions=regiments + support, warnings=warnings)


# --------------------------------------------------------------------------
# Templates / OOBs / states / countries
# --------------------------------------------------------------------------

def parse_template(blk: Block) -> tuple[str, list[str], list[str]]:
    name = str(blk.get("name"))
    regs = blk.get("regiments")
    sup = blk.get("support")
    regiments = [k for k, _ in regs] if isinstance(regs, Block) else []
    support = [k for k, _ in sup] if isinstance(sup, Block) else []
    return name, [r for r in regiments if r], [s for s in support if s]


def load_terrain(ref_dir: str) -> dict[str, TerrainInfo]:
    root = parse_file(os.path.join(ref_dir, "00_terrain.txt"))
    cats = root.get("categories")
    out = {}
    for name, blk in cats:
        if not name or not isinstance(blk, Block):
            continue
        units = blk.get("units")
        out[name] = TerrainInfo(
            name=name,
            movement_cost=_num(blk, "movement_cost", 1.0),
            combat_width=_num(blk, "combat_width", 70.0),
            combat_support_width=_num(blk, "combat_support_width", 35.0),
            attack=_num(units, "attack") if isinstance(units, Block) else 0.0,
            attrition=_num(blk, "attrition"),
        )
    return out


# Reinforcement infantry: every mix of 6-9 infantry and 0-2 artillery battalions
# (plus an engineer company, like the starting Garrison Infantry Unit).
REINFORCE_INFANTRY = range(6, 10)
REINFORCE_ARTILLERY = range(0, 3)
REINFORCE_SUPPORT = ["engineer"]


def reinforcement_template(n_inf: int, n_art: int) -> str:
    return f"Infantry {n_inf}/{n_art}"


@dataclass
class OOBDivision:
    template: str
    location: int
    experience: float = 0.0


@dataclass
class GameData:
    defines: dict
    terrains: dict[str, TerrainInfo]
    provinces: dict[int, ProvinceInfo]
    edges: list[EdgeInfo]
    capitals: list[int]                         # capital province per side
    templates: list[dict[str, DivisionStats]]   # per side
    oob: list[list[OOBDivision]]                # starting divisions per side
    extra_oobs: dict[str, list[OOBDivision]]    # other OOB files, by file name
    states: dict[int, dict]
    map_size: tuple[int, int]

    def define(self, section: str, key: str, default=None):
        return self.defines.get(section, {}).get(key, default)


def load_game_data(ref_dir: str = DEFAULT_REF_DIR, map_dir: str = mapdata.DEFAULT_MAP_DIR) -> GameData:
    defines = parse_lua_defines(os.path.join(ref_dir, "00_defines.lua"))
    terrains = load_terrain(ref_dir)
    units = load_units(ref_dir)
    equipment = load_equipment(ref_dir)
    mg = mapdata.load(map_dir)

    # states
    states: dict[int, dict] = {}
    for path in glob.glob(os.path.join(ref_dir, "states", "*.txt")):
        st = parse_file(path).get("state")
        if not isinstance(st, Block):
            continue
        hist = st.get("history")
        owner = hist.get("owner") if isinstance(hist, Block) else None
        vps: dict[int, int] = {}
        infra = 1
        if isinstance(hist, Block):
            for vp in hist.get_all("victory_points"):
                if isinstance(vp, Block):
                    v = vp.values()
                    for i in range(0, len(v) - 1, 2):
                        vps[int(v[i])] = int(v[i + 1])
            b = hist.get("buildings")
            if isinstance(b, Block):
                infra = int(_num(b, "infrastructure", 1))
        provs = st.get("provinces")
        states[int(st.get("id"))] = {
            "name": os.path.splitext(os.path.basename(path))[0],
            "owner": owner, "vps": vps, "infra": infra,
            "provinces": [int(p) for p in provs.values()] if isinstance(provs, Block) else [],
        }

    provinces: dict[int, ProvinceInfo] = {}
    for sid, st in states.items():
        if st["owner"] not in SIDE_TAGS:
            continue
        side = SIDE_TAGS.index(st["owner"])
        for pid in st["provinces"]:
            p = mg["provinces"].get(str(pid))
            if p is None or p["type"] != "land":
                continue
            provinces[pid] = ProvinceInfo(
                pid=pid, terrain=p["terrain"], state=sid, owner=side, infra=st["infra"],
                vp=st["vps"].get(pid, 0), centroid=tuple(p["centroid"]), coastal=p["coastal"])

    edges = []
    for a, b, _border, river, kind, through in mg["edges"]:
        if a in provinces and b in provinces:
            ca, cb = provinces[a].centroid, provinces[b].centroid
            dist = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
            edges.append(EdgeInfo(a, b, dist, river, kind, through))

    # countries: capital state -> capital province (its VP, else first province)
    capitals = []
    oob_names = []
    for tag in SIDE_TAGS:
        path = next(iter(glob.glob(os.path.join(ref_dir, "countries", f"{tag}*.txt"))), None)
        if path is None:
            raise FileNotFoundError(f"no country file for {tag}")
        c = parse_file(path)
        cap_state = states[int(c.get("capital"))]
        cap = max(cap_state["vps"], key=cap_state["vps"].get) if cap_state["vps"] else cap_state["provinces"][0]
        capitals.append(cap)
        oob_names.append(str(c.get("oob")))

    # templates and OOBs from history/units ("units copy")
    templates: list[dict[str, DivisionStats]] = [{}, {}]
    oob: list[list[OOBDivision]] = [[], []]
    extra: dict[str, list[OOBDivision]] = {}
    oob_dir = os.path.join(ref_dir, "units copy")
    for path in sorted(glob.glob(os.path.join(oob_dir, "*.txt"))):
        fname = os.path.splitext(os.path.basename(path))[0]
        side = 0 if fname.upper().startswith("WEST") else 1 if fname.upper().startswith("EAST") else None
        root = parse_file(path)
        for tb in root.get_all("division_template"):
            if not isinstance(tb, Block):
                continue
            name, regs, sup = parse_template(tb)
            try:
                stats = compute_division_stats(name, regs, sup, units, equipment, terrains, defines)
            except ValueError:
                continue
            for s in ([side] if side is not None else [0, 1]):
                templates[s].setdefault(name, stats)
        divs = []
        ub = root.get("units")
        if isinstance(ub, Block):
            for d in ub.get_all("division"):
                if isinstance(d, Block):
                    divs.append(OOBDivision(str(d.get("division_template")), int(d.get("location")),
                                            _num(d, "start_experience_factor")))
        if side is not None and fname == oob_names[side]:
            oob[side] = divs
        else:
            extra[fname] = divs

    # generated templates for reinforcements
    for n_inf in REINFORCE_INFANTRY:
        for n_art in REINFORCE_ARTILLERY:
            name = reinforcement_template(n_inf, n_art)
            stats = compute_division_stats(name, ["infantry"] * n_inf + ["artillery_brigade"] * n_art,
                                           list(REINFORCE_SUPPORT), units, equipment, terrains, defines)
            for side in (0, 1):
                templates[side].setdefault(name, stats)

    return GameData(defines=defines, terrains=terrains, provinces=provinces, edges=edges,
                    capitals=capitals, templates=templates, oob=oob, extra_oobs=extra,
                    states=states, map_size=tuple(mg["size"]))
