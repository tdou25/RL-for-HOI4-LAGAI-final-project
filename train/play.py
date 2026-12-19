"""Play one game with a trained model, summarise what it did, and render it as a GIF.

    venv/bin/python train/play.py                              # latest run, 548-day game, seed 0
    venv/bin/python train/play.py runs/<name> --seed 3
    venv/bin/python train/play.py runs/<name> --argmax         # most likely action instead of sampling
    venv/bin/python train/play.py runs/<name> --opponent hold --no-gif

The model plays the side it was trained on against the scripted opponent it was
trained against (override with --learner / --opponent). Game settings (decision
interval, fog of war, reinforcements) come from the run; length from --days.

Map: West blue, East red (paler where a side holds the other's territory), black
lines = front, dots = divisions (grey = retreating), yellow rings = battles,
white squares = victory points. The GIF is saved in the run folder.
"""

import argparse
import glob
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mapdata import DEFAULT_MAP_DIR
from src.npenv import (AGENTS, AUTO, DIVISION_FEATURES, HOLD, MOVE0, NODE_FEATURES, NOOP, GraphEnv,
                       GraphEnvConfig)
from src.npsim import SimConfig
from src.render import _province_index
from train.gradient import Policy, batch
from train.ppo import Opponent, ckpt_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTRL = NODE_FEATURES.index("controlled_by_me")
DIV_AUTO = DIVISION_FEATURES.index("auto")

SEA = (40, 60, 90)
SIDE_RGB = np.array([[(70, 110, 200), (150, 175, 230)],      # West: own, occupied
                     [(200, 70, 70), (235, 150, 150)]], np.uint8)
UNIT_RGB = [(20, 40, 120), (120, 20, 20)]


class MapRenderer:
    """Fast frames: province colours with NumPy, markers with PIL."""

    def __init__(self, w, scale=3):
        from PIL import ImageFont
        grid, cw, ch, x0, y0 = _province_index(w, DEFAULT_MAP_DIR)
        self.w, self.scale, self.x0, self.y0 = w, scale, x0, y0
        g = np.frombuffer(grid, dtype=np.int32).reshape(ch, cw).astype(np.int64)
        self.g, self.valid = g, g >= 0
        # each pixel's right and lower neighbour (as in render.py), for borders
        self.nb = []
        for dy, dx in ((0, 1), (1, 0)):
            n = np.full_like(g, -1)
            n[:ch - dy, :cw - dx] = g[dy:, dx:]
            self.nb.append(n)
        self.prov_border = np.zeros_like(self.valid)
        for n in self.nb:
            self.prov_border |= self.valid & (n >= 0) & (n != g)
        self.gi = np.where(self.valid, g, 0)
        self.header = 34
        try:
            self.font = ImageFont.load_default(size=15)
            self.small = ImageFont.load_default(size=12)
        except TypeError:                       # older Pillow
            self.font = self.small = ImageFont.load_default()

    def frame(self, header_lines):
        from PIL import Image, ImageDraw
        w, s = self.w, self.scale
        ctrl = w.control[self.gi]
        own = (w.owner[self.gi] != ctrl).astype(np.int64)
        rgb = SIDE_RGB[ctrl, own]
        rgb[self.prov_border] = (rgb[self.prov_border] * 0.8).astype(np.uint8)
        front = np.zeros_like(self.valid)
        for n in self.nb:
            front |= self.valid & (n >= 0) & (w.control[np.maximum(n, 0)] != ctrl)
        rgb[front] = 0
        rgb[~self.valid] = SEA
        img = Image.fromarray(rgb).resize((rgb.shape[1] * s, rgb.shape[0] * s), Image.NEAREST)
        canvas = Image.new("RGB", (img.width, img.height + self.header), (25, 25, 25))
        canvas.paste(img, (0, self.header))
        d = ImageDraw.Draw(canvas)
        oy = self.header
        battles = w.battles
        ids = w.alive_ids()
        by_prov = {}
        for u in ids:
            by_prov.setdefault(int(w.loc[u]), []).append(u)
        for i in range(w.n):
            cx, cy = (w.centroid[i][0] - self.x0) * s, (w.centroid[i][1] - self.y0) * s + oy
            if w.vp[i]:
                d.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], outline=(255, 255, 255), width=2)
            if i in battles:
                d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], outline=(255, 220, 0), width=3)
            us = by_prov.get(i, [])
            for k, u in enumerate(us[:8]):                  # at most 8 dots per province
                ux = cx - 3 * (min(len(us), 8) - 1) + 6 * k
                col = (128, 128, 128) if w.retreating[u] else UNIT_RGB[int(w.side[u])]
                d.ellipse([ux - 3, cy + 6, ux + 3, cy + 12], fill=col, outline=(255, 255, 255))
        d.text((8, 3), header_lines[0], fill=(240, 240, 240), font=self.font)
        d.text((8, 19), header_lines[1], fill=(170, 170, 170), font=self.small)
        return canvas


def latest_run():
    found = sorted(glob.glob(os.path.join(ROOT, "runs", "*", "agent.pt")), key=os.path.getmtime)
    if not found:
        raise SystemExit("no runs with agent.pt in runs/")
    return found[-1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?", help="run folder or agent.pt (default: the latest run)")
    p.add_argument("--days", type=int, default=548, help="game length in days")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learner", choices=AGENTS, help="side the model plays (default: as trained)")
    p.add_argument("--opponent", choices=["greedy", "greedy-naive", "hold", "random"], help="default: as trained")
    p.add_argument("--argmax", action="store_true", help="take the most likely action instead of sampling")
    p.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--frame-days", type=float, default=2.0, help="game days between GIF frames")
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--out", help="GIF path (default: <run>/game_seed<seed>.gif)")
    args = p.parse_args(argv)

    path = ckpt_path(args.run) if args.run else latest_run()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ta = ckpt["args"]
    me = args.learner or ta.get("learner", "west")
    them = AGENTS[1 - AGENTS.index(me)]
    opp_kind = args.opponent or ta.get("opponent", "greedy")

    cfg = GraphEnvConfig(
        hours_per_step=ta.get("hours_per_step", 6),
        sim=SimConfig(max_hours=24 * args.days, fog_of_war=ta.get("fog_of_war", True),
                      reinforcements=ta.get("reinforcements", False)),
    )
    env = GraphEnv(cfg)
    graph = {k: torch.from_numpy(np.array(v)) for k, v in env.graph.items()}
    net = Policy(graph, env.n_actions, d=ta.get("d_model", 64), gnn_layers=ta.get("gnn_layers", 4),
                 tf_layers=ta.get("tf_layers", 2))
    net.load_state_dict(ckpt["model"])
    net.eval()
    opponent = Opponent(opp_kind, env.graph, args.seed)
    torch.manual_seed(args.seed)

    print(f"model: {path} (trained {ckpt.get('step', '?')} steps)")
    print(f"game: {me} = model ({'argmax' if args.argmax else 'sampled'}), {them} = {opp_kind}, "
          f"{args.days} days, seed {args.seed}, decision every {cfg.hours_per_step} h")

    obs, _ = env.reset(seed=args.seed)
    w = env.world
    side = AGENTS.index(me)
    renderer = MapRenderer(w, args.scale) if args.gif else None
    frames, next_frame_h = [], 0.0

    acts = Counter()                     # action kinds over living divisions
    auto_share = []                      # fraction of my divisions in auto mode, per decision
    events = Counter()
    breakdown = Counter()
    total = 0.0
    t0 = time.time()

    def header():
        n_me, n_them = len(w.alive_ids(side)), len(w.alive_ids(1 - side))
        terr = (w.control == side).mean()
        return (f"Day {w.hour // 24:3d}   {me.title()} (model) {terr:5.1%}  {n_me} div   "
                f"{them.title()} ({opp_kind}) {1 - terr:5.1%}  {n_them} div",
                f"return so far {total:+.0f}   battles {len(w.battles)}")

    while env.agents:
        if renderer and w.hour >= next_frame_h:
            frames.append(renderer.frame(header()))
            next_frame_h += 24 * args.frame_days
        o = obs[me]
        with torch.no_grad():
            logits, _ = net(batch(o))
        a = (logits.argmax(-1) if args.argmax else torch.distributions.Categorical(logits=logits).sample())[0].numpy()

        valid = o["division"][:, 0] > 0.5
        if valid.any():
            auto_share.append(float(o["division"][valid, DIV_AUTO].mean()))
        for slot in np.flatnonzero(valid):
            k = int(a[slot])
            if k == NOOP:
                acts["noop (keep current orders)"] += 1
            elif k == HOLD:
                acts["hold"] += 1
            elif k == AUTO:
                acts["auto (hand to front AI)"] += 1
            else:
                j = env.graph["neighbor_table"][o["division_loc"][slot], k - MOVE0]
                acts["attack (move into enemy-held)" if o["node"][j, CTRL] < 0.5
                     else "move (within own lines)"] += 1

        obs, rew, term, trunc, info = env.step({me: a, them: opponent({k: v[None] for k, v in obs[them].items()})[0]})
        total += rew[me]
        breakdown.update(info[me]["reward_breakdown"])
        for e in info[me]["events"]:
            if e[0] in ("capture", "battle_won", "encircled", "capitulation"):
                events[(e[0], AGENTS[e[1]])] += 1
    if renderer:
        frames.append(renderer.frame(header()))

    # ------------------------------------------------------------------ summary
    terr = (w.control == side).mean()
    if w.capitulated is not None:
        result = f"{AGENTS[1 - w.capitulated]} wins: {AGENTS[w.capitulated]} capitulated on day {w.hour // 24}"
    else:
        result = f"no capitulation after {w.hour // 24} days"
    print(f"\nresult: {result}")
    print(f"territory: {me} {terr:.1%}, {them} {1 - terr:.1%}")
    print(f"divisions alive: {me} {len(w.alive_ids(side))}, {them} {len(w.alive_ids(1 - side))}")
    print(f"return ({me}, unscaled): {total:+.1f}")
    for k, v in sorted(breakdown.items(), key=lambda x: x[1]):
        print(f"    {k:32s} {v:+8.1f}")
    print("events:")
    for kind in ("capture", "battle_won", "encircled", "capitulation"):
        a_, b_ = events[(kind, me)], events[(kind, them)]
        if a_ or b_:
            print(f"    {kind:14s} {me} {a_:4d}   {them} {b_:4d}")
    n = sum(acts.values())
    print(f"model's orders ({n} division-decisions):")
    for k, v in acts.most_common():
        print(f"    {k:32s} {v:7d}  {v / n:6.1%}")
    if auto_share:
        print(f"share of its divisions in auto mode: start {auto_share[0]:.0%}, "
              f"average {np.mean(auto_share):.0%}, end {auto_share[-1]:.0%}")
    print(f"({time.time() - t0:.0f} s)")

    if renderer:
        out = args.out or os.path.join(os.path.dirname(path), f"game_seed{args.seed}.gif")
        pal = [f.quantize(colors=64, method=2) for f in frames]       # small, fast GIF
        pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / args.fps), loop=0,
                    optimize=False)
        print(f"saved {out} ({len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
