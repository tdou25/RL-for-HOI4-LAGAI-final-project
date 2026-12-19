"""Plot return (or another logged metric) over training steps from train/ppo.py runs.

    venv/bin/python train/plot_returns.py                      # latest run in runs/
    venv/bin/python train/plot_returns.py runs/ppo__west_vs_greedy__1__...   # one or more runs
    venv/bin/python train/plot_returns.py --all                # every run in runs/
    venv/bin/python train/plot_returns.py --metric games/win_rate
    venv/bin/python train/plot_returns.py --show               # open a window as well

Reads each run's progress.csv. "games/return" is already the average over the
last 100 finished games, so no extra smoothing is applied. The figure is saved
next to the run (or to runs/ when several runs are plotted), or to --out.
"""

import argparse
import csv
import glob
import os

import matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")

# categorical colours, in fixed order (one per run)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

LABELS = {
    "games/return": "Return per game (avg of last 100 games)",
    "games/win_rate": "Win rate (last 100 games)",
    "games/loss_rate": "Loss rate (last 100 games)",
    "games/territory": "Territory share at game end (last 100 games)",
    "eval/return": "Return per game (fixed-seed evaluation games)",
    "eval/territory": "Territory share at game end (fixed-seed evaluation games)",
    "eval/win_rate": "Win rate (fixed-seed evaluation games)",
    "eval/loss_rate": "Loss rate (fixed-seed evaluation games)",
}


def read(run_dir, metric):
    xs, ys = [], []
    with open(os.path.join(run_dir, "progress.csv")) as f:
        for row in csv.DictReader(f):
            v = row.get(metric, "")
            if v not in ("", "nan"):
                xs.append(int(row["step"]))
                ys.append(float(v))
    return xs, ys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run directories (default: the latest in runs/)")
    p.add_argument("--all", action="store_true", help="plot every run in runs/")
    p.add_argument("--metric", default="games/return", help="column of progress.csv to plot")
    p.add_argument("--out", help="output image path (.png, .pdf or .svg)")
    p.add_argument("--show", action="store_true", help="also open a window")
    args = p.parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    found = sorted(glob.glob(os.path.join(RUNS, "*", "progress.csv")), key=os.path.getmtime)
    if args.all:
        runs = [os.path.dirname(f) for f in found]
    elif args.runs:
        runs = [r.rstrip("/") for r in args.runs]
    elif found:
        runs = [os.path.dirname(found[-1])]
    else:
        raise SystemExit("no runs with progress.csv in runs/")
    if len(runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs per chart; pass the ones to compare")

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    plotted = 0
    for i, run in enumerate(runs):
        xs, ys = read(run, args.metric)
        if not xs:
            print(f"{os.path.basename(run)}: no {args.metric} values yet (no game has finished)")
            continue
        ax.plot(xs, ys, color=COLORS[i], linewidth=2, solid_joinstyle="round", solid_capstyle="round",
                label=os.path.basename(run))
        ax.plot(xs[-1:], ys[-1:], "o", color=COLORS[i], markersize=6,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{ys[-1]:.3g}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
        plotted += 1
    if not plotted:
        raise SystemExit("nothing to plot yet")

    if args.metric.endswith("/return"):
        ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_title(LABELS.get(args.metric, args.metric), loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel("Training steps (decisions, summed over games)", color=TEXT2)
    ax.ticklabel_format(axis="x", style="plain")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    if plotted > 1:
        ax.legend(frameon=False, fontsize=8, loc="best", labelcolor=TEXT)
    fig.tight_layout()

    name = args.metric.split("/")[-1]
    out = args.out or os.path.join(runs[0] if len(runs) == 1 else RUNS, f"{name}.png")
    fig.savefig(out)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
