"""Figures for the step-2 compliance study (reads results/*.csv, writes results/figures/*.png).

  python -m experiments.figures
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = "results"
OUT = os.path.join(RES, "figures")

# validated reference palette (light mode)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CAT = ["#257de0", "#f47230", "#00b894"]  # first three slots: safe in every chart form
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # blue 250/400/550/700, low -> high

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "lines.linewidth": 2,
})


def read(name):
    path = os.path.join(RES, name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


def num(x):
    return None if x in ("", "None", None) else float(x)


def mean_by(rows, keys, val):
    acc = defaultdict(list)
    for r in rows:
        v = num(r[val])
        if v is not None:
            acc[tuple(num(r[k]) if k not in ("knowledge", "judge") else r[k] for k in keys)].append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


_pending = defaultdict(list)


def end_label(ax, x, y, text, color=TEXT):
    """Queue a direct label at a line end; ``place_labels`` spreads them apart."""
    _pending[ax].append((x, y, text, color))


def place_labels(fig, min_gap_px=26):
    fig.canvas.draw()
    for ax, items in _pending.items():
        if ax.figure is not fig:
            continue
        to_px = ax.transData.transform
        to_data = ax.transData.inverted().transform
        pts = sorted(((to_px((x, y))[1], x, y, t, c) for x, y, t, c in items))
        placed = []
        for py, x, y, t, c in pts:
            if placed and py - placed[-1][0] < min_gap_px:
                py = placed[-1][0] + min_gap_px
            placed.append((py, x, y, t, c))
        for py, x, y, t, c in placed:
            xd = max(i[0] for i in items)
            ly = to_data((to_px((xd, y))[0], py))[1]
            ax.annotate(t, (xd, ly), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=c, annotation_clip=False)
    for ax in [a for a in _pending if a.figure is fig]:
        del _pending[ax]


def save(fig, name):
    place_labels(fig)
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


def fig_sweep(network):
    rows = read(f"sweep_{network}.csv")
    if not rows:
        return
    cs = sorted({num(r["c"]) for r in rows})
    ps = sorted({num(r["p"]) for r in rows})
    gain = mean_by(rows, ["knowledge", "p", "c"], "gain_pct")
    comp = mean_by(rows, ["knowledge", "p", "c"], "mean_tt_complier")
    dfc = mean_by(rows, ["knowledge", "p", "c"], "mean_tt_defector")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    titles = {"oracle": "Router knows every car's plan", "users": "Router knows only its users' plans"}
    for j, k in enumerate(["oracle", "users"]):
        ax, ax2 = axes[0, j], axes[1, j]
        for c, col in zip(cs, ORDINAL):
            y = [gain.get((k, p, c)) for p in ps]
            ax.plot(ps, y, color=col, marker="o", ms=4)
            end_label(ax, ps[-1], y[-1], f"c={c:g}")
            pts = [(p, comp[(k, p, c)] - dfc[(k, p, c)]) for p in ps
                   if (k, p, c) in comp and (k, p, c) in dfc]
            if pts:
                ax2.plot(*zip(*pts), color=col, marker="o", ms=4)
                end_label(ax2, pts[-1][0], pts[-1][1], f"c={c:g}")
        ax.set_title(titles[k], loc="left")
        ax2.axhline(0, color=TEXT2, lw=1)
        ax2.set_xlabel("penetration p (share of drivers using the router)")
    axes[0, 0].set_ylabel("mean travel time saved vs no router (%)")
    axes[1, 0].set_ylabel("complier minus defector time\n(above 0 = following costs you)")
    for ax in axes.flat:
        ax.set_xlim(-0.02, 1.15)
    fig.suptitle(f"{network}: penetration p x compliance c (lines = share of users who follow, c)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, f"sweep_{network}.png")


def fig_theory():
    rows = read("stackelberg_theory.csv")
    if not rows:
        return
    opt = [r for r in rows if r["strategy"] == "optimal"]
    a = [num(r["alpha"]) for r in opt]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    series = [("mean_follower", "selfish drivers"), ("mean_all", "everyone"),
              ("mean_leader", "router's drivers")]
    for (key, name), col in zip(series, CAT):
        pts = [(x, num(r[key])) for x, r in zip(a, opt) if num(r[key]) is not None]
        ax.plot(*zip(*pts), color=col)
        end_label(ax, pts[-1][0], pts[-1][1], name)
    ax.axhline(7.9, color=TEXT2, lw=1, ls="--")
    ax.text(0.45, 7.93, "no router (selfish equilibrium): 7.9", color=TEXT2, fontsize=9, va="bottom")
    ax.set_xlim(0, 1.3)
    ax.set_ylim(4, 8.2)
    ax.set_xlabel("share of drivers the router controls (alpha)")
    ax.set_ylabel("mean travel time (static model)")
    ax.set_title("Theory, static Braess: selfish drivers always free-ride on the router", loc="left")
    fig.tight_layout()
    save(fig, "stackelberg_theory.png")


def fig_static_gap():
    rows = read("static_gap_siouxfalls.csv")
    if not rows:
        return
    d = [num(r["demand"]) for r in rows]
    g = [max(0.0, num(r["gap_pct"])) for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.bar([f"{x:g}x" for x in d], g, color=CAT[0], width=0.6)
    for b, v in zip(bars, g):
        ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.set_xlabel("demand (multiple of the benchmark's trips)")
    ax.set_ylabel("max saving from perfect routing (%)")
    ax.set_title("Sioux Falls: the most any central router could save is ~4%\n"
                 "(Braess toy network: 24%)", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "static_gap_siouxfalls.png")


def fig_tolerance(network="braess", p=1.0):
    rows = read(f"tolerance_{network}.csv")
    if not rows:
        return
    rows = [r for r in rows if num(r["p"]) == p]
    gain = mean_by(rows, ["judge", "tol"], "gain_pct")
    tols = sorted({k[1] for k in gain})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = {"current": "drivers check a normal nav app", "router": "drivers trust the router's ETAs"}
    for (j, name), col in zip(names.items(), CAT):
        y = [gain[(j, t)] for t in tols]
        ax.plot([t * 100 for t in tols], y, color=col, marker="o", ms=5)
        end_label(ax, tols[-1] * 100, y[-1], name)
    ax.set_xlim(-3, 150)
    ax.set_xlabel("how much slower a recommendation drivers accept (%)")
    ax.set_ylabel("mean travel time saved vs no router (%)")
    ax.set_title(f"{network}, everyone has the app: gains need drivers to accept\n"
                 "routes that look slower", loc="left")
    fig.tight_layout()
    save(fig, f"tolerance_{network}.png")


def fig_dynamics(network="braess"):
    files = [f for f in sorted(os.listdir(RES)) if f.startswith(f"dynamics_{network}_p")]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(5 * len(files), 3.8), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], files):
        rows = read(f)
        p = f.split("_p")[1].rsplit(".csv", 1)[0]
        c0s = sorted({num(r["c0"]) for r in rows}, reverse=True)
        for c0, col in zip(c0s, CAT):
            rr = [r for r in rows if num(r["c0"]) == c0]
            x = [num(r["day"]) for r in rr]; y = [num(r["c"]) for r in rr]
            ax.plot(x, y, color=col)
            end_label(ax, x[-1], y[-1], f"start {c0:g}")
        ax.set_title(f"penetration p = {p}", loc="left")
        ax.set_xlabel("day")
        ax.set_xlim(0, max(x) * 1.25)
    axes[0, 0].set_ylabel("share of users who follow (c)")
    fig.suptitle(f"{network}: day-to-day compliance (rises when following was faster)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, f"dynamics_{network}.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    for n in ("braess", "siouxfalls"):
        fig_sweep(n)
    fig_theory(); fig_static_gap(); fig_tolerance(); fig_dynamics()
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
