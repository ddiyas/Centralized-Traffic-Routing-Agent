"""Upper bound on what any central router could gain on Sioux Falls (static model).

Solves the classic static traffic assignment twice with Frank-Wolfe:
  * user equilibrium (UE): everyone selfish
  * system optimum (SO): total travel time minimised (UE on marginal costs)
on the benchmark's own BPR links and hourly OD demand, at several demand levels.

The gap (UE - SO) / UE is the most that perfect central routing with 100%
compliance could save in this model, so it bounds the gains in the
compliance study.

  python -m experiments.static_gap
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from routing.siouxfalls import load_links, load_od  # noqa: E402


def frank_wolfe(links, od, system_optimal: bool, iters: int = 500):
    n = len(links)
    fft = np.array([l["fft"] for l in links]); cap = np.array([l["capacity"] for l in links])
    b = np.array([l["b"] for l in links]); pw = np.array([l["power"] for l in links])
    t = lambda x: fft * (1 + b * (x / cap) ** pw)
    # derivative of x t(x): the marginal cost
    mc = lambda x: t(x) + x * fft * b * pw * (x / cap) ** (pw - 1) / cap
    cost = mc if system_optimal else t
    idx = {(l["u"], l["v"]): i for i, l in enumerate(links)}
    by_origin = defaultdict(list)
    for (o, d), v in od.items():
        by_origin[o].append((d, v))

    def all_or_nothing(c):
        G = nx.DiGraph()
        for (u, v), i in idx.items():
            G.add_edge(u, v, w=c[i])
        y = np.zeros(n)
        for o, dests in by_origin.items():
            _, paths = nx.single_source_dijkstra(G, o, weight="w")
            for d, v in dests:
                p = paths[d]
                for e in zip(p[:-1], p[1:]):
                    y[idx[e]] += v
        return y

    x = all_or_nothing(cost(np.zeros(n)))
    for k in range(iters):
        y = all_or_nothing(cost(x))
        # exact line search on the convex objective by bisection on its derivative
        lo, hi = 0.0, 1.0
        for _ in range(40):
            a = (lo + hi) / 2
            if (cost(x + a * (y - x)) * (y - x)).sum() > 0:
                hi = a
            else:
                lo = a
        x = x + lo * (y - x)
    return x, float((x * t(x)).sum())


def main():
    links, od = load_links(), load_od()
    rows = []
    print(f"{'demand':>6} {'UE total':>12} {'SO total':>12} {'gap %':>6}")
    for m in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        dm = {k: v * m for k, v in od.items()}
        _, ue = frank_wolfe(links, dm, False)
        _, so = frank_wolfe(links, dm, True)
        gap = 100 * (ue - so) / ue
        rows.append(dict(demand=m, ue_total_time=ue, so_total_time=so, gap_pct=gap))
        print(f"{m:6.2f} {ue:12.0f} {so:12.0f} {gap:6.2f}")
    os.makedirs("results", exist_ok=True)
    with open("results/static_gap_siouxfalls.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote results/static_gap_siouxfalls.csv")


if __name__ == "__main__":
    main()
