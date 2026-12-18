"""Theory check: Stackelberg routing on the static Braess network.

A leader (the central router) controls a share ``alpha`` of the D cars and
picks their paths. The remaining (1 - alpha) D followers then settle into a
selfish (Wardrop) equilibrium given the leader's flow. This is the textbook
model of partial compliance (Korilis, Lazar & Orda 1997; Roughgarden 2001).

For each alpha we report:
  * optimal: the leader strategy that minimises everyone's total time
    (exact: grid search over the leader's split; each follower
    equilibrium is solved exactly)
  * scale:   the naive strategy of routing the leader's cars in the same
    proportions as the system optimum
with the mean time of leader cars, follower cars and all cars.

Static flows, so the numbers differ from the time-stepped simulator (which
rounds each edge up to whole steps). Compare the *shape* of the curves.

  python -m experiments.stackelberg_theory          # writes results/stackelberg_theory.csv
"""

from __future__ import annotations

import csv
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from routing import EdgeParams, braess_network  # noqa: E402

D = 400.0
PATHS = [("A", "B", "D"), ("A", "C", "D"), ("A", "B", "C", "D")]


def linear_costs(G):
    """Path costs are c = a + B x for path flows x (edge costs are affine)."""
    edges = list(G.edges())
    a_e, b_e = [], []
    for e in edges:
        p = G.edges[e]["params"]
        assert isinstance(p, EdgeParams)
        if p.capacity == 0:
            a_e.append(p.base_time); b_e.append(p.jam_factor)
        else:  # capacity never reached in this network: constant time
            a_e.append(p.base_time); b_e.append(0.0)
    delta = np.array([[1.0 if e in set(zip(P[:-1], P[1:])) else 0.0 for e in edges] for P in PATHS])
    a = delta @ np.array(a_e)
    B = delta @ np.diag(b_e) @ delta.T
    return a, B


def follower_equilibrium(a, B, leader, F):
    """Exact Wardrop equilibrium of followers (flow F) given leader path flows.

    Tries every support set S: equal costs on S, unused paths no cheaper.
    """
    n = len(a)
    if F <= 0:
        return np.zeros(n)
    base = a + B @ leader
    best = None
    for k in range(1, n + 1):
        for S in itertools.combinations(range(n), k):
            S = list(S)
            # unknowns: f_S and common cost lam; B_SS f_S - lam = -base_S, sum f_S = F
            M = np.zeros((k + 1, k + 1)); rhs = np.zeros(k + 1)
            M[:k, :k] = B[np.ix_(S, S)]; M[:k, k] = -1; rhs[:k] = -base[S]
            M[k, :k] = 1; rhs[k] = F
            try:
                sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            f = np.zeros(n); f[S] = sol[:k]
            if (f < -1e-7).any() or not np.allclose(M @ sol, rhs, atol=1e-6):
                continue
            cost = base + B @ f
            lam = sol[k]
            if all(cost[j] >= lam - 1e-7 for j in range(n) if j not in S):
                return np.clip(f, 0, None)
            best = f
    return best


def evaluate(a, B, leader, F):
    f = follower_equilibrium(a, B, leader, F)
    x = leader + f
    c = a + B @ x
    L = leader.sum()
    return {
        "mean_all": float(x @ c / D),
        "mean_leader": float(leader @ c / L) if L > 0 else None,
        "mean_follower": float(f @ c / F) if F > 0 else None,
        "leader_split": leader.round(1).tolist(),
        "follower_split": f.round(1).tolist(),
    }


def main():
    G = braess_network(with_link=True)
    a, B = linear_costs(G)
    so = evaluate(a, B, np.array([D / 2, D / 2, 0.0]), 0.0)  # system optimum
    ue = evaluate(a, B, np.zeros(3), D)  # everyone selfish
    print(f"Static Braess, D={D:.0f}: selfish equilibrium {ue['mean_all']:.3f}, "
          f"system optimum {so['mean_all']:.3f} (price of anarchy {ue['mean_all']/so['mean_all']:.3f})\n")

    rows = []
    steps = 100
    print(f"{'alpha':>5} | {'optimal: all':>12} {'leader':>7} {'follower':>8} | "
          f"{'scale: all':>10} {'leader':>7} {'follower':>8}")
    for alpha in np.round(np.linspace(0, 1, 21), 3):
        L, F = alpha * D, (1 - alpha) * D
        best = None
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                leader = np.array([i, j, steps - i - j], dtype=float) / steps * L
                r = evaluate(a, B, leader, F)
                if best is None or r["mean_all"] < best["mean_all"] - 1e-12:
                    best = r
            if L == 0:
                break
        scale = evaluate(a, B, np.array([L / 2, L / 2, 0.0]), F)
        rows.append({"alpha": alpha, "strategy": "optimal", **best})
        rows.append({"alpha": alpha, "strategy": "scale", **scale})
        f = lambda v: "-" if v is None else f"{v:.3f}"
        print(f"{alpha:5.2f} | {f(best['mean_all']):>12} {f(best['mean_leader']):>7} "
              f"{f(best['mean_follower']):>8} | {f(scale['mean_all']):>10} "
              f"{f(scale['mean_leader']):>7} {f(scale['mean_follower']):>8}")

    os.makedirs("results", exist_ok=True)
    with open("results/stackelberg_theory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("\nwrote results/stackelberg_theory.csv")


if __name__ == "__main__":
    main()
