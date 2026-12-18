"""Corrected baselines on the Braess network, with system AND individual metrics.

Every row is compared with a paired counterfactual: the same cars, all routing
selfishly with the same information, on the network *with* the B->C link.

  python -m experiments.run_baselines
  python -m experiments.run_baselines --cars 400 --compliance 0.5
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from routing import (  # noqa: E402
    MarginalCostRouter,
    SelfishRouter,
    braess_network,
    paired_metrics,
    path_counts,
    run,
    system_metrics,
    uniform_trips,
)


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", type=int, default=400)
    ap.add_argument("--compliance", type=float, default=1.0,
                    help="fraction of cars that follow the central router; the rest route "
                         "selfishly on current loads, like drivers using a normal nav app")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    trips = uniform_trips(args.cars)

    scenarios = [
        # (label, with_link, router, info)
        ("original baseline: herding (stale info)", True, SelfishRouter("current"), "stale"),
        ("selfish, current loads (nav-app style)", True, SelfishRouter("current"), "sequential"),
        ("selfish, planned loads (~user equilibrium)", True, SelfishRouter("planned"), "sequential"),
        ("marginal cost, current loads", True, MarginalCostRouter("current"), "sequential"),
        ("marginal cost, planned loads (no RL)", True, MarginalCostRouter("planned"), "sequential"),
        ("[no B->C link] selfish, planned loads", False, SelfishRouter("planned"), "sequential"),
    ]

    print(f"Braess network, {args.cars} cars A->D leaving at t=0, compliance={args.compliance}\n")
    header = (f"{'scenario':<44}{'mean':>7}{'p95':>6}{'max':>6}"
              f"{'%worse':>8}{'%better':>8}{'maxratio':>9}  paths")
    print(header)
    print("-" * len(header))

    counterfactuals = {}
    for label, link, router, info in scenarios:
        # counterfactual: same cars, everyone selfish with the same information
        key = (router.view, info)
        if key not in counterfactuals:
            counterfactuals[key] = run(
                braess_network(True), trips, SelfishRouter(router.view), info=info
            )
        res = run(braess_network(link), trips, router,
                  compliance=args.compliance, seed=args.seed, info=info)
        m = system_metrics(res)
        pm = paired_metrics(res, counterfactuals[key])
        print(f"{label:<44}{fmt(m['mean_tt']):>7}{fmt(m['p95_tt'],0):>6}{fmt(m['max_tt'],0):>6}"
              f"{fmt(pm['pct_worse'],1):>8}{fmt(pm['pct_better'],1):>8}{fmt(pm['max_ratio']):>9}"
              f"  {dict(path_counts(res))}")
        if args.compliance < 1.0:
            c, n = pm["compliant"], pm["noncompliant"]
            print(f"{'':<6}compliant: mean {fmt(m['mean_tt_compliant'])} "
                  f"({fmt(c and c['pct_worse'],1)}% worse off) | "
                  f"non-compliant: mean {fmt(m['mean_tt_noncompliant'])} "
                  f"({fmt(n and n['pct_worse'],1)}% worse off)")

    print("\n%worse / %better: share of cars slower / faster than in the paired all-selfish run")
    print("maxratio: worst single car's travel time / its all-selfish travel time")


if __name__ == "__main__":
    main()
