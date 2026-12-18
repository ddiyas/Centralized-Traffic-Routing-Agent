"""Step 2: how much does a central router help when not everyone uses or follows it?

Subcommands (each writes a CSV to results/):

  sweep      penetration p x compliance c grid, for both router knowledge levels
             (oracle: knows every car's plan; users: knows only its own users'
             recommended routes and assumes they comply). --selfish-view planned
             makes non-users and defectors perfectly informed, as in theory.
  tolerance  users follow only if the recommendation looks at most X% slower,
             judged on current loads (a normal nav app) or on the router's ETAs
  dynamics   day-to-day: compliance rises or falls depending on whether
             compliers or defectors had shorter trips the day before

Every run is compared, car by car, with a paired counterfactual: the same trips
with no router (everyone routes selfishly on current loads, p = 0).

Examples:
  python -m experiments.compliance sweep --network braess
  python -m experiments.compliance sweep --network siouxfalls
  python -m experiments.compliance tolerance --network braess
  python -m experiments.compliance dynamics --network braess --p 1.0
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from routing import (  # noqa: E402
    FixedCompliance,
    MarginalCostRouter,
    SelfishRouter,
    ToleranceCompliance,
    braess_network,
    paired_metrics,
    run,
    system_metrics,
    uniform_trips,
)

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# ---------------------------------------------------------------- scenarios
def scenario(network: str, seed: int, sample: float, demand: float):
    """(graph, trips) for a network; Sioux Falls trips are resampled per seed."""
    if network == "braess":
        return braess_network(True), uniform_trips(400)
    if network == "siouxfalls":
        from routing.siouxfalls import sioux_falls_network, sioux_falls_trips
        return sioux_falls_network(sample), sioux_falls_trips(sample, demand, seed=seed)
    raise ValueError(network)


_cf_cache = {}


def counterfactual(network, seed, sample, demand, selfish_view="current"):
    key = (network, seed, sample, demand, selfish_view)
    if key not in _cf_cache:
        G, trips = scenario(network, seed, sample, demand)
        _cf_cache[key] = run(G, trips, SelfishRouter("current"), penetration=0.0, seed=seed,
                             selfish_router=SelfishRouter(selfish_view))
    return _cf_cache[key]


def one_run(cfg: dict) -> dict:
    G, trips = scenario(cfg["network"], cfg["seed"], cfg["sample"], cfg["demand"])
    if cfg.get("tol") is not None:
        compliance = ToleranceCompliance(cfg["tol"], cfg["judge"])
    else:
        compliance = FixedCompliance(cfg["c"])
    sv = cfg.get("selfish_view", "current")
    res = run(G, trips, MarginalCostRouter("planned"), penetration=cfg["p"],
              compliance=compliance, knowledge=cfg["knowledge"], seed=cfg["seed"],
              selfish_router=SelfishRouter(sv))
    cf = counterfactual(cfg["network"], cfg["seed"], cfg["sample"], cfg["demand"], sv)
    m, pm = system_metrics(res), paired_metrics(res, cf)
    cf_mean = system_metrics(cf)["mean_tt"]
    row = dict(cfg)
    row.update(
        arrived=m["arrived"], cars=m["cars"],
        mean_tt=m["mean_tt"], p95_tt=m["p95_tt"], cf_mean_tt=cf_mean,
        gain_pct=100 * (cf_mean - m["mean_tt"]) / cf_mean,
        follow_rate=m["follow_rate"],
        pct_worse=pm["pct_worse"], pct_better=pm["pct_better"],
        p95_ratio=pm["p95_ratio"], max_ratio=pm["max_ratio"],
    )
    for g in ("nonuser", "complier", "defector"):
        row[f"n_{g}"] = m[f"n_{g}"]
        row[f"mean_tt_{g}"] = m[f"mean_tt_{g}"]
        grp = pm[g]
        row[f"change_{g}"] = grp and grp["mean_change"]
        row[f"pct_worse_{g}"] = grp and grp["pct_worse"]
    return row


def run_all(cfgs, out, workers):
    with Pool(workers) as pool:
        rows = pool.map(one_run, cfgs, chunksize=1)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, out)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} runs)")
    return rows


def _avg(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    return sum(v) / len(v) if v else None


def _fmt(x, nd=2):
    return "  -  " if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------- commands
def cmd_sweep(a):
    ps = a.p or ([i / 10 for i in range(11)] if a.network == "braess" else [0, .2, .4, .6, .8, 1])
    cs = a.c or [0.25, 0.5, 0.75, 1.0]
    cfgs = [
        dict(network=a.network, sample=a.sample, demand=a.demand, seed=s,
             knowledge=k, p=p, c=c, selfish_view=a.selfish_view)
        for k, p, c, s in itertools.product(["oracle", "users"], ps, cs, range(a.seeds))
    ]
    suffix = "" if a.selfish_view == "current" else "_informed"
    rows = run_all(cfgs, f"sweep_{a.network}{suffix}.csv", a.workers)
    for k in ("oracle", "users"):
        print(f"\nknowledge={k}: mean travel time gain vs no router (%) and "
              f"complier minus defector time (+ = following costs you)")
        print("   p  " + "".join(f"  c={c:<4}         " for c in cs))
        for p in ps:
            cells = []
            for c in cs:
                g = [r for r in rows if r["knowledge"] == k and r["p"] == p and r["c"] == c]
                gain = _avg(g, "gain_pct")
                comp, dfc = _avg(g, "mean_tt_complier"), _avg(g, "mean_tt_defector")
                gap = None if comp is None or dfc is None else comp - dfc
                cells.append(f"{_fmt(gain,1):>6} {_fmt(gap):>7}    ")
            print(f"{p:5.1f} " + "".join(cells))


def cmd_tolerance(a):
    ps = a.p or [0.25, 0.5, 0.75, 1.0]
    tols = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    cfgs = [
        dict(network=a.network, sample=a.sample, demand=a.demand, seed=s,
             knowledge="users", p=p, c=None, tol=t, judge=j)
        for j, p, t, s in itertools.product(["current", "router"], ps, tols, range(a.seeds))
    ]
    rows = run_all(cfgs, f"tolerance_{a.network}.csv", a.workers)
    for j in ("current", "router"):
        print(f"\njudge={j}: follow rate (%) / gain vs no router (%)")
        print("   p  " + "".join(f"  tol={t:<5}    " for t in tols))
        for p in ps:
            cells = []
            for t in tols:
                g = [r for r in rows if r["judge"] == j and r["p"] == p and r["tol"] == t]
                fr = _avg(g, "follow_rate")
                cells.append(f"{_fmt(fr and 100*fr,0):>4}/{_fmt(_avg(g, 'gain_pct'),1):>5}    ")
            print(f"{p:5.2f} " + "".join(cells))


def cmd_dynamics(a):
    """Replicator dynamics: c grows when compliers beat defectors, else shrinks.

    c <- c + eta * c (1 - c) * (T_defector - T_complier) / T_mean,
    kept in [0.02, 0.98] so both groups always exist and the gap is defined.
    """
    rows = []
    for c0 in a.c0:
        c = c0
        for day in range(a.days):
            r = one_run(dict(network=a.network, sample=a.sample, demand=a.demand,
                             seed=day, knowledge="users", p=a.p, c=c))
            gap = (r["mean_tt_defector"] - r["mean_tt_complier"]) / r["mean_tt"]
            rows.append(dict(c0=c0, day=day, c=c, gap=gap, mean_tt=r["mean_tt"],
                             gain_pct=r["gain_pct"],
                             mean_tt_complier=r["mean_tt_complier"],
                             mean_tt_defector=r["mean_tt_defector"],
                             mean_tt_nonuser=r["mean_tt_nonuser"]))
            c = min(0.98, max(0.02, c + a.eta * c * (1 - c) * gap))
        last = rows[-1]
        print(f"c0={c0:.2f}: after {a.days} days c={last['c']:.2f}, "
              f"gain vs no router {last['gain_pct']:.1f}%, "
              f"complier {last['mean_tt_complier']:.2f} vs defector {last['mean_tt_defector']:.2f}")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"dynamics_{a.network}_p{a.p}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "tolerance", "dynamics"):
        s = sub.add_parser(name)
        s.add_argument("--network", choices=["braess", "siouxfalls"], default="braess")
        s.add_argument("--sample", type=float, default=0.02, help="Sioux Falls: share of trips simulated")
        s.add_argument("--demand", type=float, default=1.0, help="Sioux Falls: demand multiplier")
        s.add_argument("--seeds", type=int, default=3)
        s.add_argument("--workers", type=int, default=os.cpu_count())
        if name == "dynamics":
            s.add_argument("--p", type=float, default=1.0)
            s.add_argument("--c0", type=float, nargs="+", default=[0.95, 0.5])
            s.add_argument("--days", type=int, default=40)
            s.add_argument("--eta", type=float, default=3.0)
        else:
            s.add_argument("--p", type=float, nargs="*")
            if name == "sweep":
                s.add_argument("--c", type=float, nargs="*")
                s.add_argument("--selfish-view", choices=["current", "planned"], default="current",
                               help="what non-users and defectors see: current loads (nav app) "
                                    "or every car's plan (perfectly informed, as in theory)")
    a = ap.parse_args()
    {"sweep": cmd_sweep, "tolerance": cmd_tolerance, "dynamics": cmd_dynamics}[a.cmd](a)


if __name__ == "__main__":
    main()
