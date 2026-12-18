"""System-wide and individual metrics, plus paired counterfactuals.

A *paired counterfactual* runs the same cars (same ids, origins, destinations
and departure times) twice: once under the policy being tested and once with
everyone routing selfishly. Comparing each car with itself says who was made
better or worse off, which a difference in means cannot show.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Optional

import numpy as np

from .simulator import CarResult


def _times(results: Dict[int, CarResult], only=None):
    return np.array(
        [
            r.travel_time
            for r in results.values()
            if r.travel_time is not None and (only is None or only(r))
        ],
        dtype=float,
    )


GROUPS = ("nonuser", "complier", "defector")


def system_metrics(results: Dict[int, CarResult]) -> dict:
    tt = _times(results)
    arrived = [r for r in results.values() if r.status == "arrived"]
    out = {
        "cars": len(results),
        "arrived": len(arrived),
        "mean_tt": float(tt.mean()) if tt.size else float("nan"),
        "total_tt": float(tt.sum()),
        "p50_tt": float(np.percentile(tt, 50)) if tt.size else float("nan"),
        "p90_tt": float(np.percentile(tt, 90)) if tt.size else float("nan"),
        "p95_tt": float(np.percentile(tt, 95)) if tt.size else float("nan"),
        "max_tt": float(tt.max()) if tt.size else float("nan"),
        "makespan": max((r.arrive for r in arrived), default=None),
    }
    for g in GROUPS:
        t = _times(results, lambda r, g=g: r.group == g)
        out[f"n_{g}"] = sum(r.group == g for r in results.values())
        out[f"mean_tt_{g}"] = float(t.mean()) if t.size else None
    users = [r for r in results.values() if r.user and r.decisions]
    out["follow_rate"] = (
        sum(r.followed for r in users) / sum(r.decisions for r in users) if users else None
    )
    return out


def path_counts(results: Dict[int, CarResult]) -> Counter:
    return Counter("".join(map(str, r.path)) for r in results.values())


def paired_metrics(
    policy: Dict[int, CarResult],
    counterfactual: Dict[int, CarResult],
    tol: float = 1e-9,
) -> dict:
    """Compare each car with itself in the counterfactual (usually all-selfish).

    ``ratio`` = car's travel time under the policy / its time in the
    counterfactual. Above 1 means the policy made that car slower.
    """
    ids = [
        i for i in policy
        if i in counterfactual
        and policy[i].travel_time is not None
        and counterfactual[i].travel_time is not None
    ]
    if not ids:
        return {}
    a = np.array([policy[i].travel_time for i in ids], dtype=float)
    b = np.array([counterfactual[i].travel_time for i in ids], dtype=float)
    diff = a - b
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(b > 0, a / np.where(b > 0, b, 1), np.where(a > 0, np.inf, 1.0))

    def group(mask) -> Optional[dict]:
        if not mask.any():
            return None
        return {
            "n": int(mask.sum()),
            "mean_change": float(diff[mask].mean()),
            "pct_worse": float((diff[mask] > tol).mean() * 100),
        }

    groups = np.array([policy[i].group for i in ids])
    return {
        "n_paired": len(ids),
        "mean_change": float(diff.mean()),
        "pct_better": float((diff < -tol).mean() * 100),
        "pct_same": float((np.abs(diff) <= tol).mean() * 100),
        "pct_worse": float((diff > tol).mean() * 100),
        "mean_ratio": float(np.mean(ratio[np.isfinite(ratio)])),
        "p95_ratio": float(np.percentile(ratio[np.isfinite(ratio)], 95)),
        "max_ratio": float(np.max(ratio)),
        **{g: group(groups == g) for g in GROUPS},
    }
