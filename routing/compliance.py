"""How router *users* decide whether to follow a recommendation.

Every model answers, each time a user reaches a node:
``follows(car_id, recommended_path, own_path, estimate) -> bool``.
``own_path`` is what the driver would pick on their own (selfish, on current
loads), and ``estimate(path)`` is the travel time the driver believes the path
takes.
"""

from __future__ import annotations

import random
from typing import Callable, Iterable, List, Set


class ComplianceModel:
    name = "compliance"
    # which loads the driver uses to compare routes: "current" (they check a
    # normal nav app) or "router" (they trust the ETAs the router shows)
    judge = "current"

    def assign(self, user_ids: Iterable[int], rng: random.Random) -> None:
        """Called once before the run with the ids of all router users."""

    def follows(self, car_id: int, rec: List, own: List,
                estimate: Callable[[List], float]) -> bool:
        raise NotImplementedError


class FixedCompliance(ComplianceModel):
    """A fixed share ``c`` of users always follow; the rest never do.

    The router does not know who is who, and assumes everyone follows.
    """

    name = "fixed"

    def __init__(self, c: float):
        if not 0 <= c <= 1:
            raise ValueError("c must be in [0, 1]")
        self.c = c
        self.compliers: Set[int] = set()

    def assign(self, user_ids, rng):
        ids = sorted(user_ids)
        self.compliers = set(rng.sample(ids, round(self.c * len(ids))))

    def follows(self, car_id, rec, own, estimate):
        return car_id in self.compliers


class ToleranceCompliance(ComplianceModel):
    """Follow only if the recommendation looks at most ``tol`` slower than the
    driver's own choice (e.g. ``tol=0.1``: accept up to 10% longer).

    ``judge="current"``: the driver compares the two routes on current loads,
    as a normal nav app would show them. The router's route avoids congestion
    that has not formed yet, so it can *look* worse exactly when it helps.
    ``judge="router"``: the driver trusts the router's own (planned-load) ETAs.
    """

    name = "tolerance"

    def __init__(self, tol: float, judge: str = "current"):
        if judge not in ("current", "router"):
            raise ValueError("judge must be 'current' or 'router'")
        self.tol = tol
        self.judge = judge

    def follows(self, car_id, rec, own, estimate):
        if rec[:2] == own[:2]:
            return True  # same next edge: nothing to decide
        return estimate(rec) <= (1 + self.tol) * estimate(own)


def as_compliance(c) -> ComplianceModel:
    if isinstance(c, ComplianceModel):
        return c
    return FixedCompliance(float(c))
