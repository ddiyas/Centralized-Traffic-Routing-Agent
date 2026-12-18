"""Time-stepped traffic simulator with per-car results, router users and compliance.

Dynamics match the original ``traffic_env.py``: every step, a car on an edge
advances by ``1 / travel_time(current load)`` of the edge's length, and it
picks its next edge when it reaches a node.

Who routes how
--------------
* A share ``penetration`` (p) of cars are router **users**; the rest are
  **non-users** who route selfishly on current loads (like any nav app).
* At each node, a user gets a recommendation from the central router and a
  **compliance model** decides whether they follow it. A user who does not
  follow routes like a non-user. ``compliance`` may be a number c (a fixed
  share c of users always follow) or a ``ComplianceModel``.
* Result groups: ``nonuser``, ``complier`` (user who followed every
  recommendation) and ``defector`` (user who ignored at least one).

What the central router knows (``knowledge``), for a router whose ``view``
is ``"planned"``:
* ``"oracle"``: every car's remaining planned route.
* ``"users"``: what a real deployed router could know: how many cars are on
  each edge right now (from sensors / probe data) plus the *recommended*
  remaining routes of its own users. It assumes users follow its advice: a
  user who takes the recommended next edge is assumed to keep following; one
  who deviates is only counted where they actually are, until the next node.
Routers with ``view="current"`` see only current loads either way.

Non-users and defectors use ``selfish_router`` (default: selfish on current
loads, like a nav app). Pass ``SelfishRouter("planned")`` to make them
perfectly informed (they see every car's plan), as in Wardrop/Stackelberg
theory.

Information timing (``info``):
* ``"sequential"`` (default): cars deciding in the same step decide one after
  another, each seeing the loads created by the earlier ones.
* ``"stale"``: every car deciding in a step sees one snapshot taken at the
  start of the step. This reproduces the herding of the original
  ``traffic_baseline.py``.

Other conventions: arrival is counted at the end of the step in which the car
reaches its destination (an edge that takes 4 time units takes 4 steps), and
an edge whose travel time is 0 is crossed in one step.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional

import networkx as nx

from .compliance import ComplianceModel, FixedCompliance, as_compliance
from .network import travel_time
from .routers import Router, SelfishRouter


@dataclass(frozen=True)
class Trip:
    car_id: int
    origin: Hashable
    dest: Hashable
    depart: int = 0


@dataclass
class CarResult:
    car_id: int
    origin: Hashable
    dest: Hashable
    depart: int
    user: bool = True
    path: List = field(default_factory=list)
    arrive: Optional[int] = None
    status: str = "waiting"  # waiting | en-route | arrived | stuck | unfinished
    decisions: int = 0  # recommendations received (users only)
    followed: int = 0  # recommendations followed

    @property
    def travel_time(self) -> Optional[int]:
        return None if self.arrive is None else self.arrive - self.depart

    @property
    def compliant(self) -> bool:
        """Followed the central router at every node (non-users never do)."""
        return self.user and self.followed == self.decisions

    @property
    def group(self) -> str:
        if not self.user:
            return "nonuser"
        return "complier" if self.compliant else "defector"


def uniform_trips(n: int, origin="A", dest="D", depart: int = 0) -> List[Trip]:
    """The original experiment: ``n`` cars from A to D, all leaving at once."""
    return [Trip(i + 1, origin, dest, depart) for i in range(n)]


class Simulator:
    def __init__(
        self,
        G: nx.DiGraph,
        trips: Iterable[Trip],
        central_router: Router,
        penetration: float = 1.0,
        compliance=1.0,
        knowledge: str = "oracle",
        selfish_router: Optional[Router] = None,
        info: str = "sequential",
        seed: int = 0,
        max_steps: int = 10_000,
    ):
        if info not in ("sequential", "stale"):
            raise ValueError("info must be 'sequential' or 'stale'")
        if knowledge not in ("oracle", "users"):
            raise ValueError("knowledge must be 'oracle' or 'users'")
        self.G = G
        self.trips = sorted(trips, key=lambda t: (t.depart, t.car_id))
        self.central = central_router
        self.selfish = selfish_router or SelfishRouter("current")
        self.compliance: ComplianceModel = as_compliance(compliance)
        self.knowledge = knowledge
        self.info = info
        self.max_steps = max_steps

        rng = random.Random(seed)
        ids = [t.car_id for t in self.trips]
        self.users = set(rng.sample(ids, round(penetration * len(ids))))
        self.compliance.assign(self.users, rng)

    # ------------------------------------------------------------------ views
    def _views(self, snapshot=None):
        """The loads each kind of observer sees right now."""
        if snapshot is not None:
            return snapshot
        planned = self.planned_oracle if self.knowledge == "oracle" else self.planned_users
        return {"current": self.loads, "planned": planned, "oracle": self.planned_oracle}

    def _snapshot(self):
        if self.info != "stale":
            return None
        v = self._views()
        return {k: dict(d) for k, d in v.items()}

    def _estimate(self, path, loads):
        G = self.G
        return sum(
            travel_time(G.edges[u, v]["params"], loads[(u, v)] + 1)
            for u, v in zip(path[:-1], path[1:])
        )

    # -------------------------------------------------------------- decisions
    def _forget_plans(self, cid):
        for e in self.plan.pop(cid, []):
            self.planned_oracle[e] -= 1
        for e in self.believed.pop(cid, []):
            self.planned_users[e] -= 1

    def _decide(self, car: CarResult, node, snapshot) -> None:
        """Put ``car`` on its next edge out of ``node``."""
        cid = car.car_id
        self._forget_plans(cid)  # so the car does not see itself
        views = self._views(snapshot)
        G = self.G
        try:
            own_view = views["current"] if self.selfish.view == "current" else views["oracle"]
            if not car.user:
                path = self.selfish.route(G, own_view, node, car.dest)
                rec = None
            else:
                rec = self.central.route(G, views[self.central.view], node, car.dest)
                model = self.compliance
                if isinstance(model, FixedCompliance):
                    follow = model.follows(cid, rec, None, None)
                    own = None if follow else self.selfish.route(G, own_view, node, car.dest)
                else:
                    own = self.selfish.route(G, own_view, node, car.dest)
                    judge_loads = views["current"] if model.judge == "current" else views["planned"]
                    follow = model.follows(cid, rec, own, lambda p: self._estimate(p, judge_loads))
                car.decisions += 1
                car.followed += follow
                path = rec if follow else own
        except nx.NetworkXNoPath:
            car.status = "stuck"
            return

        edges = list(zip(path[:-1], path[1:]))
        self.plan[cid] = edges
        for e in edges:
            self.planned_oracle[e] += 1
        if rec is not None and rec[1] == path[1]:
            believed = list(zip(rec[1:-1], rec[2:]))  # future edges only
            self.believed[cid] = believed
            for e in believed:
                self.planned_users[e] += 1
        e = edges[0]
        self.loads[e] += 1
        self.planned_users[e] += 1  # the router observes where every car is
        self.edge_of[cid] = e
        self.pos[cid] = 0.0
        car.path.append(path[1])
        car.status = "en-route"

    # -------------------------------------------------------------------- run
    def run(self) -> Dict[int, CarResult]:
        G = self.G
        self.loads = {e: 0 for e in G.edges()}  # cars on each edge now
        self.planned_oracle = defaultdict(int)  # all cars' remaining routes
        self.planned_users = defaultdict(int)  # occupancy + users' recommended future
        for e in G.edges():
            self.planned_oracle[e] = 0
            self.planned_users[e] = 0
        self.plan: Dict[int, List[tuple]] = {}
        self.believed: Dict[int, List[tuple]] = {}
        self.edge_of: Dict[int, tuple] = {}
        self.pos: Dict[int, float] = {}

        results: Dict[int, CarResult] = {}
        trip_iter = iter(self.trips)
        next_trip = next(trip_iter, None)

        T = 0
        while T < self.max_steps:
            # 1. departures
            snapshot = self._snapshot()
            while next_trip is not None and next_trip.depart <= T:
                t = next_trip
                car = CarResult(t.car_id, t.origin, t.dest, t.depart,
                                user=t.car_id in self.users, path=[t.origin])
                results[t.car_id] = car
                if t.origin == t.dest:
                    car.arrive, car.status = T, "arrived"
                else:
                    self._decide(car, t.origin, snapshot)
                next_trip = next(trip_iter, None)

            # 2. movement, using the loads at the start of the movement phase
            weights = {e: travel_time(G.edges[e]["params"], n) for e, n in self.loads.items()}
            finished = []
            for cid, e in self.edge_of.items():
                w = weights[e]
                self.pos[cid] += math.inf if w <= 0 else 1.0 / w
                if self.pos[cid] >= 1.0 - 1e-9:
                    finished.append(cid)

            # 3. cars that reached a node leave their edge, then pick the next one
            snapshot = self._snapshot()
            for cid in finished:
                e = self.edge_of.pop(cid)
                self.loads[e] -= 1
                self.planned_oracle[e] -= 1
                self.planned_users[e] -= 1
                self.plan[cid].pop(0)
                del self.pos[cid]
            for cid in finished:
                car = results[cid]
                node = car.path[-1]
                if node == car.dest:
                    car.arrive, car.status = T + 1, "arrived"
                    self._forget_plans(cid)
                else:
                    self._decide(car, node, snapshot)

            T += 1
            if next_trip is None and not self.edge_of:
                break

        for car in results.values():
            if car.status == "en-route":
                car.status = "unfinished"
        return results


def run(
    G: nx.DiGraph,
    trips: Iterable[Trip],
    central_router: Router,
    penetration: float = 1.0,
    compliance=1.0,
    **kwargs,
) -> Dict[int, CarResult]:
    """Convenience wrapper around ``Simulator(...).run()``."""
    return Simulator(G, list(trips), central_router, penetration=penetration,
                     compliance=compliance, **kwargs).run()
