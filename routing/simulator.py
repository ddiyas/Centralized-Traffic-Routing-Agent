"""Time-stepped traffic simulator with per-car results and partial compliance.

Dynamics match the original ``traffic_env.py``: every step, a car on an edge
advances by ``1 / travel_time(current load)`` of the edge's length, and it
picks its next edge when it reaches a node.

What is new:

* **Per-car results** (path, departure, arrival, travel time), so individual
  outcomes can be measured and not only the system mean.
* **Compliance**: each car either follows the central router or routes
  selfishly. ``compliant=None`` means everyone follows the central router.
* **Information mode**:
    - ``"sequential"`` (default): cars that decide in the same step do so one
      after another, each seeing the loads created by the earlier ones. This
      approximates a selfish (user) equilibrium.
    - ``"stale"``: every car deciding in a step sees the same snapshot taken at
      the start of the step. This reproduces the herding behaviour of the
      original ``traffic_baseline.py``, where all 400 cars pick the same path.
* **Two views of the network** (chosen per router, see ``Router.view``):
  current loads, or planned loads (every car's remaining planned route).
  Planned loads currently count *all* cars' plans. A real central router
  would only know its own users' plans; that is part of the compliance study.
* Arrival is counted at the *end* of the step in which the car reaches its
  destination, so an edge that takes 4 time units takes 4 steps.
* An edge whose travel time is 0 is crossed in a single step. In the
  original code a car on such an edge never moved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional, Set

import networkx as nx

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
    compliant: bool
    path: List = field(default_factory=list)
    arrive: Optional[int] = None
    status: str = "waiting"  # waiting | en-route | arrived | stuck | unfinished

    @property
    def travel_time(self) -> Optional[int]:
        return None if self.arrive is None else self.arrive - self.depart


def uniform_trips(n: int, origin="A", dest="D", depart: int = 0) -> List[Trip]:
    """The original experiment: ``n`` cars from A to D, all leaving at once."""
    return [Trip(i + 1, origin, dest, depart) for i in range(n)]


class Simulator:
    def __init__(
        self,
        G: nx.DiGraph,
        trips: Iterable[Trip],
        central_router: Router,
        selfish_router: Optional[Router] = None,
        compliant: Optional[Set[int]] = None,
        info: str = "sequential",
        max_steps: int = 10_000,
    ):
        if info not in ("sequential", "stale"):
            raise ValueError("info must be 'sequential' or 'stale'")
        self.G = G
        self.trips = sorted(trips, key=lambda t: (t.depart, t.car_id))
        self.central = central_router
        self.selfish = selfish_router or SelfishRouter()
        self.compliant = compliant
        self.info = info
        self.max_steps = max_steps

    def _is_compliant(self, car_id: int) -> bool:
        return self.compliant is None or car_id in self.compliant

    def _snapshot(self, loads, planned):
        if self.info != "stale":
            return None
        return {"current": dict(loads), "planned": dict(planned)}

    def run(self) -> Dict[int, CarResult]:
        G = self.G
        loads: Dict[tuple, int] = {(u, v): 0 for u, v in G.edges()}
        planned: Dict[tuple, int] = {(u, v): 0 for u, v in G.edges()}
        plan: Dict[int, List[tuple]] = {}  # car_id -> remaining planned edges
        results: Dict[int, CarResult] = {}
        edge_of: Dict[int, tuple] = {}  # car_id -> edge it is on
        pos: Dict[int, float] = {}
        trip_iter = iter(self.trips)
        next_trip = next(trip_iter, None)

        def decide(car: CarResult, node, snapshot) -> None:
            """Put ``car`` on its next edge out of ``node`` (or mark it done)."""
            # forget the car's old plan so it does not see itself
            for e in plan.pop(car.car_id, []):
                planned[e] -= 1
            if node == car.dest:
                return
            router = self.central if car.compliant else self.selfish
            if snapshot is not None:
                view = snapshot[router.view]
            else:
                view = loads if router.view == "current" else planned
            try:
                path = router.route(G, view, node, car.dest)
            except nx.NetworkXNoPath:
                car.status = "stuck"
                return
            edges = list(zip(path[:-1], path[1:]))
            plan[car.car_id] = edges
            for pe in edges:
                planned[pe] += 1
            e = edges[0]
            loads[e] += 1
            edge_of[car.car_id] = e
            pos[car.car_id] = 0.0
            car.path.append(path[1])
            car.status = "en-route"

        T = 0
        while T < self.max_steps:
            snapshot = self._snapshot(loads, planned)

            # 1. departures
            while next_trip is not None and next_trip.depart <= T:
                t = next_trip
                car = CarResult(
                    t.car_id, t.origin, t.dest, t.depart,
                    self._is_compliant(t.car_id), path=[t.origin],
                )
                results[t.car_id] = car
                if t.origin == t.dest:
                    car.arrive, car.status = T, "arrived"
                else:
                    decide(car, t.origin, snapshot)
                next_trip = next(trip_iter, None)

            # 2. movement, using the loads at the start of the movement phase
            weights = {e: travel_time(G.edges[e]["params"], n) for e, n in loads.items()}
            finished = []
            for cid, e in edge_of.items():
                w = weights[e]
                pos[cid] += math.inf if w <= 0 else 1.0 / w
                if pos[cid] >= 1.0 - 1e-9:
                    finished.append(cid)

            # 3. cars that reached a node leave their edge, then pick the next one
            snapshot = self._snapshot(loads, planned)
            for cid in finished:
                e = edge_of.pop(cid)
                loads[e] -= 1
                planned[e] -= 1
                plan[cid].pop(0)
                del pos[cid]
            for cid in finished:
                car = results[cid]
                node = car.path[-1]
                if node == car.dest:
                    car.arrive, car.status = T + 1, "arrived"
                else:
                    decide(car, node, snapshot)

            T += 1
            if next_trip is None and not edge_of:
                break

        for car in results.values():
            if car.status == "en-route":
                car.status = "unfinished"
        return results


def run(
    G: nx.DiGraph,
    trips: Iterable[Trip],
    central_router: Router,
    compliance: float = 1.0,
    seed: int = 0,
    **kwargs,
) -> Dict[int, CarResult]:
    """Convenience wrapper: a random ``compliance`` fraction follows the router."""
    import random

    trips = list(trips)
    if compliance >= 1.0:
        compliant = None
    else:
        rng = random.Random(seed)
        k = round(compliance * len(trips))
        compliant = set(rng.sample([t.car_id for t in trips], k))
    return Simulator(G, trips, central_router, compliant=compliant, **kwargs).run()
