"""Routing policies.

A router answers one question: a car is standing at ``node`` and wants to
reach ``dest``; given how many cars are on each edge right now, which path
should it take? Only the first edge of the answer is acted on, because every
car asks again at each node it reaches.
"""

from __future__ import annotations

from typing import Callable, Dict, Hashable, List, Tuple

import networkx as nx

from .network import EdgeParams, marginal_cost, travel_time

Loads = Dict[Tuple[Hashable, Hashable], int]


class Router:
    """Base router.

    ``view`` says which loads the router sees when it decides:

    * ``"current"``: cars on each edge *right now*. This is what a real-time
      navigation app knows. It cannot see congestion that is about to form
      downstream.
    * ``"planned"``: cars whose remaining planned route uses each edge,
      including the ones on it now. This is the *preemptive* view: a central
      router that hands out routes knows where its users are headed.
      (It ignores *when* they get there; time-dependent planned loads come later.)
    """

    name = "router"

    def __init__(self, view: str = "current"):
        if view not in ("current", "planned"):
            raise ValueError("view must be 'current' or 'planned'")
        self.view = view

    def edge_weight(self, p: EdgeParams, n: int) -> float:
        raise NotImplementedError

    def route(self, G: nx.DiGraph, loads: Loads, node, dest) -> List:
        def w(u, v, data):
            return self.edge_weight(data["params"], loads.get((u, v), 0))

        return nx.dijkstra_path(G, node, dest, weight=w)


class SelfishRouter(Router):
    """Shortest path on the travel time the car would face if it joined now.

    This is how an individual driver (or Google Maps / Waze) routes: it
    minimises the car's own time and ignores the delay it adds to others.
    """

    name = "selfish"

    def edge_weight(self, p, n):
        return travel_time(p, n + 1)


class MarginalCostRouter(Router):
    """Shortest path on marginal (system) cost: no RL, textbook system-optimal.

    Each car is charged its own travel time *plus* the delay it imposes on
    everyone already on the edge. Any learned centralized router should be
    compared against this.
    """

    name = "marginal"

    def edge_weight(self, p, n):
        return marginal_cost(p, n)


ROUTERS: Dict[str, Callable[[], Router]] = {
    "selfish": SelfishRouter,
    "marginal": MarginalCostRouter,
}
