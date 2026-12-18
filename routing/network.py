"""Road networks and edge cost functions.

Two congestion models, both functions of ``n`` = cars currently on the edge:

* ``EdgeParams`` (the original ``traffic_env.py`` model):
  ``base_time + max(n - capacity, 0) * jam_factor``
* ``BPREdge`` (the standard Bureau of Public Roads function used with the
  Sioux Falls benchmark): ``free_flow_time * (1 + b * (n / capacity) ** power)``
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class EdgeParams:
    base_time: float
    capacity: float
    jam_factor: float

    def time(self, n: float) -> float:
        return self.base_time + max(n - self.capacity, 0) * self.jam_factor


@dataclass(frozen=True)
class BPREdge:
    """BPR travel time on the number of cars on the link, with queue discharge.

    Plain BPR on occupancy has a flaw for dynamic simulation: the outflow
    ``n / time(n)`` peaks and then falls toward 0 as the link fills, so a jam
    never clears. Past the occupancy ``n*`` where outflow peaks, this link
    instead behaves like a queue that discharges at that peak rate:
    ``time(n) = n / max_outflow``. Travel time stays continuous and increasing.
    Set ``queue=False`` for plain BPR.
    """

    free_flow_time: float
    capacity: float  # in cars on the edge at once (not cars per hour)
    b: float = 0.15
    power: float = 4.0
    queue: bool = True

    def _bpr(self, n: float) -> float:
        return self.free_flow_time * (1 + self.b * (n / self.capacity) ** self.power)

    @property
    def critical_occupancy(self) -> float:
        # d/dn [n / bpr(n)] = 0  <=>  (n/c)^power = 1 / (b (power - 1))
        return self.capacity * (1 / (self.b * (self.power - 1))) ** (1 / self.power)

    def time(self, n: float) -> float:
        if self.queue and self.b > 0 and self.power > 1:
            nc = self.critical_occupancy
            if n > nc:
                return n * self._bpr(nc) / nc
        return self._bpr(n)


def travel_time(p, n: float) -> float:
    """Time to traverse an edge that holds ``n`` cars."""
    return p.time(n)


def marginal_cost(p: EdgeParams, n: int) -> float:
    """Increase in total edge cost when one more car joins an edge holding ``n``.

    Total cost on an edge is ``n * travel_time(n)``. Routing every car on this
    quantity instead of its own travel time is the classic way to push
    selfish routing toward the system optimum (it is what a Pigouvian toll
    would charge).
    """
    return (n + 1) * travel_time(p, n + 1) - n * travel_time(p, n)


def braess_network(with_link: bool = True, link_time: float = 0.1) -> nx.DiGraph:
    """The 4-node Braess network used throughout the original repo.

    A->B and C->D are congestible (0.01 per car), A->C and B->D take 4,
    and the optional B->C shortcut is what creates the paradox.
    """
    G = nx.DiGraph()
    G.add_edge("A", "B", params=EdgeParams(0, 0, 0.01))
    G.add_edge("A", "C", params=EdgeParams(4, 1_000_000, 0))
    G.add_edge("B", "D", params=EdgeParams(4, 1_000_000, 0))
    G.add_edge("C", "D", params=EdgeParams(0, 0, 0.01))
    if with_link:
        G.add_edge("B", "C", params=EdgeParams(link_time, 100_000, 0))
    return G
