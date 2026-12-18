"""Road networks and edge cost functions.

The congestion model is the same as in the original ``traffic_env.py``:

    travel_time(n) = base_time + max(n - capacity, 0) * jam_factor

where ``n`` is the number of cars on the edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class EdgeParams:
    base_time: float
    capacity: float
    jam_factor: float


def travel_time(p: EdgeParams, n: int) -> float:
    """Time to traverse an edge that holds ``n`` cars."""
    return p.base_time + max(n - p.capacity, 0) * p.jam_factor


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
