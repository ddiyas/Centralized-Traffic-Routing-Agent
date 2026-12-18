"""Sioux Falls benchmark network (24 nodes, 76 links, 360,600 trips per hour).

Data: the Transportation Networks for Research repository
(https://github.com/bstabler/TransportationNetworks). Its licence says the data
is "for academic research purposes only", so it is downloaded on first use
into ``data/`` (git-ignored) and not committed to this repository.

Turning the static benchmark into our dynamic simulator:

* One time step = one unit of free-flow time (the benchmark's links take 2-10).
* Trips leave uniformly over a ``window``-step departure period, as if the
  benchmark's hourly demand were spread over that period.
* BPR capacity is converted from cars per hour to cars on the link at once
  (occupancy): ``capacity_per_hour * free_flow_time / window``. Both demand and
  capacity are multiplied by ``sample`` so a fraction of the trips can be
  simulated with the same congestion.
* ``demand`` scales the number of trips without scaling capacity, to make the
  network more or less congested.
"""

from __future__ import annotations

import os
import random
import re
import urllib.request
from typing import Dict, List, Tuple

import networkx as nx

from .network import BPREdge
from .simulator import Trip

BASE_URL = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "SiouxFalls")


def _fetch(name: str) -> str:
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + name, path)
    with open(path) as f:
        return f.read()


def load_links() -> List[dict]:
    text = _fetch("SiouxFalls_net.tntp").split("<END OF METADATA>")[1]
    links = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("~"):
            continue
        v = line.rstrip(";").split()
        links.append(dict(u=int(v[0]), v=int(v[1]), capacity=float(v[2]),
                          fft=float(v[4]), b=float(v[5]), power=float(v[6])))
    return links


def load_od() -> Dict[Tuple[int, int], float]:
    text = _fetch("SiouxFalls_trips.tntp").split("<END OF METADATA>")[1]
    od = {}
    for block in text.split("Origin")[1:]:
        lines = block.strip().splitlines()
        o = int(lines[0])
        for d, vol in re.findall(r"(\d+)\s*:\s*([\d.]+)", " ".join(lines[1:])):
            if float(vol) > 0 and int(d) != o:
                od[(o, int(d))] = float(vol)
    return od


def sioux_falls_network(sample: float = 0.02, window: int = 60) -> nx.DiGraph:
    G = nx.DiGraph()
    for l in load_links():
        cap = l["capacity"] * l["fft"] / window * sample
        G.add_edge(l["u"], l["v"], params=BPREdge(l["fft"], cap, l["b"], l["power"]))
    return G


def sioux_falls_trips(sample: float = 0.02, demand: float = 1.0,
                      window: int = 60, seed: int = 0) -> List[Trip]:
    """Sample trips from the OD matrix, departing uniformly over ``window`` steps."""
    rng = random.Random(seed)
    trips = []
    for (o, d), vol in sorted(load_od().items()):
        x = vol * sample * demand
        n = int(x) + (rng.random() < x - int(x))  # unbiased rounding
        for _ in range(n):
            trips.append((rng.randrange(window), o, d))
    trips.sort()
    return [Trip(i + 1, o, d, t) for i, (t, o, d) in enumerate(trips)]
