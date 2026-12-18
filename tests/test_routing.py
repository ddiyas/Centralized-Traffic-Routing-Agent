import networkx as nx
import pytest

from routing import (
    EdgeParams,
    MarginalCostRouter,
    SelfishRouter,
    Simulator,
    braess_network,
    marginal_cost,
    paired_metrics,
    path_counts,
    run,
    system_metrics,
    travel_time,
    uniform_trips,
)

TRIPS = uniform_trips(400)


def test_cost_functions():
    p = EdgeParams(base_time=1, capacity=2, jam_factor=0.5)
    assert travel_time(p, 0) == 1
    assert travel_time(p, 4) == 2
    # marginal = (n+1) t(n+1) - n t(n)
    assert marginal_cost(p, 4) == pytest.approx(5 * 2.5 - 4 * 2)


def test_everyone_arrives():
    res = Simulator(braess_network(True), TRIPS, MarginalCostRouter("planned")).run()
    assert all(r.status == "arrived" for r in res.values())
    assert all(r.path[0] == "A" and r.path[-1] == "D" for r in res.values())


def test_no_link_selfish_planned_is_even_split():
    res = Simulator(braess_network(False), TRIPS, SelfishRouter("planned")).run()
    assert path_counts(res) == {"ABD": 200, "ACD": 200}
    assert system_metrics(res)["mean_tt"] == pytest.approx(6.0)


def test_stale_information_herds():
    res = Simulator(braess_network(True), TRIPS, SelfishRouter(), info="stale").run()
    assert len(path_counts(res)) == 1


def test_braess_paradox_and_marginal_beats_selfish():
    selfish_link = system_metrics(run(braess_network(True), TRIPS, SelfishRouter("planned")))
    selfish_nolink = system_metrics(run(braess_network(False), TRIPS, SelfishRouter("planned")))
    marginal_link = system_metrics(run(braess_network(True), TRIPS, MarginalCostRouter("planned")))
    assert selfish_link["mean_tt"] > selfish_nolink["mean_tt"]  # the paradox
    assert marginal_link["mean_tt"] < selfish_link["mean_tt"]


def test_zero_time_edge_does_not_freeze_cars():
    G = nx.DiGraph()
    G.add_edge("A", "B", params=EdgeParams(0, 10, 1))  # free below capacity
    G.add_edge("B", "C", params=EdgeParams(2, 10, 0))
    res = Simulator(G, uniform_trips(3, "A", "C"), SelfishRouter()).run()
    assert all(r.status == "arrived" for r in res.values())
    assert all(r.travel_time == 3 for r in res.values())  # 1 step + 2 steps


def test_paired_metrics_against_itself():
    res = run(braess_network(True), TRIPS, SelfishRouter("planned"))
    pm = paired_metrics(res, res)
    assert pm["pct_worse"] == 0 and pm["pct_better"] == 0
    assert pm["mean_ratio"] == pytest.approx(1.0)


def test_compliance_fraction():
    res = run(braess_network(True), TRIPS, MarginalCostRouter("planned"), compliance=0.25, seed=1)
    assert sum(r.compliant for r in res.values()) == 100
    m = system_metrics(res)
    assert m["mean_tt_compliant"] is not None and m["mean_tt_noncompliant"] is not None
