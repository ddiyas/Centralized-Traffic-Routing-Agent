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
    assert m["n_complier"] == 100 and m["n_defector"] == 300 and m["n_nonuser"] == 0


# ---------------------------------------------------------------- step 2
from routing import BPREdge, ToleranceCompliance  # noqa: E402


def test_penetration_zero_means_no_users():
    res = run(braess_network(True), TRIPS, MarginalCostRouter("planned"), penetration=0.0)
    m = system_metrics(res)
    assert m["n_nonuser"] == 400 and m["follow_rate"] is None


def test_users_knowledge_equals_oracle_at_full_compliance():
    # if every car uses and follows the router, its users' plans are all plans
    a = run(braess_network(True), TRIPS, MarginalCostRouter("planned"), knowledge="oracle")
    b = run(braess_network(True), TRIPS, MarginalCostRouter("planned"), knowledge="users")
    assert {i: r.path for i, r in a.items()} == {i: r.path for i, r in b.items()}


def test_infinite_tolerance_is_full_compliance():
    full = run(braess_network(True), TRIPS, MarginalCostRouter("planned"))
    tol = run(braess_network(True), TRIPS, MarginalCostRouter("planned"),
              compliance=ToleranceCompliance(1e9))
    assert system_metrics(tol)["follow_rate"] == 1.0
    assert system_metrics(tol)["mean_tt"] == system_metrics(full)["mean_tt"]


def test_partial_penetration_groups():
    res = run(braess_network(True), TRIPS, MarginalCostRouter("planned"),
              penetration=0.5, compliance=0.5, knowledge="users", seed=3)
    m = system_metrics(res)
    assert m["n_nonuser"] == 200 and m["n_complier"] == 100 and m["n_defector"] == 100
    assert all(r.status == "arrived" for r in res.values())


def test_bpr_queue_discharge_never_reduces_outflow():
    e = BPREdge(free_flow_time=5, capacity=10)
    outflow = [n / e.time(n) for n in range(1, 200)]
    assert all(b >= a - 1e-12 for a, b in zip(outflow, outflow[1:]))
    nc = e.critical_occupancy
    assert e.time(nc - 1e-9) == pytest.approx(e.time(nc + 1e-9), rel=1e-6)


def test_stackelberg_theory_endpoints():
    import numpy as np
    from experiments.stackelberg_theory import D, evaluate, linear_costs

    a, B = linear_costs(braess_network(True))
    assert evaluate(a, B, np.zeros(3), D)["mean_all"] == pytest.approx(7.9)  # selfish
    assert evaluate(a, B, np.array([D / 2, D / 2, 0]), 0)["mean_all"] == pytest.approx(6.0)  # optimum
