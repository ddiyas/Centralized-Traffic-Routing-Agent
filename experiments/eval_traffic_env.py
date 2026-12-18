"""Fair comparison inside the ORIGINAL ``TrafficEnv`` (the env PPO was trained in).

Each policy is run in exactly the same dynamics as the PPO agent, so the
numbers are directly comparable to PPO's.

Policies:
  always_first / always_second  every car takes successor 0 / 1 at a choice node
                                (at B: 0 = B->D, 1 = B->C)
  selfish   at each choice node, shortest path on current travel times
  marginal  at each choice node, shortest path on marginal cost (no RL)
  best_split brute-force: the first k cars to reach B take B->C, the rest B->D;
             the best k found is the best result *any* policy that only
             controls node B can reach in this env (cars are identical)
  ppo       a saved stable-baselines3 checkpoint (needs stable-baselines3)

Usage:
  python -m experiments.eval_traffic_env
  python -m experiments.eval_traffic_env --ppo ppo_traffic_checkpoint_10000.zip

Note: TrafficEnv counts travel time as (step index - start), one step less
than the ``routing`` simulator. Compare numbers only within one simulator.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from traffic_env import TrafficEnv  # noqa: E402

# observation = 2 features x 5 edges + 3 features per car
N_EDGE_FEATURES = 10


def _next_node(car):
    if car["status"] != "en-route" or car["path_index"] + 1 >= len(car["path"]):
        return None
    return car["path"][car["path_index"] + 1]


def _actions_from_choice(env, choose):
    """Build TrafficEnv's action vector from ``choose(env, node, dest) -> next node``."""
    actions = np.zeros(env.max_cars, dtype=np.int64)
    for cid, car in env.cars.items():
        node = _next_node(car)
        if node is None or node == car["end"]:
            continue
        succ = list(env.G.successors(node))
        if len(succ) > 1:
            actions[cid - 1] = succ.index(choose(env, node, car["end"]))
    return actions


def _selfish(env, node, dest):
    env.update_weights()
    return nx.dijkstra_path(env.G, node, dest, weight="weight")[1]


def _marginal(env, node, dest):
    def w(u, v, d):
        n = len(d["active_cars"])
        t = lambda k: d["base_time"] + max(k - d["capacity"], 0) * d["jam_factor"]
        return (n + 1) * t(n + 1) - n * t(n)

    return nx.dijkstra_path(env.G, node, dest, weight=w)[1]


def run_episode(policy, n_cars, max_steps=100):
    """``policy(env, obs) -> actions``. Returns per-car travel times and paths."""
    env = TrafficEnv(max_cars=n_cars)
    obs, _ = env.reset()
    done, steps = False, 0
    while not done and steps < max_steps:
        obs, _, term, trunc, _ = env.step(policy(env, obs))
        done = term or trunc
        steps += 1
    tt = {cid: c["total_time"] for cid, c in env.cars.items() if c["status"] == "arrived"}
    paths = Counter("".join(c["path"]) for c in env.cars.values())
    return tt, paths


def summarize(name, tt, paths, n_cars, ref=None):
    t = np.array(list(tt.values()), dtype=float)
    line = (
        f"{name:<22} arrived {len(t):>4}/{n_cars}  mean {t.mean():6.3f}  "
        f"p95 {np.percentile(t, 95):5.1f}  max {t.max():4.0f}"
    )
    if ref is not None:
        ids = [i for i in tt if i in ref]
        d = np.array([tt[i] - ref[i] for i in ids], dtype=float)
        line += f"  | vs selfish: {(d > 0).mean()*100:5.1f}% worse, {(d < 0).mean()*100:5.1f}% better"
    print(line + f"  paths {dict(paths)}")
    return float(t.mean())


def best_split(n_cars):
    best = None
    for k in range(0, n_cars + 1, max(1, n_cars // 80)):
        def policy(env, obs, k=k):
            # cars reach B in id order; send the first k to C
            acts = np.zeros(env.max_cars, dtype=np.int64)
            acts[:k] = 1
            return acts
        tt, paths = run_episode(policy, n_cars)
        m = np.mean(list(tt.values())) if len(tt) == n_cars else np.inf
        if best is None or m < best[0]:
            best = (m, k, tt, paths)
    return best


def baselines(n_cars):
    print(f"\n=== Original TrafficEnv, {n_cars} cars A->D (Braess network with B->C link) ===")
    ref, paths = run_episode(lambda env, obs: _actions_from_choice(env, _selfish), n_cars)
    summarize("selfish", ref, paths, n_cars)
    for name, pol in [
        ("always_first (B->D)", lambda env, obs: np.zeros(env.max_cars, dtype=np.int64)),
        ("always_second (B->C)", lambda env, obs: np.ones(env.max_cars, dtype=np.int64)),
        ("marginal", lambda env, obs: _actions_from_choice(env, _marginal)),
    ]:
        tt, paths = run_episode(pol, n_cars)
        summarize(name, tt, paths, n_cars, ref)
    _, k, tt, paths = best_split(n_cars)
    summarize(f"best_split k={k}", tt, paths, n_cars, ref)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", type=int, default=400)
    ap.add_argument("--ppo", nargs="*", default=[], help="PPO checkpoint .zip files")
    args = ap.parse_args()

    models = []
    if args.ppo:
        try:
            from stable_baselines3 import PPO
        except ImportError:
            print("stable-baselines3 is not installed; skipping PPO evaluation.")
            args.ppo = []
        # schedules are pickled lambdas that fail to load across Python versions;
        # they are only needed for training, so replace them
        dummy = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
        for ckpt in args.ppo:
            model = PPO.load(ckpt, custom_objects=dummy)
            n = (model.observation_space.shape[0] - N_EDGE_FEATURES) // 3
            models.append((ckpt, model, n))

    sizes = sorted({args.cars} | {n for _, _, n in models})
    for n_cars in sizes:
        ref = baselines(n_cars)
        for ckpt, model, n in models:
            if n != n_cars:
                continue
            tt, paths = run_episode(
                lambda env, obs: model.predict(obs, deterministic=True)[0], n_cars
            )
            summarize(f"ppo {os.path.basename(ckpt)}", tt, paths, n_cars, ref)


if __name__ == "__main__":
    main()
