# Centralized Traffic Routing Agent

A centralized traffic routing system that uses PPO (Proximal Policy Optimization) to avoid Braess' Paradox inefficiencies and optimize system-wide traffic flow.

## Overview

This project implements a reinforcement learning solution to the classic Braess' Paradox problem in traffic routing. Instead of allowing selfish routing where individual drivers choose their own paths, a centralized agent makes routing decisions that optimize overall system performance.

**Key Result**: In the training environment (400 cars), PPO cuts mean travel time from 7.90 (selfish) to 6.44, an 18.5% reduction, close to the 6.43 that the best possible policy reaches there. See [Corrected baselines](#corrected-baselines). (The original 33% figure was measured against a herding baseline and is superseded.)

> The original code from Summer 2025 is preserved unchanged on the `original-research` branch.

## Background: Braess' Paradox

Braess' Paradox demonstrates that adding a new road to a traffic network can actually increase overall travel time when drivers route selfishly. The theoretical "price of anarchy" for this scenario is 4/3, meaning selfish routing can be 33% worse than optimal centralized routing.

## Technical Approach

### Environment (`traffic_env.py`)
- **Custom Gymnasium Environment**: 4-node traffic network (A→B→D, A→C→D with congestion-prone direct routes)
- **State Space**: Edge weights, active car counts, and car positions/status
- **Action Space**: Multi-discrete actions for next-node selection at decision points
- **Reward Function**: Negative system-wide travel time (encourages faster overall completion)

### Network Model
- **Congestion Model**: Travel time = base_time + max(cars - capacity, 0) × jam_factor
- **Dynamic Routing**: Cars can be rerouted at intermediate nodes based on agent decisions
- **Real-time Updates**: Edge weights updated each timestep based on current traffic load

### Training (`train_agent.py`)
- **Algorithm**: PPO (Proximal Policy Optimization)
- **Scale**: 400 cars per episode
- **Parallel Training**: 4 environments for sample efficiency
- **Evaluation**: Multi-episode testing with arrival rate and completion time metrics

## Results

- **18.5% Travel Time Improvement** over selfish routing in the training environment (near the best achievable; see below)
- **System-wide Optimization**: Agent learns to balance load across available routes
- **Braess' Paradox Avoidance**: Centralized control prevents the inefficiencies of selfish routing

## Corrected baselines

### What was wrong with the original comparison
1. `traffic_baseline.py` makes every car decide at the same moment from the same snapshot of the roads, so all 400 cars take the *same* path (it averages 8.0 even without the B->C link, where an even split gives 6.0). That is herding, not selfish equilibrium, and it inflated the gain.
2. In `traffic_env.py`, `reset()` assigns each car's first edge by greedy Dijkstra, so 390 of 400 cars are already on A->B. PPO only chooses B->D vs B->C at node B, so the best result any policy can reach in this env is bounded (found by brute force below).
3. There was no non-RL system-optimal baseline. `routing/` adds marginal-cost routing for this.

### PPO in its own environment (`python -m experiments.eval_traffic_env --ppo *.zip`)

| Policy | 400 cars | 4,000 cars |
|---|---|---|
| Selfish (shortest current travel time at B) | 7.900 | 43.10 |
| All cars B->D | 6.925 | 36.78 |
| Best possible B split (brute force) | **6.425** | **36.78** |
| PPO (`checkpoint_4000`, trained on 400 cars) | **6.438** | n/a |
| PPO (`checkpoint_10000`, trained on 4,000 cars) | n/a | 39.37 |

At 400 cars PPO is essentially optimal. At 4,000 cars it keeps a roughly 50/50 split at B, which is no longer optimal there.

### General simulator (`python -m experiments.run_baselines [--compliance 0.5]`)

The new `routing/` package is independent of any one policy. It adds per-car results, partial compliance, and two kinds of information a router can see:

* **current** loads: cars on each edge right now (what a navigation app sees). With this view, selfish cars cannot see congestion that is about to form downstream.
* **planned** loads: every car's remaining planned route, i.e. the *preemptive* view a central router has when it hands out the routes.

400 cars, Braess network with the B->C link (mean travel time; "% worse" = share of cars slower than in the paired all-selfish run):

| Scenario | Mean | % worse off | Worst car vs its selfish time |
|---|---|---|---|
| Original baseline (herding) | 9.00 | 0 | 1.00x |
| Selfish, planned loads (approx. user equilibrium) | 8.92 | 0 | 1.00x |
| Marginal-cost routing, planned loads (no RL) | **6.51** | 1.2% | 1.40x |
| Selfish without the B->C link | 6.00 | 1.2% | 1.20x |

At 50% compliance with the marginal-cost router, cars that follow the router average 7.24 and cars that ignore it average 7.00: an early sign of the free-rider effect that the compliance study will measure.

Note: `TrafficEnv` counts travel time one step lower than `routing/`, so compare numbers within one simulator only.

## Compliance study (step 2)

How much does the router help when only some drivers use it (penetration p)
and only some of those follow it (compliance c)? Full write-up with figures:
[`results/STEP2_RESULTS.md`](results/STEP2_RESULTS.md). In short:

* No threshold: savings grow smoothly with the share of drivers following the
  router, up to the network's ceiling. That ceiling is about 25% on Braess but
  only **3-4% on the Sioux Falls benchmark** (exact static bound), and today's
  router doesn't reach it there yet.
* Theory says selfish drivers always free-ride on the router's drivers. In the
  time-stepped simulation, following pays until most traffic follows the router,
  because the router also spaces cars out in time.
* Gains need drivers to accept routes that *look* slower. If they only follow
  routes that don't look slower, the router saves nothing.
* With day-to-day learning, compliance settles (about 0.7 at full penetration)
  instead of collapsing.

## Future Improvements

- **Real-World Network Testing:** Scale to larger, more complex road networks using actual city traffic data
- **Efficiency Quantification:** Measure performance gains on realistic traffic patterns and network topologies
- **Visualization Component:** Add interactive traffic flow visualization to better understand agent behavior and network dynamics
- **Multi-Objective Optimization:** Balance travel time with other metrics like travel distance

## Research Context

Developed as part of the AI/ML REU program at Princeton University (Summer 2025) within the Reinforcement Learning lab. This work explores practical applications of multi-agent reinforcement learning to transportation optimization problems.

## Usage

```bash
pip install -r requirements.txt

# Train the agent
python train_agent.py

# Original (herding) baseline
python traffic_baseline.py

# Corrected baselines and PPO evaluation in the training env
python -m experiments.eval_traffic_env --ppo ppo_traffic_checkpoint_4000.zip ppo_traffic_checkpoint_10000.zip

# New simulator: selfish vs marginal-cost routing, system and per-car metrics
python -m experiments.run_baselines --compliance 0.5

# Compliance study (see results/STEP2_RESULTS.md for every command)
python -m experiments.compliance sweep --network braess --seeds 5
python -m experiments.compliance sweep --network siouxfalls --seeds 3
python -m experiments.stackelberg_theory
python -m experiments.static_gap
python -m experiments.figures

# Tests
python -m pytest tests
```

## Dependencies

- `stable-baselines3`: PPO implementation
- `networkx`: Graph-based traffic network modeling
- `gymnasium`: RL environment framework
- `numpy`, `matplotlib`: Data processing and visualization
- Sioux Falls data comes from the [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) repository (academic research use only); it is downloaded into `data/` on first use and not committed
