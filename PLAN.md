# Roadmap: from Braess toy to city-scale centralized routing

## Step 1: Correct the baselines (done)
- [x] Preserve the original work on the `original-research` branch
- [x] Find that the original selfish baseline herds (all cars pick one path) and replace it
- [x] Add a non-RL system-optimal baseline: marginal-cost routing
- [x] Add per-car results, system *and* individual metrics, and paired counterfactuals (`routing/`)
- [x] Evaluate the PPO checkpoints against these baselines in their own env (`experiments/eval_traffic_env.py`)
- [x] Separate "current loads" from "planned loads" information (the preemptive view)

## Step 2: Compliance study (next)
- Two parameters: **penetration** p (share of drivers using the router) and **compliance** c (share of users who follow it)
- Sweep p x c on Braess, then Sioux Falls (standard benchmark with public demand data)
- The router only knows its *own* users' planned routes (right now planned loads count every car)
- Router assumes full compliance but some users defect (a mis-specified model)
- Compliance that depends on cost (follow if the suggested route is at most X% slower, or a logit model)
- Key questions: below what p is there no system gain? At what p do compliers do worse than defectors (free riding)?
- Check results against Stackelberg routing theory (Roughgarden)

## Step 3: Fairness-aware objective
- Constrained RL (Lagrangian penalty) or constrained system-optimal routing that caps the worst car's ratio to its selfish time
- Report the trade-off between system mean and worst-case individual cost

## Step 4: Realistic simulation
- SUMO (via libsumo) or CityFlow; calibrated city scenarios (LuST, MoST, TAPASCologne) or MATSim (Berlin)
- Demand from US Census LEHD/LODES and taxi trip records; validate with speed sensor data (PeMS / METR-LA)
- A single shared GNN policy instead of a fixed per-car action vector
- Planned loads that also track *when* cars reach each edge, as a strong non-RL router

## Step 5: Deployment architecture
- Route-request API, routing engine with live edge weights (customizable contraction hierarchies / OSRM / Valhalla), streaming traffic-state estimation, periodic re-routing with limits on route changes
