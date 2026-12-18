# Roadmap: from Braess toy to city-scale centralized routing

## Step 1: Correct the baselines (done)
- [x] Preserve the original work on the `original-research` branch
- [x] Find that the original selfish baseline herds (all cars pick one path) and replace it
- [x] Add a non-RL system-optimal baseline: marginal-cost routing
- [x] Add per-car results, system *and* individual metrics, and paired counterfactuals (`routing/`)
- [x] Evaluate the PPO checkpoints against these baselines in their own env (`experiments/eval_traffic_env.py`)
- [x] Separate "current loads" from "planned loads" information (the preemptive view)

## Step 2: Compliance study (done, see `results/STEP2_RESULTS.md`)
- [x] Penetration p (who uses the router) and compliance c (who follows it), as separate parameters
- [x] Router knows only its own users' recommended routes, and assumes they comply
- [x] Cost-based compliance (follow if at most X% slower), judged on a nav app's or the router's ETAs
- [x] Day-to-day compliance dynamics
- [x] Static Stackelberg theory on Braess; exact upper bound (UE vs SO) on Sioux Falls
- [x] Sioux Falls network (downloaded on first use, not committed)
- Finding: no threshold; savings ~ share following x network ceiling (Braess ~25%, Sioux Falls 3-4%).
  The current router doesn't reach Sioux Falls' ceiling.

## Step 2b: Time-aware planned loads (next)
- Predict *when* each planned car is on each link; route on predicted load at the time you'd arrive
- Check the router reaches Sioux Falls' 3.7% ceiling, then rerun the Sioux Falls compliance sweep
- Logit (probabilistic) compliance; a router that learns who complies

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
