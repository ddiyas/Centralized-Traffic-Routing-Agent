# Step 2: Penetration, compliance, and who benefits

**Question:** how much does a central router help when only some drivers use it
(penetration **p**) and only some users follow it (compliance **c**), and does
following it pay off for the individual driver?

**Setup:** the router is the non-RL marginal-cost router on planned loads. Drivers
who don't use it, or don't follow it, route selfishly on current loads, like a
normal nav app. Every run is compared car by car with the same trips under no
router (p = 0). Regenerate everything with the commands at the end.

## Headline findings

1. **There is no penetration threshold, but the ceiling depends heavily on the
   network.** In theory and in simulation, savings grow smoothly with the share
   of drivers following the router. On the Braess toy network the ceiling is
   about 24–27%. On Sioux Falls (a standard, more realistic benchmark) the most
   *any* central router could save is **3–4%** at moderate demand, and close to
   **0%** under heavy congestion (static model, solved exactly).
2. **Today's router gains nothing measurable on Sioux Falls** (−0.1% ± 0.6%
   across 144 runs). Its "planned loads" count every car that will *eventually*
   use a link, regardless of *when*, which is too crude for trips of about 50
   steps. Fixing that is the next step.
3. **Theory says router users always lose out to selfish drivers.** In the
   static Stackelberg model, selfish drivers are faster than the router's
   drivers at every share α between 0 and 1 (α = 0.5: 6.1 vs 7.0). The router's
   drivers still beat having no router (7.9) once α ≥ 0.25.
4. **In the time-stepped simulation, following pays until compliance is high.**
   Compliers were 1.5–2.5 steps faster than defectors over most of the grid.
   The router spaces cars out in time, sending them to a shared bottleneck after
   it has cleared, which a static model can't capture. Free-riding (defectors
   faster) appears only when the router controls most traffic (e.g. p ≥ 0.7,
   c = 0.75). Making defectors perfectly informed changed almost nothing.
5. **Gains require drivers to accept routes that look slower.** If users only
   follow a recommendation that doesn't look slower, the router gains **0%**,
   even though 67–83% of recommendations are "followed" (those match what the
   driver would pick anyway). Accepting routes that look 20% slower gives
   7.4–10%. The full 26.7% needs drivers who trust the router's own travel-time
   estimates (ETAs) and accept routes that look up to 2× slower.
6. **Compliance doesn't collapse when drivers learn from experience.** In a
   day-to-day model (compliance rises when compliers were faster the day
   before), compliance at full penetration settles around **0.7**, where
   compliers and defectors are equally fast, and keeps a 21% gain. At p = 0.5 it
   rises to the 0.98 cap.

## Figures

| | |
|---|---|
| ![](figures/sweep_braess.png) | ![](figures/stackelberg_theory.png) |
| ![](figures/tolerance_braess.png) | ![](figures/dynamics_braess.png) |
| ![](figures/static_gap_siouxfalls.png) | ![](figures/sweep_siouxfalls.png) |

## Braess sweep (5 seeds): saving vs no router (%)

Router knows every car's plan (`oracle`) / only its own users' recommended routes (`users`):

| p | c=0.25 | c=0.5 | c=0.75 | c=1 |
|---|---|---|---|---|
| 0.2 | 0.4 / 0.2 | 1.0 / 1.4 | 1.8 / 2.4 | 2.9 / 3.7 |
| 0.5 | 1.3 / 1.6 | 12.1 / 4.3 | 13.1 / 6.9 | 19.8 / 9.8 |
| 0.8 | 2.8 / 3.5 | 13.5 / 15.2 | 19.6 / 11.8 | 20.0 / 21.3 |
| 1.0 | 12.3 / 5.1 | 20.0 / 15.4 | 19.9 / 21.3 | 26.7 / 26.7 |

The oracle curves move in jumps, because all 400 Braess cars leave at once and
each tips a whole block of cars onto another route. Knowing only its users'
plans mostly costs the router savings at mid penetration (p = 0.5, c = 1:
9.8% vs 19.8%).

## Caveats

* **Braess is coarse.** Trips last 5–9 steps, so rounding to whole steps is
  12–20% of a trip. Read Braess numbers qualitatively. The day-to-day runs often
  have compliers and defectors exactly tied, which is why the run starting at
  0.95 never moves.
* **Sioux Falls dynamics:** 2% of trips (about 7,200 cars), 3 seeds, departures
  spread over 60 steps. Plain BPR applied to the number of cars on a link
  gridlocked permanently, so links now discharge like a queue once past peak
  throughput (`BPREdge.queue`).
* Defectors are a fixed type under `FixedCompliance`. Under
  `ToleranceCompliance` each user decides at every node.
* The router's `users` knowledge assumes everyone it advises complies. A router
  that learned who complies would sit between `users` and `oracle`.

## What this means for the plan

* For **(c)**, there's no point where the router suddenly stops helping. The
  saving is roughly (share following the router) × (network's ceiling), and on
  realistic networks the ceiling is a few percent. With 30% of drivers
  following on a Sioux-Falls-like city, expect around 1%: hard to detect, and
  smaller than the effect of getting drivers to accept routes that look slower.
* For **(d)**, both are now measured. In the dynamic setting, system-wide and
  individual gains point the same way until compliance is high. Then
  individuals start doing better by defecting, which is where the fairness work
  (step 3) matters.
* **Next:** make planned loads time-aware (predict *when* each car reaches each
  link) and check whether the router then gets close to Sioux Falls' 3.7%
  ceiling. Until it does, compliance results on realistic networks are
  measuring noise.

## Reproduce

```bash
python -m experiments.stackelberg_theory                       # theory
python -m experiments.static_gap                               # Sioux Falls ceiling
python -m experiments.compliance sweep --network braess --seeds 5
python -m experiments.compliance sweep --network braess --seeds 5 --selfish-view planned
python -m experiments.compliance sweep --network siouxfalls --seeds 3
python -m experiments.compliance sweep --network siouxfalls --seeds 3 --selfish-view planned
python -m experiments.compliance tolerance --network braess --seeds 5
python -m experiments.compliance dynamics --network braess --p 1.0 --c0 0.95 0.5 0.1
python -m experiments.compliance dynamics --network braess --p 0.5 --c0 0.95 0.5 0.1
python -m experiments.figures
```
