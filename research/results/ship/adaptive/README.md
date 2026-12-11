# Density-adaptive navigation

The selected navigator retains the released role planner until an individual rover's sensor history supports switching to a dense-terrain specialist. The model uses the existing three rovers, the 512-step clock and the frozen residual one-bit radio. All results here come from newly generated development terrain.

## How a rover decides

Every eight ticks a rover counts distinct personally observed cells outside the public launch patch, and how many of those cells contain obstacles. Incoming maps and radio messages cannot change either count. For the selected gate, let `n` denote observed cells. The rover needs at least 128 cells and an observed obstacle fraction of at least `0.120 + 0.015 × max(0, 1100 − n) / 700` on three successive samples. It then uses the specialist for the remainder of its mission. Obstacles obscure cells behind them, so the observed fraction is lower than a terrain's hazard fraction. Rovers can switch at different times.

The specialist retains the same public three-region assignment and private routing state. Its three role-specific parameter vectors control waypoint exploration and final return. The return cost counts turns and forward steps on a known route to a previously observed lander-contact tile. The controller also adjusts its reserve using its local map and acknowledgments. The actual lander score, team map coverage and requested terrain density are unavailable to the deployed navigator.

## Fit and selection

Four paired optimizer runs started from the independent fixed hand policy h148. Each fit used six generations of 15 candidates on 20 shared fresh dense development terrains per generation. One optimizer updated its distribution using the measured mean of terminal delivered area and POI fractions. Its control used uniform random ranks. Both used the same proposals initially, paired perturbations, shared terrain samples, the same number of real missions and the same subsequent validation budget. Both benefited from the h148 prior and ordinary validation selection.

The gate operating points were calibrated on original-controller trajectories using private counts from 256 nominal, 96 sparse and 96 dense development terrains. Each of five specificity levels advanced, along with an always-on specialist. The optimizer used dense development IDs 0–143, followed by candidate screening on IDs 144–191. Using the same 96 dense and 128 nominal selection terrains, the selector maximized dense objective subject to nominal coverage and nominal POI delivery each remaining within 0.25 percentage points of the released role planner. The learned family won, using the final updated search mean from restart 823 and the most permissive calibrated gate. That candidate scored 87.71% on the dense selection suite, versus 87.11% for the strongest eligible hand choice and 86.77% for the strongest eligible shuffled-feedback choice.

## Separate development audit

The table reports the mean of the two terminal lander delivery fractions, in percent. Each terrain contributed one paired mission per controller. The audit used 96 dense, 128 nominal and 48 sparse maps excluded from candidate and gate selection.

| Controller | Dense, 25% | Nominal, 15% | Sparse, 8% |
| --- | ---: | ---: | ---: |
| Released role planner | 83.00 | 96.56 | 98.59 |
| Gated fixed hand specialist | 86.57 | 96.57 | 98.59 |
| Gated shuffled-feedback specialist | 86.86 | 96.57 | 98.59 |
| **Gated learned specialist, selected** | **87.03** | **96.57** | **98.59** |
| Always-on independent hand h148 | 88.50 | 96.02 | 98.52 |
| Always-on selected learned specialist | 89.23 | 95.99 | 98.69 |

On dense terrain, the selected controller delivered 124.82 additional cells and 8.16 additional POIs per mission relative to the released planner. Paired 95% map-bootstrap intervals were [57.57, 205.90] and [3.25, 13.97]. Against the gated hand specialist it gained 17.27 cells [5.58, 29.73] and 0.72 POIs [−0.33, 1.84]. The comparison with shuffled feedback was less conclusive at 4.75 cells [−7.53, 16.25] and 0.38 POIs [−0.70, 1.56].

Static h148 delivered 43.72 more cells and 3.09 more POIs than the selected adaptive controller on dense terrain. The *always-on* learned specialist delivered 16.96 more cells [5.00, 28.98] and 1.85 more POIs [0.88, 2.88] than static h148 there. Applying that learned specialist from launch reduced nominal performance relative to the released planner. These are comparisons among fixed selected policies across terrains. The intervals do not estimate uncertainty from training a new specialist.

Of 288 rovers in dense audit terrain, 274 switched, at median tick 152. On nominal terrain 24 of 384 switched; the selected controller averaged 0.91 additional delivered cells and 0.02 additional POIs versus the released planner. No rover switched in the sparse audit, and every selected-controller endpoint equaled the release.

## Deployment and reproduction

Run commands from `research` with the project's Python environment and a C++17 compiler. The public API is `lunar.ship_adaptive.load_motor(name)`. Names are `selected`, `learned`, `hand`, `sham`, `fixed_dense`, `original` and `h148`. Pass the returned motor and `lunar.ship_mission.load_radio("residual")` to `lunar.ship_mission.missions`.

```sh
python -m lunar.ship_adaptive prepare
python -m lunar.ship_adaptive calibrate --workers 5
python -m lunar.ship_adaptive run --workers 6
python -m lunar.ship_adaptive verify
python -m pytest -q tests/test_ship_adaptive.py
```

The pipeline resumes existing archives. For a fresh reproduction use a separate checkout with an empty `results/ship/adaptive` directory. The terrain archives use key `maps`. The manifest records every map identity. The protocol, gate calibration traces, candidate scores and optimizer ranks, finalist missions, full selection records, and per-map audit endpoints and switch times are included. The verifier checks file fingerprints, all 48 update rankings and an independent 30-row deployment replay. Four tests cover physical command identity for the released controller and h148, private gating, episode resets and stability across batch sizes. These checks passed on Windows and Linux.
