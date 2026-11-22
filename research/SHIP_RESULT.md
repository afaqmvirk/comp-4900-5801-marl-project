# Three rovers, one shared radio

This is the first territorial release. The [shipped field team](FIELD_RESULT.md) adds obstacle-adaptive navigation and a second independent confirmation.

On **768 unseen nominal lunar maps**, three rovers delivered **96.32% of surveyable terrain and 96.35% of high-value discoveries** by tick 512. The strongest previous team averaged 76.22% and 76.00%. The release delivered more of both on every map, comparing its outcome with the previous team’s two action draws averaged within each map.

| Before deadline | Release | Previous best | Additional receipts per mission, paired 97.5% interval |
|---|---:|---:|---:|
| Distinct terrain cells | 3,346.4 | 2,648.1 | +698.3 [677.1, 719.6] |
| Distinct discoveries | 197.5 | 155.8 | +41.7 [40.2, 43.2] |
| Missions delivering at least 90% of both | 96.35% | 3.32% | |

[Offline mission replay](results/ship/demo/mission.html) · [Animated replay](results/ship/demo/mission.gif) · [Run new maps](README.md#run-the-shipping-mission)

![Delivered terrain and discoveries on the first predetermined nominal mission](results/ship/demo/overview.png)

## What the team learned

The three rovers take different territories from a common landing site, sweep them systematically, navigate around hazards they have personally observed, and budget time to regain radio contact. The geographic division is hand-designed. Mission outcomes train the spacing and duration of sweeps, return timing, and other route settings for each geographic role. Only the lander’s unique receipts count. The teams share the same local sensors, send budget and deadline.

The strongest newly engineered hand team reached 95.46% terrain and 95.53% discoveries on the same nominal maps. Training and the selected radio added **30.0 cells** [23.0, 36.4] and **1.69 discoveries** [1.13, 2.24] per mission above that competitor. Randomizing the feedback during the initial route search cost 16.4 cells and 0.76 discoveries with the same radio. Randomizing it in the subsequent role-specific search cost another 8.9 cells [1.8, 16.7] and 0.69 discoveries [0.27, 1.15] in a separate matched comparison. These are comparisons of selected controllers on independent maps. [Matched controls](results/ship/confirmation/controls.csv)

The scout protocol learned in the earlier one-bit task transferred poorly. On the release navigator it delivered 21.1 fewer cells and 1.14 fewer discoveries per mission than the best hand radio selected on development maps. A radio tuned for the mapping mission matched the hand radio within uncertainty. The navigation policy accounts for the demonstrated learning gains. [Radio and route controls](results/ship/confirmation/controls.csv)

## Hazard-density checks

| Terrain | Maps | Release terrain / discoveries | Previous best | Geographic hand team |
|---|---:|---:|---:|---:|
| Sparse, 8% hazards | 128 | 98.82% / 98.78% | 89.54% / 89.94% | 98.21% / 98.25% |
| Nominal, 15% hazards | 768 | 96.32% / 96.35% | 76.22% / 76.00% | 95.46% / 95.53% |
| Dense, 25% hazards | 128 | 83.72% / 84.20% | 61.07% / 61.17% | 85.89% / 85.81% |

The team beat its historical comparator at all three obstacle densities. The geographic hand team had the stronger result in dense terrain. [Suite means](results/ship/confirmation/means.csv) · [Paired intervals](results/ship/confirmation/effects.csv)

## Reproduce the comparison

The development competition tested 254 fixed combinations plus landing-site selectors, using 192 development maps. It chose the role-specific navigator and the mapping-tuned radio. The historical winner combined the seed-202 frontier mixer and hand rule h063. The separate historical choice maximizing development discoveries used seed 404 with the same radio. Against that choice the release gained 723.1 cells and 43.0 discoveries on nominal test maps. All 1,024 test terrains were distinct from historical and development pools. Intervals resample paired maps after averaging stochastic draws and use 97.5% marginal confidence for simultaneous 95% coverage of the two primary endpoints. [Protocol](SHIP_PROTOCOL.md) · [Development standings](results/ship/selection/release_ranking.csv) · [Locked inputs](results/ship/confirmation/seal.json)

Run from the research directory after setup.

```console
python -m lunar.ship_select race --workers 6
python -m lunar.ship_select select
python -m lunar.ship_confirm seal
python -m lunar.ship_confirm run --workers 6
python -m lunar.ship_confirm verify
python -m lunar.mission --verify-demo
python -m results.ship.independent.check
```

The archive includes all mission rows and four additional replays reconstructed independently tick by tick. To recompute the tabulated results from those rows use `python -m lunar.ship_confirm analyze`. To rerun every confirmation simulation from scratch, use an isolated checkout with the frozen inputs and an empty `results/ship/confirmation/episodes` directory. [Independent audit](results/ship/independent/README.md)
