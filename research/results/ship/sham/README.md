# What happens when training ranks carry no science information?

Three control searches used the same initial structured sweep, motor code, perturbation seeds, terrain IDs, number of proposals, distribution updates and validation budget as the three outcome-trained searches. The first generation's candidates and measured returns matched their true-feedback siblings for every seed. All controls ran the full mission evaluations and logged actual deliveries. Independent random permutations determined the top four training candidates in each generation and the selected finalist on the 48-map training reserve. The final choice among the three finalists used real returns on the 48 original validation maps.

| Seed | True training ranks, joint validation score | Random training ranks, joint validation score | True minus random, distinct cells | True minus random, distinct POIs |
|---:|---:|---:|---:|---:|
| 17 | 96.55% | 95.55% | +34.81 | +2.06 |
| 43 | 96.32% | 95.63% | +17.25 | +1.83 |
| 71 | 96.03% | 95.80% | +15.81 | +0.02 |

The selected true-feedback policy (seed 17) delivered 3,351.79 cells and 198.12 POIs. The selected control (seed 71) delivered 3,326.25 cells and 196.54 POIs. These validation results retain the benefit of the engineered routing algorithm, its earlier grid search for the common starting configuration and genuine validation selection in both arms. A held-out comparison addresses whether the training-rank advantage generalizes. [Matched validation](validation_matched.csv) · [Frozen selection](selection.json)

Reproduce with `python -m lunar.ship_sham --workers 3` from the research directory. The deployed control is `lunar.ship_sham.load_motor()`; supply a seed to load any of the three finalists.
