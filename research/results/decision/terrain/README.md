# Terrain stress test at 512 steps

The trained primitive policy retained most of its advantage over an action-frequency controller when only its movement choices were preserved. Its comparison with the strongest handwritten controller depended on terrain density.

## Results

The endpoint is the mean fraction of target cells delivered to the lander over 512 joint steps. Each entry shows a percentage. Intervals resample the 128 shared map IDs and ten paired training seeds. The deterministic adaptive controller has a map-only interval.

| Controller | 8% requested hazards | 25% requested hazards |
|---|---:|---:|
| Trained primitive MAPPO | 51.23 [49.95, 52.63] | 27.02 [25.46, 28.57] |
| Compressed action frequencies | 32.02 [30.86, 33.14] | 16.30 [15.42, 17.21] |
| Trained movement, compressed send probability | 49.98 [48.69, 51.24] | 24.44 [22.93, 26.00] |
| Trained send probability, compressed movement | 33.40 [32.24, 34.50] | 17.65 [16.75, 18.58] |
| Validation-selected adaptive frontier | 49.61 [48.49, 50.69] | 28.63 [27.57, 29.68] |

On sparse maps, trained MAPPO led the adaptive frontier by **1.62 percentage points** [0.22, 3.09], with nine of ten paired seed means positive. On dense maps, trained MAPPO trailed it by **1.61 points** [0.38, 2.83], with all ten seed means negative. Final coverage favored the adaptive frontier on both suites, 80.90% versus 78.56% on sparse maps and 53.05% versus 43.19% on dense maps. Neither completed a mission by the deadline.

Trained MAPPO exceeded its compressed control by 19.21 points [17.92, 20.54] on sparse maps and 10.72 [9.73, 11.75] on dense maps. Retaining trained movement outperformed retaining trained sending by 16.57 [15.25, 17.96] and 6.80 [5.84, 7.77] points, respectively. These are closed-loop policy substitutions. Their actions can lead the rovers into different states.

## Design and reproduction

The [protocol](protocol.json) froze both 64×64 suites, five controllers, all paired contrasts and the endpoint before stress-test deployment. The map generator used split entropies 86281 and 86283. Realized hazard fractions were 8.02% and 25.42% after preserving walkable connectivity. All 256 maps are distinct from the nominal decision suite and all older terrain pools. The mission, three-rover launch and radio rules follow the original study.

The ten trained actors use the original large-grid full-reward replication seeds, 101 through 1010 in steps of 101, trained at 15% requested hazards. Their compressed policies were fitted previously using original training maps. The adaptive frontier was selected previously on the 512-step validation task. Each suite uses one matched stream per map from seed 629931. The four learned or derived controllers each ran on every seed and map. The deterministic frontier ran once per map, yielding 10,496 episodes in total.

Run these commands from the `research` directory with the study environment active.

```text
python -m lunar.decision_terrain run --workers 3
python -m lunar.decision_terrain verify
```

The [terrain manifest](terrains.json) identifies every map. The [controller seal](controllers.json) binds the checkpoints, compressed tables and handwritten selection. The [paired contrasts](contrasts.csv) include all endpoints with crossed and seed-only intervals. The [seed contrasts](seed_contrasts.csv) provide paired effects with map-bootstrap intervals within each training seed. The [raw outcomes](episodes/) preserve each deployment. Verification checks file hashes, map alignment, budgets, ten single-lane replays and all 98 aggregate contrast estimates.
