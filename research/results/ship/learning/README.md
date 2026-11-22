# Private next-best-view navigation

The rover searches known, passable cells for a place and heading from which its four-cell sensor cone can reveal unknown terrain. A cheap visibility count shortlists six candidate poses. The router then traces each sight line through the rover's own mapped obstacles, scores expected new observations against route length and turns, and follows the chosen route for a bounded number of ticks. An overridden command can be issued again after a radio slot. A collision invalidates its route. A learned weight can reward movement away from the last privately observed peer positions. The frontier controller takes over near the deadline.

All controllers run three rovers on 64×64 maps for 512 ticks, with the frozen h252 radio rule and the same full simulator. They operate on each rover's own map, pose, remembered peer positions, public lander location and clock. Other rovers' onboard maps, unobserved terrain and the lander receipt ledger are excluded from motor decisions. Mission-level learning uses the average of final fractions of unique target cells and points of interest received at the lander.

The hand control uses the identical router with one of 82 fixed weight templates. Four reward-ranked cross-entropy searches and four matched sham searches start from the top four templates on a 64-map original-training screen. They use identical perturbations, terrain samples and simulation budgets. Sham elites are selected by an independent random permutation. Every search runs nine generations of 18 candidates on 36 training maps per generation. Time-dependent candidates can gradually adjust exploration weights between 32% and 75% of the mission.

The top fixed templates and the three pairs of learned and sham training checkpoints per fit advance to 192 original training-pool maps reserved in advance. The highest mean terminal score on those maps fixes a single deployment within each family. The original 48 validation maps are subsequently evaluated for the frozen deployments. The historical Q2048 frontier and the plain next-best-view template give architecture controls alongside the stronger screened hand comparator. Only the parent confirmation experiment evaluates fresh terrain.

| Frozen navigator | Targets received on original validation | POIs received on original validation |
|---|---:|---:|
| Reward-trained router | 93.85% | 92.87% |
| Matched shuffled-feedback router | 92.89% | 92.85% |
| Best fixed template for the same router | 93.41% | 93.89% |
| Plain next-best-view rule | 90.38% | 91.13% |
| Original Q2048 frontier | 73.71% | 74.73% |

The trained router improved target coverage by 20.14 percentage points and POI coverage by 18.14 points over the original frontier on these 48 maps. The best fixed template accounted for most of that improvement. Against this stronger baseline, the learned deployment increased target coverage by 0.44 points and decreased POI coverage by 1.03 points. On the 192 maps used to choose deployments, the learned router reached 94.26% and 94.13% against the fixed template's 92.87% and 92.84%. This last comparison includes model selection.

From the research directory run `python -m lunar.ship_learning train --workers 6`, `python -m lunar.ship_learning evidence` and `python -m lunar.ship_learning verify`. Load a motor with `from lunar.ship_learning import load_motor`, then call `load_motor("learned")`, `load_motor("sham")`, `load_motor("hand")` or `load_motor("view")`. The returned object implements `motor(env, local, mask, u)` for the shared-slot mission. `protocol.json` records the terrain split and every fixed template. Generation archives preserve physical outcomes, map IDs, parameter vectors, elite order and the updated search distribution.
