# Does the trained motor contribute inside the fixed gate?

Replacing the historical matched-frequency motor proposals with their original trained parents added **108.7 distinct target cells and 6.71 distinct POIs per mission**. All six parent pairs improved on both endpoints. The hand radio, frontier planner, mixing rule, mission clock, map and action uniforms were paired in every comparison.

| Navigator with frozen hand radio | Targets delivered | POIs delivered |
|---|---:|---:|
| Fixed gate with trained motor | 75.05% | 75.13% |
| Identical gate with frequency-matched motor | 71.92% | 71.86% |
| Pure frontier | 73.39% | 74.23% |

The primary gains were **3.13 percentage points** of target coverage (97.5% interval 1.80 to 4.46) and **3.27 points** of POI coverage (1.60 to 4.94). The paired estimates averaged two action draws within each parent and terrain before resampling both axes. Comparing the fixed gate with trained motors directly to pure frontier gave +1.66 points for targets (−0.26 to +3.60) and +0.90 for POIs (−1.24 to +3.08).

The original validation selected 64 ticks of parent navigation followed by frontier for four parents. The remaining two use constant mixtures of 60% and 85% frontier respectively. The frequency control preserves the historical parent's action rates conditional on mission phase, direct link, available radio and last forward failure. The finer-grained trained motor decisions can change subsequent position, observations and packet opportunities, so this is a closed-loop navigation ablation.

This supplemental study used 192 fresh nominal 64×64 terrains, split 98131, with two new draws, 743291 and 743321. The protocol and model hashes were frozen before the experiment's author inspected any held-out outcomes. The reference frontier is deterministic and shared by all seeds, so it ran once on each map. In total the archive contains 4,800 mission rows. Fifty single-lane mission replays reproduced every archived terminal field. A second implementation of the original gated actor also matched the fixed-bank validation records on 12 maps per parent.

From the research directory, run `python -m lunar.slot_component run --workers 3` to execute missing runs or `python -m lunar.slot_component verify` to verify the archive and replay trajectories. `means.csv`, `contrasts.csv` and `parents.csv` give all arm means and contrasts in the original count/fraction units. `terrain.json` and `protocol.json` seal the terrain, gates, frequency tables, parent checkpoints and code.
