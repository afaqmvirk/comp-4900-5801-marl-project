# The rover team to ship

On 768 previously unseen standard terrains, the released team returned **96.45% of unique terrain and 96.54% of high-value discoveries** before the 512-step deadline. It outperformed the strongest historical frontier team on both measures on **every map**. That team averaged 76.47% and 77.01%. The difference was **694 cells and 40 discoveries per mission** under identical movement, sensing and radio limits.

**98.0% of released-team missions delivered at least 90% of both terrain and discoveries**, compared with 4.8% of historical-team missions. On another 256 dense maps, adapting to local obstacles recovered **141 cells and 8.6 discoveries** per mission beyond the preceding territorial release. [Run a mission](README.md#run-the-shipping-mission) · [Watch the first field replay](results/ship/field/demo/mission.gif)

| Terrain | Fresh maps | Released team, terrain / discoveries | Prior territorial team | Historical frontier team | Best engineered hand team selected for this density |
|---|---:|---:|---:|---:|---:|
| Standard, 15% hazards | 768 | **96.45% / 96.54%** | 96.36% / 96.41% | 76.47% / 77.01% | 96.16% / 96.12% |
| Dense, 25% hazards | 256 | **87.29% / 86.85%** | 82.67% / 82.67% | 61.91% / 61.66% | 87.50% / 86.96% |
| Sparse, 8% hazards | 128 | **98.73% / 98.73%** | 98.74% / 98.73% | 89.96% / 90.61% | 98.61% / 98.63% |

The historical team combines the strongest overall frontier mixer from the earlier experiments with its selected hand radio. The engineered comparator emerged from a 159-candidate route screen and a comparison of multiple hand radios. Its winning route estimates the cost of returning to a known contact point. All 1,152 field-test maps were withheld throughout model selection. [Full means and counts](results/ship/field/means.csv) · [Paired uncertainty intervals](results/ship/field/effects.csv)

## What changed on the rover

Three rovers take separate territories at launch. Mission outcomes teach them role-specific sweep spacing, sweep duration and return timing. At tick 96 each rover estimates the obstacle fraction of the terrain on its own map. Enough evidence of obstacles triggers a route specialized for difficult ground. That route accounts for turns and steps to reach a previously observed radio contact. A hand-written rule uses the available request bit and packet history to allocate uploads. Duplicate receipts add zero to the score.

**What learning bought.** On standard maps the team beat the hand route and hand radio selected for that density by **10.0 cells** [4.1, 16.9] and **0.86 discoveries** [0.36, 1.40] on average. In the preceding study, randomizing the training feedback while keeping the search budget, routes and radio matched reduced both terrain and discovery delivery. That experiment establishes that the ordinary route planner benefited from genuine outcomes. [Matched randomized-training controls](SHIP_RESULT.md#what-the-team-learned)

**What the harder test established.** The adaptive team preserved both standard endpoints within the registered 0.25-percentage-point margin and improved both dense endpoints. On dense maps it performed similarly to the strongest engineered hand team. Replacing the learned dense specialist with a matched shuffled-feedback specialist under the same switch changed terrain and discovery delivery by −0.6 cells [−18.7, 13.4] and −0.20 discoveries [−1.57, 0.97], expressed as released minus shuffled. The experiment establishes the value of deploying the adaptive team. The extra effect of dense-specialist training remains uncertain. [Deployment and control differences](results/ship/field/effects.csv)

**What happened to the original learned radio.** On identical released navigation, transferring the earlier one-bit protocol delivered 6.6 fewer cells and 0.46 fewer discoveries per standard mission than the mixed-suite-selected hand radio. On dense terrain it delivered 59.7 fewer cells and 4.55 fewer discoveries. The hand packet-history radio won release selection. [Radio and route comparisons](results/ship/field/effects.csv)

## Verification

The initial territorial team was frozen and tested on 1,024 terrains. Dense obstacles exposed a weakness. A second independent study used fresh development pools for specialist training and deployment selection. It raced 84 combinations and used an additional 768 ordinary development terrains to guard against a nominal performance regression. Both the deployment and the promotion rule were frozen before the field test. Twenty thousand paired bootstrap samples resample maps after averaging stochastic draws within maps. Reported endpoint intervals are 97.5% each for a two-endpoint comparison. [Field protocol](FIELD_PROTOCOL.md) · [Candidate standings](results/ship/field/standings.csv) · [Frozen inputs](results/ship/field/seal.json) · [Release decision](results/ship/field/decision.json)

From the research directory, verify the archived experiments and regenerate the first fixed replay.

```console
python -m lunar.ship_confirm verify
python -m lunar.field_trial verify
python -m lunar.adaptive_mission --verify-demo
python -m results.ship.field.independent.check
```

For a from-scratch field confirmation, start an isolated checkout with the frozen roster and an empty `results/ship/field/episodes/` directory. Run `python -m lunar.field_trial run --workers 8`, then `python -m lunar.field_receipts`. The latter serializes integral transmission counts consistently (the simulator writes e.g. `36.0`) and invokes the frozen analysis. The archive retains hashes for both representations. Four additional physical replays independently reconstruct every lander receipt, private route choice and radio decision. [Independent verification](results/ship/field/independent/README.md)
