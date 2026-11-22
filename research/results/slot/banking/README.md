# Learning when to return for a radio slot

All six reward-trained policies and all six randomized-search controls retained the same handwritten return rule. With the primary radio, that rule delivered **74.866% of target cells and 75.150% of POIs** on 384 new maps. The ordinary frontier delivered **74.875% and 75.149%**. The deployed learner and handwritten rule produced identical trajectories and terminal records on every map.

| Navigation rule | Target cells with hand radio | POIs with hand radio | Target cells with transferred radio | POIs with transferred radio |
|---|---:|---:|---:|---:|
| Original Q2048 frontier | 74.875% | 75.149% | 73.334% | 73.545% |
| Joint-validation hand rule b014, also all protected deployments | 74.866% | 75.150% | 73.957% | 74.146% |
| POI-validation tie winner b004 | 74.884% | 75.165% | 74.140% | 74.409% |
| Nonzero learned finalist, six-fit mean | 74.837% | 75.115% | 73.493% | 73.718% |
| Nonzero randomized finalist, six-fit mean | 74.779% | 75.083% | 73.642% | 73.875% |

**Primary study.** The shared option commits a rover with pending science to a privately known route back to data contact until its own map receives an acknowledgement. The original frontier handles its other moves. Among 193 hand rules on 48 original validation maps, b014 won joint delivery. Each independent fit ranked candidates by actual mission outcomes. Its matched sham used random training ranks, the same candidate and validation budgets, and the same fallback. A nonzero finalist had to match both hand delivery fractions on both a reserved 96-map subset of the original training pool and the original validation set. Every fit returned to b014 under that rule.

With the hand radio, b014 changed target delivery by −0.0091 percentage points versus ordinary frontier (99.167% interval −0.0198 to −0.0011) and POI delivery by +0.0013 points (−0.0089 to +0.0140). With the transferred one-bit radio, the same scripted behavior gained +0.623 points for targets (+0.055 to +1.408) and +0.601 for POIs (+0.026 to +1.392). This secondary comparison measures a change in scripted navigation under another scheduler.

**Diagnostic study.** After all twelve fits had selected the fallback, a separate seal fixed each fit's highest-scoring nonzero candidate among its original three finalists, using only old validation. Under the primary hand radio, these learned candidates averaged −0.028 points of target coverage and −0.035 points of POI coverage versus b014. Their differences from the nonzero sham finalists were +0.058 points (descriptive 95% interval −0.098 to +0.222) and +0.032 points (−0.107 to +0.162). The diagnostic results give no evidence that training improved the return timing.

Both studies use the same 384 disjoint 64×64 maps from seed 98301 and deterministic controllers. The primary protocol and fit seal were recorded in commit `b36eb0a`. The diagnostic seal was recorded separately in commit `3cf4d44` before its author inspected fresh outcomes. The two archives contain 11,520 primary/hand-sensitivity and 9,216 diagnostic deployment records. Repeated identical controllers contribute the same paired observation within a map. Uncertainty resamples terrain IDs and matched fit IDs. The primary intervals adjust for three control comparisons and two endpoints. Counts, fractions and fit-level effects are in `confirm/`. The nonzero sensitivity estimates are in `diagnostic/`.

Run the verification commands from the research directory.

```sh
python -m lunar.slot_banking verify
python -m lunar.slot_banking_learn verify --replay
python -m lunar.slot_banking_study verify
python -m lunar.slot_banking_diagnostic verify
```

Verification checks policy and terrain fingerprints, validation selection, reconstructed counts and fractions, radio quotas for primary trajectories, paired estimates and reruns two maps per deployed policy under an alternate random draw. This yields 60 primary and 48 diagnostic single-lane replays. The diagnostic's original seal included the checkout path of its source file. Verification resolves that label to the archived bytes of the [pre-test source](diagnostic/pretest_source.py) on every operating system.
