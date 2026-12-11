# Role-specific sweep settings

The starting policy is the validation-selected team waypoint planner. A sidecar includes its original native source and supplies one settings vector per geographic role. Rover 2 covers the long strip. The other two rover settings correspond to the region with the nearer or farther center, measured from the public lander using Manhattan distance. Rover 0 takes the nearer rank on an exact tie. The original planner still computes every waypoint, route, radio return and motor command from each rover’s private state.

Four seeded cross-entropy searches adjust stripe spacing, sweep duration, return timing, goal radius, travel cost, waypoint lifetime and scan threshold. Each reward-ranked fit is matched to a shuffled-feedback fit with the same maps, initial parameters, perturbations, population and validation budget. Seven search blocks first adjust individual roles and then adjust them together. Each block evaluates 19 alternatives on 24 maps sampled from 192 original training maps. The hand-control bank contains the common policy and 36 prespecified geographic adjustments. These hand adjustments start from an already outcome-tuned common policy.

For each fit, the best three distinct alternatives advance on 96 reserved original training maps. The hand bank advances up to 12 alternatives on the same maps. The exact common policy enters every final family comparison. Each family selects one policy by mean terminal coverage of target cells and POIs across these 96 maps and the 48 old validation maps, weighting each map equally. Both subsets contribute to selection. The deployment experiment supplies the independent test.

| Selected controller | Target cells on all 144 selection maps | POIs on all 144 selection maps |
|---|---:|---:|
| Reward-trained role adjustments | 96.66% | 96.99% |
| Hand-specified role adjustments | 96.46% | 96.81% |
| Shuffled-feedback role adjustments | 96.43% | 96.75% |
| Frozen common planner | 96.32% | 96.53% |

The selected reward-ranked policy uses stripe spacings of 6, 7 and 6 cells for the nearer square, farther square and strip. Their sweep fractions are 0.88, 0.86 and 0.98. The common planner uses spacing 7 and a sweep fraction of 0.884 throughout. The selected hand rule changes only the strip’s spacing, to 6.

From the research directory, run `python -m lunar.ship_roles train --workers 6` and `python -m lunar.ship_roles verify`. Use `lunar.ship_roles.load_motor(name)` with `learned`, `sham`, `hand` or `common`. `selected.json` stores the three per-role settings vectors for each winner and both subsets’ means. The per-generation archives retain candidates, map identities, terminal outcomes and elite rankings. Tests check command-level equivalence with the original planner, isolation of changes to the intended rover on shared states, and independent-versus-batched playback.
