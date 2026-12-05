# What the proposal and the feedback asked for, and where it was answered

This maps each part of the proposal (`proposal.tex`) and of the instructor's feedback to the experiment that
answers it. Contrast IDs and numbers are from [PROPOSAL_STUDY_RESULT.md](PROPOSAL_STUDY_RESULT.md); area is
delivered-coverage area in percentage points.

## Method

| Proposal | What was run | Status |
|---|---|---|
| MAPPO, shared actor, centralized critic used only in training | Every learned arm. The critic reads 46 privileged summary features rather than the full maps. | Done |
| Actor: a small CNN on an egocentric crop plus a coarse whole-map view, with agent ID and link bits; the baseline uses the same network | `F-cnn` uses a 17×17 crop, a 16×16 whole-map summary and link bits, with no agent ID (feedback). All other arms, including the main comparison, use an MLP on 96 pooled internal-map features. Every learned actor also gets one-hot suggestions from three frontier planners, which is an addition. | **Partly:** the research question was answered with the MLP actor. Only the method itself was trained with the CNN. |
| Team reward with POI, early-reporting and completion bonuses | Each delivered cell is worth 1 + 0.05(1 − t/T), each POI +5, and completion earns 0.1 × the number of target cells | Done |
| Difference reward D_i = G(z) − G(z₋ᵢ), blended r_i = (1 − w)r + w·D_i, with w ∈ {0.5, 0.75, 1} tuned on validation maps | Deletion credit as specified, with w = 0.75 throughout | **Partly:** w was not tuned |
| Shaping F = γΦ(s′) − Φ(s), Φ = 0 at termination | Φ = 0.25 × (target cells the rover knows that the lander does not have, + 5 per such POI): the form the feedback suggested. γ = 0.99 equals the simulator's shaping discount. | Done, changed per feedback |
| One send action per recipient | A single broadcast send | Changed per feedback |
| Recurrent memory only if the map input proves insufficient | Tested as a component: `S-gru` | Done |

## Evaluation plan

| Proposal | Where | Result |
|---|---|---|
| Full-size comparison: the method against the flat-reward baseline | M2 | Contradicted: −2.38 area |
| Same, against the shared team reward (the feedback's main baseline) | M1 | Contradicted: −2.05 area |
| Lander-only communication | M4 | Held: +2.24 area |
| Handwritten relay strategy, Q tuned on validation maps (Q = 48) | M3; S7 on 32×32 | Held: +15.9 area; on 32×32, +8.0 area and +9.5 completion |
| Same step budget, at least 5 seeds, same held-out maps, 95% bootstrap intervals | 8,388,608 steps; 5 seeds; 256 or 128 test maps per setting; crossed bootstrap over maps and seeds | Done |
| Generalization to grid size, hazard density, and 2, 4 and 5 rovers (trained with 3) | G-* | Done |
| "It completes held-out maps faster than the baseline and the relay strategy" | S1, S2, S7 (steps on 32×32) | Contradicted against shared (+30.5 ticks); not shown against flat or the relay strategy |
| Learning curves rise steadily and agree across seeds | Section 7 | Shown descriptively |
| Behaviour: heatmaps, relay events, send timing | Relay cells (M4-relay) and useful-send fraction | **Partly:** no heatmaps |
| Blanking messages slows the team | L-*, both meanings of "blanking" | Held: −1.6 to −2.8 area with received maps hidden, −5.7 to −6.6 with relays off |
| Predicted baseline weakness: slower completion and a lower completion rate | S1, S2 | Contradicted against shared; not shown against flat |
| Predicted baseline weakness: higher overlap | M1/M2-overlap, S9 | Contradicted against shared (borderline) and in S9; not shown against flat |
| Predicted baseline weakness: lower useful-send fraction | M1/M2-useful | Not shown |
| Predicted baseline weakness: wider spread across seeds | Section 6, seed SD | Descriptive: 0.54 and 0.37 for the baselines against 0.36 for the method |
| Predicted baseline weakness: faster degradation as rovers are added | G-team*-shared, descriptively | No contrast tests the trend. It runs the other way: the method's gap to shared grows from −0.26 with 2 rovers to −3.25 with 5 |
| If the baseline matches the method, repeat the comparison on larger maps or teams | — | **Not run** |
| Ablations: IPPO, w = 0, no shaping, local view plus memory, no agent ID, free automatic sending | S4, `S-shaping` and S9, `S-difference`, S6, none (no arm uses an agent ID), S5 | Done |
| All four on/off combinations of difference rewards and shaping | Factorial, section 3 | Difference credit: −4.5 completion, +29 ticks, +3.9 overlap. Shaping: no detectable effect. |
| QMIX or VDN ("may also explore") | — | Not run (optional) |

## Feedback

| Feedback | Response |
|---|---|
| Define G, z, γ, the scale of Φ and how F combines with r_i, the crop, the coarse view, the step budget and the number of validation maps | Defined above; F is added to the blended reward; 8,388,608 steps; 48 validation maps at each size |
| Completion is rarely seen at 64×64: use area as the primary metric, or a smaller grid | Both: area at 64×64, completion on 32×32 |
| Hazard cells should not be targets | Excluded from the target set |
| Pre-generate training maps; keep held-out maps separate | 1,024 training and 48 validation maps per size; test maps derived from the frozen commit and a public random beacon, disjoint by hash |
| Use a Φ that drops only when cells are delivered | Done |
| Optional per-step penalty | Not run; area is the primary metric |
| Broadcast send instead of choosing a recipient | Done |
| Use teammates' last known positions rather than sender IDs | Teammates' last known positions are actor inputs |
| Make the policy work for any team size | Broadcast send, a single "teammate reachable" bit, no agent ID; tested with 2, 4 and 5 rovers |
| QMIX/VDN only as an extra comparison | Not run |
| Make the shared team reward the main baseline; keep flat as an extra | Done (M1, M2) |
| State which listening effect is meant | Both are measured |
| Stretch ideas: radio range, relay beacons | Not run |
| Time one training run first | Done: about 0.5 h per 64×64 MLP run, 0.5–1.1 h per CNN run, 0.3 h per 32×32 run |
| Keep everything in a GitHub repository | Local commits on branch `fair-retest`, not pushed |
| Render trained runs in the presentation renderer | Not done; every checkpoint is kept |

## Still open from the proposal itself

1. Tune w over {0.5, 0.75, 1} on validation maps.
2. Run the main comparison with the proposal's CNN actor. With the CNN, only the method was trained.
3. The proposal's contingency for a baseline that matches the method: repeat the comparison on larger maps or teams.
4. Behaviour heatmaps and rendered runs.
