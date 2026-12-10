# What the proposal and the feedback asked for, and where it was answered

This maps each part of the proposal (`proposal.tex`) and of the instructor's feedback to the experiment that
answers it. The proposal-completion study and its first addendum answer the original design:

- the proposal-completion study, [PROPOSAL_STUDY_RESULT.md](PROPOSAL_STUDY_RESULT.md) (contrasts M, S, G and L);
- its addendum, [PROPOSAL_ADDENDUM_RESULT.md](PROPOSAL_ADDENDUM_RESULT.md) (contrasts T, W, C, GC and P), which ran
  the three steps the main study left open: tuning w, the research question with the CNN actor, and the larger-team
  contingency.

Two frozen follow-ups extend those results: [longer training and missions](PROPOSAL_ADDENDUM2_RESULT.md) and a
[critic-input ablation](PROPOSAL_ADDENDUM3_RESULT.md). Area is delivered-coverage area in percentage points.
Across the proposal study and its first two addenda, 97 predictions were checked: 22 held, 46 were contradicted and
29 were not shown (main study 19/16/14; first addendum 1/21/11; longer-horizon addendum 2/9/4). The critic-input
addendum separately checked 12 predictions: 9 held, 1 was contradicted and 2 were not shown.

## Method

| Proposal | What was run | Status |
|---|---|---|
| MAPPO, shared actor, centralized critic used only in training | Every learned arm. The critic reads 46 privileged summary features rather than the full maps. | Done |
| Actor: a small CNN on an egocentric crop plus a coarse whole-map view, with agent ID and link bits; the baseline uses the same network | `F-cnn` uses a 17×17 crop, a 16×16 whole-map summary and link bits, with no agent ID (feedback). The addendum trained the same CNN on the shared and flat rewards (`F-cnn-shared`, `F-cnn-flat`), so the research question was also answered with the proposal's network (C1, C2). The other arms use an MLP on 96 pooled internal-map features. Every learned actor also gets one-hot suggestions from three frontier planners, which is an addition. | Done. The planner suggestions are an addition. |
| Team reward with POI, early-reporting and completion bonuses | Each delivered cell is worth 1 + 0.05(1 − t/T), each POI +5, and completion earns 0.1 × the number of target cells | Done |
| Difference reward D_i = G(z) − G(z₋ᵢ), blended r_i = (1 − w)r + w·D_i, with w ∈ {0.5, 0.75, 1} tuned on validation maps | Deletion credit as specified; [METHODS.md](METHODS.md#delivery-credit) defines G, z and the counterfactual. The main study used w = 0.75. The addendum tuned w on validation maps and chose w = 0.5: best validation area 52.95, against 51.53 for 0.75 and 50.57 for 1. | Done (addendum §1) |
| Shaping F = γΦ(s′) − Φ(s), Φ = 0 at termination | Φ = 0.25 × (target cells the rover knows that the lander does not have, + 5 per such POI): the form the feedback suggested. γ = 0.99 equals the simulator's shaping discount. Each run logs the shaping term separately in its `training.csv`. | Done, changed per feedback |
| One send action per recipient | A single broadcast send | Changed per feedback |
| Recurrent memory only if the map input proves insufficient | Tested as a component: `S-gru` | Done |

## Evaluation plan

| Proposal | Where | Result |
|---|---|---|
| Full-size comparison: the method against the flat-reward baseline | M2; T2 with w = 0.5; C2 with the CNN | Contradicted in all three: −2.38, −1.26 and −1.65 area |
| Same, against the shared team reward (the feedback's main baseline) | M1; T1 with w = 0.5; C1 with the CNN | Contradicted in all three: −2.05, −0.93 and −1.30 area |
| Lander-only communication | M4 | Held: +2.24 area |
| Handwritten relay strategy, Q tuned on validation maps (Q = 48) | M3; S7 on 32×32 | Held: +15.9 area; on 32×32, +8.0 area and +9.5 completion |
| Same step budget, at least 5 seeds, same held-out maps, 95% bootstrap intervals | 8,388,608 steps; 5 seeds; 256 or 128 test maps per setting; crossed bootstrap over maps and seeds | Done |
| Generalization to grid size, hazard density, and 2, 4 and 5 rovers (trained with 3) | G-* for the MLP; GC-* for the CNN | Done. Against the relay strategy, held in all 7 settings. Against the shared reward, contradicted in 6 of 7 settings for the MLP and 5 of 7 for the CNN, and not shown in the rest. |
| "It completes held-out maps faster than the baseline and the relay strategy" | S1, S2, S7 (steps on 32×32) | Contradicted against shared (+30.5 ticks); not shown against flat or the relay strategy |
| Learning curves rise steadily and agree across seeds | Main study section 7; addendum section 5 | Shown descriptively |
| Behaviour: heatmaps, relay events, send timing | Relay cells (M4-relay), useful-send fraction, and replays of real test missions in the final video | **Partly:** no heatmaps |
| Blanking messages slows the team | L-*, both meanings of "blanking" | Held: −1.6 to −2.8 area with received maps hidden, −5.7 to −6.6 with relays off |
| Predicted baseline weakness: slower completion and a lower completion rate | S1, S2 | Contradicted against shared; not shown against flat |
| Predicted baseline weakness: higher overlap | M1/M2-overlap, S9 | Contradicted against shared (borderline) and in S9; not shown against flat |
| Predicted baseline weakness: lower useful-send fraction | M1/M2-useful | Not shown |
| Predicted baseline weakness: wider spread across seeds | Main study section 6, seed SD | Descriptive: 0.54 and 0.37 for the baselines against 0.36 for the method |
| Predicted baseline weakness: faster degradation as rovers are added | G-team*-shared, descriptively; addendum P2 | It runs the other way: the method's gap to shared grows from −0.26 with 2 rovers to −3.25 with 5. P2 tests it with teams trained on 5 rovers: that gap minus the 3-rover gap is −0.77 [−1.72, +0.12], not shown. |
| If the baseline matches the method, repeat the comparison on larger maps or teams | Addendum section 3: trained and tested with 5 rovers (P1, P2). Run although the baseline beat the method rather than matched it. | Contradicted: −2.82 area with 5 rovers (P1) |
| Ablations: IPPO, w = 0, no shaping, local view plus memory, no agent ID, free automatic sending | S4, `S-shaping` and S9, `S-difference`, S6, none (no arm uses an agent ID), S5 | Done |
| All four on/off combinations of difference rewards and shaping | Main study, factorial in section 3 | Difference credit: −4.5 completion, +29 ticks, +3.9 overlap. Shaping: no detectable effect. |
| QMIX or VDN ("may also explore") | — | Not run (optional) |

## Follow-up experiments

- **Longer training and missions:** 20 runs tested three times the training budget and a 1,024-tick 64×64 deadline.
  Per-rover credit remained below the shared reward by 3.15 coverage-AUC points at 512 ticks and 2.43 points at
  1,024 ticks. Neither learned team completed any of the 256 held-out maps at 1,024 ticks. See
  [PROPOSAL_ADDENDUM2_RESULT.md](PROPOSAL_ADDENDUM2_RESULT.md) and its frozen
  [protocol](PROPOSAL_ADDENDUM2_PROTOCOL.md).
- **Critic inputs:** Removing the critic's 46 privileged features moved the reward gap by 5.08 points; per-rover
  credit then led shared reward by 3.03 points on 64×64 maps (95% interval 2.39–3.66, all five seeds). See
  [PROPOSAL_ADDENDUM3_RESULT.md](PROPOSAL_ADDENDUM3_RESULT.md) and its frozen
  [protocol](PROPOSAL_ADDENDUM3_PROTOCOL.md).

## Feedback

| Feedback | Response |
|---|---|
| Define G, z, γ, the scale of Φ and how F combines with r_i, the crop, the coarse view, the step budget and the number of validation maps | G, z, the counterfactual and Φ are in [METHODS.md](METHODS.md#delivery-credit). γ = 0.99; F is added to the blended reward; the CNN uses a 17×17 crop and a 16×16 whole-map summary; 8,388,608 steps; 48 validation maps at each size. |
| A cell that two rovers each saw and delivered | Each rover gets zero deletion credit for it, because removing either one alone leaves the delivery intact ([METHODS.md](METHODS.md#delivery-credit)). The blend keeps a shared signal on such cells: w = 0.75 in the main study, 0.5 after tuning. |
| Completion is rarely seen at 64×64: use area as the primary metric, or a smaller grid | Both: area at 64×64, completion on 32×32. With 3 rovers, no controller, learned or handwritten, completed any 64×64 map in 512 ticks. On 32×32 the relay strategy completes 81.6% of maps. |
| Hazard cells should not be targets | Excluded from the target set ([native/sim.cpp](native/sim.cpp)). Free cells cut off from the lander become hazards, so a rover can see every target by standing on it. |
| Check the map generator's rejection rate and time per map | [data/manifest.json](data/manifest.json) records both: 3 rejections for the 1,024 64×64 training maps, generated in 1.4 s. The 32×32 pools ([pools.json](results/proposal/pools/pools.json)) record hazard density and hashes, not rejections or time. |
| Pre-generate training maps; keep held-out maps separate | 1,024 training and 48 validation maps per size; test maps derived from the frozen commit and a public random beacon, disjoint by hash |
| Use a Φ that drops only when cells are delivered, or log the shaping term separately | Both: Φ drops only on delivery, and the shaping term is logged separately |
| Optional per-step penalty | Not run; area is the primary metric |
| Broadcast send instead of choosing a recipient | Done |
| Use teammates' last known positions rather than sender IDs | Teammates' last known positions are actor inputs |
| Make the policy work for any team size | Broadcast send, a single "teammate reachable" bit, no agent ID; tested with 2, 4 and 5 rovers, and trained with 5 in the addendum |
| QMIX/VDN only as an extra comparison | Not run |
| Make the shared team reward the main baseline; keep flat as an extra | Done (M1 and M2; T1 and T2; C1 and C2) |
| State which listening effect is meant | Both are measured |
| Stretch ideas: radio range, relay beacons | Not run |
| Time one training run first | Done: about 0.5 h per 64×64 MLP run, 0.5–1.1 h per CNN run, 0.3 h per 32×32 run |
| Keep everything in a GitHub repository | Research code and results are published on the private `film/defence-slides` branch |
| Name L in the action set | L is the lander. It appeared only in the per-recipient send(j), which the broadcast send replaced. The study documents say "lander" throughout; `proposal.tex` is unchanged. |
| Render trained runs in the presentation renderer | Done: the [final video](../final-film/FINAL-FILM.md) replays real frozen test missions of `F-full`, `F-shared`, `F-cnn`, `F-lander`, `S-full`, `S-shared` and the relay strategy and strongest hand rule, in the proposal video's Three.js renderer. `python -m lunar.film_traces` re-runs them and checks them against the test CSVs. |
| Use the full time for the final presentation (about 30–40 minutes) | Open: the video exported on December 5 runs 21 min 23 s |

## Still open

1. Behaviour heatmaps. Relay events and send timing are summarized only as counts and fractions.
2. A final presentation of about 30–40 minutes.

Tuning w, the main comparison with the CNN actor and the larger-team contingency, all open after the main study,
were run in the addendum.
