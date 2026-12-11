# Proposal-completion study protocol

This study runs the experiments from the project proposal (`proposal.tex`) and the instructor's feedback that
the learning-advantage confirmation (`ADVANTAGE_RESULT.md`) did not cover. It is frozen before any test map,
seed or action draw exists, with the same safeguards:

- `python -m lunar.proposal_study prepare --commit H` accepts only the commit that first added
  `results/proposal/study/protocol.json`, and refuses to run twice;
- test-map splits, learner seeds and the per-map action draw come from SHA-256 of H combined with the
  randomness of the drand round named in the protocol, which is published after the freeze;
- every subcommand re-checks the hashes of the code and inputs;
- every episode file carries a sidecar.

## Learner

The learner is MAPPO with the repaired recipe in `lunar/advised2.py`:

- separate actor and critic optimizers and clipping, value normalization;
- learning-rate and entropy schedules, desynchronized lanes;
- a centralized critic with privileged features, used only in training;
- 8,388,608 steps for every learned arm;
- the best validation checkpoint deployed.

The actor sees the proposal's internal map as the 96 pooled own-map features, plus one-hot suggestions of the
Q4/Q32/Q128 frontier planners. That is an addition, and the closest thing in the proposal is the path-planner
fallback. There is **no hand-rule input**. Every physically valid action is available, the send action is a
broadcast as the feedback recommended, and there is no agent ID.

All MLP arms use discount 0.99, which equals the simulator's fixed shaping discount, so the potential-based
shaping is exact and the credit-assignment comparison is clean. `F-cnn` is the proposal's CNN actor: a 17×17
crop of the rover's own map plus a 16×16 whole-map summary.

## Arms (5 seeds each)

Full-size comparison, 64×64 maps, 512 ticks, as specified in the proposal:

| Arm | What it is |
|---|---|
| `F-full` | The proposal's method: per-rover difference credit (0.25 team + 0.75 deletion credit) plus potential shaping |
| `F-shared` | The feedback's recommended main baseline: MAPPO on the full shared team reward |
| `F-flat` | The proposal's original baseline: one point per delivered cell |
| `F-lander` | `F-full` with lander-only communication |
| `F-cnn` | `F-full` with the proposal's CNN actor (GPU) |

Component comparisons on a smaller grid, as the proposal planned "to fit the budget". 32×32 at 512 ticks is the
size at which the handwritten relay strategy finishes most maps, which is the feedback's suggestion for making
completion time measurable:

| Arm | What it is |
|---|---|
| `S-full`, `S-shared`, `S-difference`, `S-shaping` | The proposal's 2×2: difference credit on or off × shaping on or off |
| `S-flat` | Flat reward |
| `S-ippo` | `S-full` without the centralized critic |
| `S-auto` | `S-full` with free automatic sending to every reachable agent |
| `S-prim` and `S-gru` | Original trainer, primitive actions: internal-map features against a local view plus recurrent memory (the proposal's "local view and recurrent memory instead of the internal map") |

## Hand rules

| Name | What it is |
|---|---|
| `relay64`, `relay32` | The proposal's handwritten relay strategy: nearest frontier; send to the lander, or to a reachable teammate closer to it; drive home above Q pending cells. Q is tuned on validation maps (`results/proposal/relay_q.json`; Q = 48 at both sizes). |
| `best64`, `best32` | The strongest hand rule from the learning-advantage study (`coord-10734`), as a reference. It was not re-tuned for 32×32. |

## Test settings (fresh, hash-derived maps)

| Setting | What it is |
|---|---|
| `std64` | 256 maps, 15% hazards |
| `dense64` | 128 maps, 25% hazards |
| `sparse64` | 128 maps, 8% hazards |
| `grid48`, `grid80` | 128 maps each at 48×48 and 80×80, 512 ticks |
| `team2`, `team4`, `team5` | The first 128 `std64` maps with 2, 4 and 5 rovers. Learners trained with 3, as the proposal specifies. |
| `listen_blackout` | The first 128 `std64` maps with received maps hidden from the actor; relays still flow |
| `listen_nopeer` | The first 128 `std64` maps with relays between rovers disabled at test time |
| `std32` | 256 maps at 32×32 |

## Contrasts and the proposal's predictions

Every contrast reports the paired difference with a 95% crossed bootstrap interval over maps and seeds
(10,000 draws). Where the proposal made a prediction, the result is labelled as follows:

- **held:** the interval excludes zero in the predicted direction;
- **contradicted:** the interval excludes zero in the opposite direction;
- **not shown:** otherwise.

The list is the proposal's own evaluation plan, so it is reported in full, with no multiplicity correction and
no selection.

**Research question and full-size comparison (`std64`):**

- **M1** (`F-full` − `F-shared`) and **M2** (`F-full` − `F-flat`). Metrics, with the proposal's predicted
  direction in brackets:
  - area (+);
  - final coverage (+);
  - POI delivery time (−);
  - overlap (−);
  - useful-send fraction (+).
- **M3:** against the relay strategy.
- **M4:** against lander-only communication, plus relay cells.
- **M5–M6:** the CNN actor.
- **M7–M9:** references.

**Small grid (`std32`)**, measuring completion rate (+), completion steps (−) and area (+):

| Contrast | Comparison |
|---|---|
| S1 | `S-full` against `S-shared` |
| S2 | against `S-flat` |
| S4 | against `S-ippo`, plus useful-send fraction |
| S6 | `S-prim` against `S-gru` |
| S7 | against the relay strategy |
| S5 | `S-auto` (upper bound) |
| S8 | reference against `best32` |
| S9 | `S-shaping` overlap: no difference credit should mean more overlap |

The 2×2 factorial reports the difference main effect, the shaping main effect and their interaction, for
area, completion, steps and overlap.

**Generalization (G-\*):** `F-full` against the relay strategy, against `F-shared`, against `F-cnn` and against
`best64` on each of dense, sparse, 48×48, 80×80 and 2, 4 and 5 rovers. The proposal predicts the baseline
degrades faster as rovers are added.

**Listening effect (L-\*):** each arm's own area on `std64` minus its area with received maps hidden, and minus
its area with relays disabled (+).

Also reported:

- validation learning curves per arm, as mean and SD across seeds;
- the spread of seed means per arm (the proposal predicts a wider spread for the baseline);
- per-arm means of every metric in every setting.

## Not run, and why

- **The feedback's optional per-step penalty.** It targets completion time, and the primary metric is
  delivered-coverage area on the full-size grid, as the feedback allowed. Completion time is reported on 32×32.
- **The stretch ideas:** radio range and relay beacons.
- **Behaviour heatmaps and rendering trained runs in the presentation renderer.** These are qualitative and can
  be produced from these checkpoints afterwards.
