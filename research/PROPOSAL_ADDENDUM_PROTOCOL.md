# Proposal-study addendum: protocol

The proposal-completion study ([PROPOSAL_STUDY_RESULT.md](PROPOSAL_STUDY_RESULT.md)) left three steps of the
proposal open. This addendum runs them, frozen the same way:

- `python -m lunar.addendum_study prepare --commit H` accepts only the commit that first added
  `results/proposal/addendum/protocol.json`;
- learner seeds and the bootstrap seed come from SHA-256 of H and the randomness of the drand round named in the
  protocol, which is published after the freeze;
- every subcommand re-checks the frozen code and inputs, which include every main-study file the addendum reads.

New arms are scored on the main study's test maps with its action draw, so they pair map for map with the main
study's arms. The learner recipe is unchanged: 8,388,608 steps, 5 seeds, and the best validation checkpoint
deployed.

## 1. Tune the blend weight w

The proposal tunes w ∈ {0.5, 0.75, 1} on validation maps. `F-w50` and `F-w100` are the method with w = 0.5 and
w = 1; w = 0.75 is the main study's `F-full`. The chosen w is the one with the highest mean, over seeds, of each
run's best validation area; ties go to the smaller w.

- **T1, T2:** the chosen arm against the shared and flat rewards on `std64`, over the five metrics of M1 and M2,
  with the proposal's predicted directions.
- **W50, W100:** each w against w = 0.75.

## 2. The research question with the proposal's CNN actor

The proposal's baseline uses the same network as its method. `F-cnn-shared` and `F-cnn-flat` are the CNN actor on
the shared and flat rewards.

- **C1, C2:** the main study's `F-cnn` against them on `std64`, over the five metrics, predicted as M1 and M2.
- **GC-\*:** `F-cnn` against `F-cnn-shared` in the seven generalization settings (+).
- **C3:** the CNN against the MLP actor, both on the shared reward.

## 3. The proposal's contingency: a larger team

The proposal says: "If the baseline matches our method, credit assignment is not the bottleneck at this scale, and
we will repeat the comparison on larger maps or teams." `F5-full` and `F5-shared` are trained with 5 rovers and
tested with 5 rovers on all 256 `std64` maps (setting `std64x5`).

- **P1:** `F5-full` against `F5-shared`, over the five metrics, predicted as M1.
- **P2:** whether the method's gap to the shared reward is larger with 5 rovers than with 3, on the same 256 maps (+).
- **P3, P4:** training with 5 rovers against training with 3, both tested with 5.

Intervals and labels follow the main protocol: 95% crossed bootstrap over maps and seeds with 10,000 draws.

- **held:** the interval excludes zero in the predicted direction;
- **contradicted:** it excludes zero in the opposite direction;
- **not shown:** otherwise.
