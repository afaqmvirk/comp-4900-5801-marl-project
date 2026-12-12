# Proposal-study third addendum: is the critic why the shared reward wins?

In the main study the shared team reward beat per-rover credit (M1). The explanation offered afterwards, in the final
film, was never tested: the centralized critic sees 46 privileged inputs (the true map, every rover's position and
what each one knows), so one shared score is already a clear training signal, and per-rover credit mostly adds noise.
The main study removed those inputs from per-rover credit only (`S-ippo`, 32×32). This addendum removes them from both
rewards. It is frozen the same way as the first two:

- `python -m lunar.addendum3_study prepare --commit H` accepts only the commit that first added
  `results/proposal/addendum3/protocol.json`;
- learner seeds and the bootstrap seed come from SHA-256 of H and the randomness of the drand round named in the
  protocol, which is published after the freeze;
- every subcommand re-checks the frozen code and inputs, which include every main-study file the addendum reads.

New arms are scored on the main study's test maps with its action draw, so they pair map for map with the main
study's arms.

## Arms (5 seeds each, recipe unchanged)

8,388,608 steps, validation every 524,288 steps, and the best validation checkpoint deployed. "Without the privileged
inputs" means exactly what `S-ippo` did: the critic sees only what the actor sees, and the actor, rewards and optimizer
are unchanged.

| Arm | What it is |
|---|---|
| `F-ippo` | 64×64: per-rover credit + shaping without the privileged inputs (the main study's `ippo` variant) |
| `F-shared-ippo` | 64×64: the shared team reward without them |
| `S-shared-ippo` | 32×32: the shared team reward without them (`S-ippo` is the main study's) |

The frozen trainer ties its `ippo` variant to the full reward, so the shared reward without the inputs is trained
through `lunar.addendum3_train`, which rebinds only the critic's input function inside the frozen trainer. Checked
before the freeze on 16,384-step runs outside the study folders:

- with the full reward it reproduces the frozen `ippo` variant bit for bit: training log, validation log, actor and
  critic weights;
- with the critic left central it reproduces the frozen shared-reward trainer bit for bit;
- the critic reads 108 values without the privileged inputs and 154 with them, at both map sizes.

## Contrasts

The predictions are the explanation's, not the proposal's: if the critic is what makes the shared reward clear,
removing its privileged inputs should cost the shared reward more than per-rover credit. Intervals and labels follow
the main protocol: 95% crossed bootstrap over maps and seeds with 10,000 draws.

- **held:** the interval excludes zero in the predicted direction;
- **contradicted:** it excludes zero in the opposite direction;
- **not shown:** otherwise.

**Full size (`std64`, 256 maps):**

- **X1 (headline):** the area interaction, (`F-ippo` − `F-shared-ippo`) − (`F-full` − `F-shared`), on the same maps (+).
- **X2-\*:** `F-ippo` − `F-shared-ippo` over the five metrics of M1, predicted as M1.
- **X3-shared:** `F-shared` − `F-shared-ippo`, area (+).
- **X3-full:** `F-full` − `F-ippo`, area (descriptive).

**Small grid (`std32`, 256 maps):**

- **X4-\*:** `S-ippo` − `S-shared-ippo`: maps finished (+), ticks (−), area (+).
- **X4i-complete, X4i-steps:** that difference minus S1's (`S-full` − `S-shared`): maps finished (+), ticks (−).

Also reported: the new arms' validation curves, and per-arm means of every metric.
