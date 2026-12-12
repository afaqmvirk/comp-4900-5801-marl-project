# Proposal-study second addendum: longer training and longer missions

The main study and the first addendum left two limits open:

- **Training length.** The shared-score, flat and CNN teams were still improving at 8,388,608 steps, while per-rover
  credit had levelled off.
- **Mission length.** On the full-size map, 512 ticks is a deadline: no team finishes, so finishing rate and finishing
  time were measured only on 32 × 32 maps.

This addendum tests both. It is frozen the same way as the first: `python -m lunar.addendum2_study prepare --commit H`
accepts only the commit that first added `results/proposal/addendum2/protocol.json`. Learner seeds and the bootstrap
seed come from SHA-256 of H and a drand round published after the freeze. Every subcommand re-checks the frozen code
and inputs. Arms are scored on the main study's 256 std64 test maps with its action draw.

## Mission length, measured before the freeze

`measure-horizon` ran both hand rules on the 48 validation maps at 1,024, 1,536, 2,048, 3,072 and 4,096 ticks. The
results are in `results/proposal/addendum2/horizon.json`.

- The best hand rule paces its final deliveries to the deadline: at every length it finishes about 40 ticks before
  the end. So its finishing tick says nothing about speed, only that it can finish. It finished 45 or 46 of the 48
  maps at every length.
- The relay strategy finished none of the maps at 1,024 ticks, and 28 of the 48 by 2,048.

**Rule:** the long missions use the shortest candidate length at which the best hand rule finishes at least 90% of
the validation maps. That is **1,024 ticks**.

## Arms (5 seeds each, recipe unchanged)

Every arm trains for three times the main study's budget, 25,165,824 steps, with validation every 1,048,576 steps and
the best validation checkpoint deployed.

| Arm | What it is |
|---|---|
| `L-full`, `L-shared` | Per-rover credit + shaping, and the shared score, on standard 512-tick missions |
| `H-full`, `H-shared` | The same two rewards, trained and tested on 1,024-tick missions |

## Contrasts

Intervals and labels follow the main protocol: 95% crossed bootstrap with 10,000 draws.

- **held:** the interval excludes zero in the predicted direction;
- **contradicted:** it excludes zero in the opposite direction;
- **not shown:** otherwise.

**Longer training (`std64`, 512 ticks):**

- **LT-\*:** `L-full` − `L-shared` over the five metrics of M1, predicted as M1.
- **LT-gain-full, LT-gain-shared:** each reward at three times the training minus the main study's run (descriptive).

**Longer missions (`std64long`, 1,024 ticks):**

- **LM-\*:** `H-full` − `H-shared`. The proposal's predictions: more maps finished (+), fewer ticks (−), area (+),
  final coverage (+), POI time (−), overlap (−) and useful-send fraction (+).
- **LR-\*:** `H-full` against the relay strategy: finished (+), ticks (−), area (+).
- **LB-\*, LS-\*:** `H-full` and `H-shared` against the best hand rule (descriptive).
