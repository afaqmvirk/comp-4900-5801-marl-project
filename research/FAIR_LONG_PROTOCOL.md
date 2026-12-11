# Fair re-test with four times the training

Fixed before training or scoring. The machine-readable copy is `results/fair-long/protocol.json`;
`FAIR_STUDY=long python -m lunar.fair prepare` refuses to continue if it changes.

## Why

In the first fair re-test ([FAIR_RESULT.md](FAIR_RESULT.md)), the hand rule led both learned arms. However,
validation coverage was still rising at 1,048,576 steps: every shared-reward seed chose its final
checkpoint. This study asks whether more training closes the gap.

## What changes

Only training length and the test maps change. The mission, observation, actions, radio, hand rule,
controls, primary endpoint, inference and decision rule are exactly as in [FAIR_PROTOCOL.md](FAIR_PROTOCOL.md).

- **Training:** 4,194,304 joint steps per run, with validation every 131,072 steps and the best checkpoint by mean
  validation coverage on the same 48 maps. The seeds are the same (301–310) and the learning rate is constant.
  So each run repeats its 1M-step run exactly and then continues, and the 1M checkpoint remains a candidate.
- **Test maps:** fresh 64×64 suites (splits 97003 and 97004, 256 maps each). They exclude every map under `data/`
  and `results/`, including both first-re-test suites. The draw seed is 774412.
- **Extra arms:** `early-full` and `early-shared`, the 1M-step checkpoints from the first re-test, scored on
  the new maps. This separates the effect of training length from map-to-map variation.

## Outcomes

- **Primary**, as before: delivered-coverage area on the standard suite at 512 ticks, for `full − hand`,
  `shared − hand` and `full − shared`.
- **Secondary:**
  - dense-suite area;
  - completion and steps at 2,048 ticks;
  - 4M against 1M for each arm;
  - controls and the movement/broadcast decomposition.

## Reproduce

```console
set FAIR_STUDY=long
python -m lunar.fair prepare
python -m lunar.fair train-all
python -m lunar.fair evaluate-all
python -m lunar.fair analyze
```
