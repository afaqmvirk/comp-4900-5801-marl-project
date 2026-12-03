# Fair re-test protocol

Fixed before any training or scoring for this study. The machine-readable copy is
`results/fair/protocol.json`; `python -m lunar.fair prepare` refuses to continue if it changes.

## Why this study exists

Earlier comparisons between learned and hand-written controllers were unequal. In the learned-decisions
round, the hand rules received frontier-planner suggestions that the learned rovers did not. In the
mission release, the hand-written side received drawn territories and sweep routes. This study gives
every controller the same information and actions and nothing pre-planned.

## Question

With identical observations, actions, radio, launch cells and deadline, and no assigned territories or
routes:

1. Does learned control beat the best tuned hand rule?
2. Does the proposal's per-rover reward beat a shared team reward?

## Mission (identical for every controller)

- 64×64 terrain, three rovers, 512-tick deadline, original simulator and broadcast action.
- Observation: the rover's own 96 map and state features plus the moves suggested by three frontier
  planners (Q=4, Q=32, Q=128).
- Motor actions are limited to planner-suggested moves; broadcasting is allowed whenever a recipient
  can be reached.
- Same launch cells, no roles, territories or routes.

## Controllers

| Name | What it is |
|---|---|
| `full` | MAPPO, guided actor, reward 0.25 team + 0.75 deletion credit + potential shaping |
| `shared` | MAPPO, guided actor, team reward only |
| `hand` | Best of the 164 hand candidates on the same 48 validation maps, chosen before this study (`adaptive-019` at 512 ticks, `mixer-080` at 2,048) |
| `frontier` | Q=32 frontier planner alone |
| `prior` | Untrained guided actor (the planner preference it starts from) |
| `freq-*` | Each trained seed's action frequencies on validation maps, with no state dependence |
| `move-*` | Learned motor choices with the hand broadcast rule |
| `send-*` | Hand motor choices with learned broadcasts |

Each learned arm has 10 seeds (301–310). Each run uses 1,048,576 joint steps on `data/train64.npz`, with the
checkpoint chosen by mean validation coverage on `data/val64.npz`.

## Test maps

Fresh 64×64 suites made with `lunar.maps.make_map`. Any map already present under `data/` or `results/` is
skipped.

| Suite | Hazard share | Maps |
|---|---|---|
| standard | 15% | 256 |
| dense | 25% | 256 |

Every controller and seed runs each map with the same per-map random draws (seed 774411).

## Outcomes and decision rule

- **Primary:** delivered-coverage area on the standard suite at 512 ticks, for `full − hand`,
  `shared − hand` and `full − shared`.
- **Secondary:**
  - dense-suite area;
  - completion and steps at 2,048 ticks (standard suite);
  - controls and the movement/broadcast decomposition at 512 ticks.
- **Inference:** per-map paired differences, with learned arms averaged over seeds. The 95% percentile
  interval comes from 10,000 bootstrap draws resampling maps and seeds, and each contrast reports how
  many seeds beat the comparator's mean.
- **Rule:** an arm wins if the whole interval is above zero and loses if it is below; for steps, lower
  is better. Otherwise the result is "no detectable difference", and a "practical tie" when the interval
  lies within ±1 percentage point. Every contrast is reported, whichever way it goes.

## Deviations from the plan as first described

- No 16×16 suite. No hand rule was tuned at that scale, and adding it would double training.
- The hand rule is the earlier selection on the same validation maps, not a new search.

## Reproduce

```console
python -m lunar.fair prepare
python -m lunar.fair train-all
python -m lunar.fair evaluate-all
python -m lunar.fair analyze
```
