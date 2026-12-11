# Learning-advantage confirmation protocol

Frozen before any confirmation map, seed or action draw exists. The machine-readable copy is
`results/advantage/confirm/protocol.json`, built by `python -m lunar.advantage_protocol`.

## Question

In the proposal's 512-tick mission, does MAPPO deliver substantially more of the map to the lander than the
best declared hand rule on each terrain type? The mission is 64×64 terrain, three rovers, the original
physics, sensing and radio, and delivered-coverage area as the score.

Both sides follow the same fairness rules. The deployed controllers:

- see only what their rover knows;
- act with the same physical action set;
- have no territories, roles or routes.

The exception is `adaptive019`, an old planner-restricted rule kept only as a historical reference.

This is the third frozen comparison of learned and hand-written control in this project. The first two are
listed under "Previous confirmations" and their verdicts stand.

## How randomness is fixed

The derivation code (`lunar/confirm2.py`) was committed in `cead71e`, before this protocol. It was later
amended in the protocol's own commit, and only in its analysis functions.

`python -m lunar.confirm2 prepare --commit H` refuses to run unless all of these hold:

- H is the commit that first added `protocol.json`, and the file is unchanged since H;
- no confirmation map or `derived.json` exists yet;
- every frozen code file, hand selection and the development ledger matches its recorded SHA-256
  (CRLF normalized to LF).

The map splits, learner seeds and per-map action draws are then derived from SHA-256 of H combined with the
randomness of the drand mainnet round named in `protocol.json`. That round is published about ten minutes
after the protocol is built, so the confirmation maps cannot be known before the freeze, or chosen among
afterwards. The confirmation suites exclude every map under `data/` and `results/` except
`results/_scratch/`.

Every later subcommand re-checks the hashes. Each episode file has a sidecar recording the draw, a digest of
the maps, and the checkpoint or rule that produced it, and analysis refuses any mismatch.

## Learned arms

All arms use MAPPO with the repaired recipe in `lunar/advised2.py`:

- separate actor and critic optimizers and gradient clipping, value normalization, desynchronized lanes;
- learning-rate and entropy schedules;
- 8,388,608 training steps, best validation checkpoint deployed;
- every physically valid action available.

The deployed actor sees only its rover's knowledge. The centralized critic also sees 46 privileged features,
during training only. Seeds are derived from the hash.

| Arm | Seeds | Actor input beyond its own 96 map features | Start | Reward and discount |
|---|---|---|---|---|
| `main` | 12 | Suggestions of the Q4/Q32/Q128 frontier planners, plus the suggestion of hand rule `coord-04617` | Prefers that rule's suggestion (weight 4); untrained, it follows the rule about 95% of the time | Shared team reward, discount 0.997, GAE λ 0.97 |
| `input_only` | 10 | Planner suggestions, plus the suggestion of the `std` comparator's own rule | That rule's weight starts at 0; it starts like the planner-advised learner | Shared, discount 0.99 |
| `plain` | 10 | Planner suggestions only, with no hand-rule input | Planner-advised start | Shared, discount 0.997, λ 0.97 |
| `per_rover` | 6 | As `main` | As `main` | The proposal's per-rover reward (0.25 team + 0.75 deletion credit + shaping). The simulator fixes the shaping discount at 0.99, so it is slightly mismatched at 0.997. |

`main` is "MAPPO given a hand rule's suggestion", not learning from nothing. `input_only` and `plain` show how
much depends on that help. `plain`'s inputs are lossier than any hand rule's: a pooled map, only the nearest
teammate, and no plan memory.

### How each arm was chosen

The choices were made on development maps only. The full record is in `ADVANTAGE_DEVELOPMENT.md`.

- **`main`** is the development configuration with the largest margin on the standard co-primary (P1). It is
  `coordadv-g997`: +4.0 against the best hand rule on development standard maps, +1.5 dense, +0.7 sparse.
  These margins are measured against the widened-search winners, which raised the standard bar from 51.1% to
  52.0%.
  - The near-equal alternative `coordadv-interim` (discount 0.99) scored +3.0, +3.1 and −0.1. Choosing it
    would have shifted the claim from standard towards dense maps.
  - The advice rule `coord-04617` ranked 35th of 1,024 at the full stage of the first teammate-aware search.
    It was chosen over that search's winner because development learners advised by it scored higher.
- **`input_only`** is the development design `c2`: +2.1, +2.8, −0.7. In development it was given the first
  search's winner; in the confirmation it gets the widened `std` rule.
- **`plain`** is `obj-E2`: +1.6 standard, −0.5 dense, −1.6 sparse. It was chosen over the area-objective
  variant `obj-E1` (almost identical scores) because it keeps the proposal's reward.

The endpoint roles were also set after development, including making dense maps a co-primary. Development
estimates are therefore optimistic. Only the confirmation counts.

## Hand rules

All of these were tuned only on training or tuning maps, never on development or confirmation maps.

| Name | What it is |
|---|---|
| `std`, `dense`, `sparse` | Winners of the widened teammate-aware searches on train64, the dense tuning pool and the sparse tuning pool. Each search was seeded with every earlier finalist and re-scored the finalists on 768 held-out tuning maps. |
| `std_v1`, `dense_v1`, `sparse_v1` | Winners of the first, narrower searches |
| `advice` | `coord-04617` |
| `full` | Best full-action rule without teammate awareness |
| `adaptive019` | Planner-restricted, as in every earlier round; historical reference |

`ADVANTAGE_DEVELOPMENT.md` reports search sizes, simulated ticks and CPU time next to the learned side's
development budget.

## Endpoints and decision

All comparisons use per-map paired differences in area, with learned arms averaged over seeds. Intervals come
from 10,000 crossed bootstrap draws over maps and seeds.

For P1, P2 and S1 the comparator is the **best declared hand rule on that confirmation suite**. It is
re-chosen inside every bootstrap draw, which favours the hand side.

For each arm, in the fixed order `main`, `input_only`, `plain`:

- **P1:** standard maps, against the best hand rule.
- **P2:** dense maps, against the best hand rule.
- **S1:** sparse maps, against the best hand rule.

**An arm is "substantial" when all of the following hold:**

- **P1 or P2 is substantial:** a point estimate of at least +3.0 points (the practical effect already declared
  in `DECISION_PROTOCOL.md`), a lower bound of at least +1.0 at the 1.25th percentile (Bonferroni over the
  two), and at least 75% of seeds above the best hand mean;
- both co-primary lower bounds are above −1.0;
- S1's lower bound is above −1.0;
- for `main` only: A1 and A2 (`main` minus its own advice rule, on standard and dense maps) have lower
  bounds above 0.

Testing stops at the first arm that is not substantial. The headline is the least-assisted arm that is.

**Other labels,** each with matching one-sided 1.25% bounds in both directions:

- "mixed": learning is ahead on one endpoint and the hand rule on another;
- "hand rule ahead";
- "advantage (not substantial)";
- "practical tie": inside ±1 point;
- "no detectable difference".

**Reported, not gating:** the sampled untrained `main` network and the action-frequency copy (C1, C2). These
are sanity checks only: the untrained network is the advice rule plus about 5% random deviation, which cost
about 2.6 points in development. Also reported:

- credit assignment, `main` against `per_rover` (R1–R3);
- each arm against the standard-tuned rule on every suite (T-*);
- older baselines (H-*);
- behaviour (B-*);
- per-seed differences.

**Pre-written wording:**

- If only `main` is substantial: "MAPPO given a hand rule's suggestion (initial preference 4) delivers
  substantially more of the map than the best tuned hand rule on [terrain]."
- If `input_only` is substantial: "MAPPO given the best hand rule's suggestion as one more input (not as a
  starting policy) …"
- If `plain` is substantial: "MAPPO without any hand-rule input …"

Non-gating comparisons are described with their 95% intervals, never as "substantial".

## Previous confirmations (unchanged)

- `FAIR_RESULT.md` (1M steps, planner-restricted actions): shared reward minus hand −0.79 [−1.42, −0.14];
  the hand rule was ahead.
- `FAIR_LONG_RESULT.md` (4M steps, planner-restricted): +0.85 [+0.33, +1.38]. Its own report calls it a
  follow-up, not an independent confirmation.

Both used weaker hand comparators than this protocol.

## Development record and what is not claimed

- **Development ledger:** `results/advantage/dev/log.csv` (hash frozen) holds every development evaluation on
  the 128-map development suites, which are disjoint from every confirmation map. `ADVANTAGE_DEVELOPMENT.md`
  is generated from it and lists every run and its status. Development is closed at this freeze. Any later
  attempt needs a new protocol and new maps, and this result stays in the report.
- **No claim about longer deadlines.** The only 2,048-tick development runs were planner-advised learners, not
  `main`. On standard maps they finished 48–76% of maps against 100% for the hand rule, with higher area
  (82.5–83.3 against 80.7). On dense maps they finished 0–3% against 96%.
- **No claim that `main` learned without hand design.**
- **No claim outside 64×64 maps with three rovers.**
