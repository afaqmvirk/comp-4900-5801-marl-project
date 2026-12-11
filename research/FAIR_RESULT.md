# Fair re-test result

The protocol was frozen in commit `a766660` before training ([FAIR_PROTOCOL.md](FAIR_PROTOCOL.md)). There are 20 training
runs (10 seeds per learned arm, 1,048,576 joint steps each), scored on 256 standard and 256 dense fresh 64×64
maps. The full table is in [results/fair/analysis.txt](results/fair/analysis.txt) and
[results/fair/result.json](results/fair/result.json).

## Primary result (standard maps, 512 ticks, delivered-coverage area)

| Contrast | Difference (points) | 95% interval | Seeds ahead | Verdict |
|---|---|---|---|---|
| full − hand | −3.07 | −3.76 to −2.36 | 0/10 | hand rule higher |
| shared − hand | −0.79 | −1.42 to −0.14 | 1/10 | hand rule higher |
| full − shared | −2.29 | −2.77 to −1.73 | 0/10 | shared reward higher |

Mean area: hand 37.58%, shared 36.80%, full 34.51%, frontier 33.03%, untrained 30.04%, frequency copy about 27.5%.

## Secondary results

- **Dense maps (25% hazards):** the same order. Hand 28.67%, shared 27.59%, full 26.22%. Both learned arms
  are below the hand rule.
- **Learning versus controls:** both arms beat the untrained actor (+4.5 and +6.8), their own frequency copies
  (+6.9 and +9.3) and the frontier planner, with 10 of 10 seeds ahead every time.
- **Movement or broadcasting:**
  - Learned broadcasts with hand motors tie the hand rule (standard: +0.42 for full, +0.20 for shared, both within ±1 point).
  - Learned motors with the hand broadcast rule lose (−3.79 and −0.92).
  - So the gap is in movement, not radio timing.
- **2,048-tick deadline:**
  - Completion: hand 99.6%, shared 98.7%, full 77.4%. The shared − hand interval (−2.15 to 0.00) shows no detectable difference.
  - Speed: shared finishes 130 ticks slower than the hand rule, and full 509 ticks slower.

## Reading

1. With equal information and no pre-planned routes, the tuned hand rule is ahead of both learned arms at
   512 ticks. The shared-reward arm is close (under 1 point) and matches the hand rule on completion at 2,048 ticks.
2. In this guided setting the proposal's per-rover reward (difference credit plus shaping) is worse than a
   shared team reward on every endpoint. This is the opposite of the earlier primitive-action study, where it
   gave a small coverage gain.
3. The learned policies learned real, state-dependent behaviour. They clearly beat the untrained actor and the
   frequency copies.

## Caveat (noted after scoring)

Validation coverage was still rising when training stopped. All 10 shared-reward seeds and 6 of 10
per-rover-reward seeds chose their final checkpoint. Shared rose 1.0 point over its last 128k steps. So the
1M-step budget may favour the hand rule. A longer-training run would need its own protocol frozen before
scoring.
