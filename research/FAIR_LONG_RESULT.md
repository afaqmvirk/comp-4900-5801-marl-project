# Fair re-test with four times the training: result

The protocol was frozen in commit `aa01064` before training ([FAIR_LONG_PROTOCOL.md](FAIR_LONG_PROTOCOL.md)). There are 20 runs of
4,194,304 joint steps (10 seeds per arm). Scoring used 256 standard and 256 dense fresh 64×64 maps that no
earlier study had used. The full table is in [results/fair-long/analysis.txt](results/fair-long/analysis.txt).

## Primary result (standard maps, 512 ticks, delivered-coverage area)

| Contrast | Difference (points) | 95% interval | Seeds ahead | Verdict |
|---|---|---|---|---|
| full − hand | −1.84 | −2.55 to −1.11 | 0/10 | hand rule higher |
| shared − hand | **+0.85** | +0.33 to +1.38 | 10/10 | **shared reward higher** |
| full − shared | −2.69 | −3.17 to −2.19 | 0/10 | shared reward higher |

Mean area was shared 38.70%, hand 37.85%, full 36.01%, frontier 33.26%, untrained 30.41%. On these maps, the
1M-step checkpoints scored 37.35% (shared) and 34.73% (full). The extra training added 1.35 and 1.27 points.

## Secondary results

- **Dense maps:** shared and the hand rule tie (−0.01, interval −0.49 to +0.51). Full is behind (−1.86).
- **2,048-tick deadline:** the hand rule finished 100% of maps, shared 99.5% and full 78.5%. Shared is
  0.47 points lower on completion (−1.09 to −0.08) and 29 ticks slower on average (+7 to +51).
- **Movement or broadcasting:** with more training, learned movement caught up. On standard maps, learned
  shared-reward motors with the hand broadcast rule tie the hand rule (+0.36). Learned broadcasts with hand
  motors are slightly ahead (+0.67).
- **Controls:** both learned arms beat the untrained actor, their frequency copies and the frontier
  planner on every endpoint, with 10 of 10 seeds ahead.
- **Learning curves:** shared-reward validation flattened at about 38.4–38.6% after roughly 2M steps. Its best
  checkpoints fall between 2.0M and 3.9M steps. Full was still rising slowly (35.5% to 36.0% over the last 1.5M steps).

## Reading

1. With the same information and no pre-planned routes, the shared-reward MAPPO team beat the best tuned hand
   rule on the primary endpoint, by a small margin (+0.85 points, all 10 seeds). It tied on dense terrain and was
   very slightly slower to finish under a long deadline.
2. The proposal's per-rover reward (difference credit plus shaping) remained worse than the shared reward on
   every endpoint, and behind the hand rule.
3. The first re-test's deficit was mostly under-training. The gain came from movement decisions catching up.

## Caveats

- This study was designed after the 1M results were known. It was frozen before training and scored on fresh
  maps, but it is a follow-up, not an independent confirmation.
- Tuning effort differs in kind. The hand rule was chosen from 164 candidates on 48 validation maps. The learned
  arms trained for 4M steps on 1,024 training maps and chose checkpoints on the same 48 validation maps.
- Planner suggestions limit every controller's moves, so this measures learning on top of a frontier planner,
  not learning from raw movement.
