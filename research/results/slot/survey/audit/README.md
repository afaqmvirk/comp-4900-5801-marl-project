# Independent frontier-study check

This receipt rebuilds the 50 mean endpoints and 32 paired intervals from 15,360 episode rows. Each radio has six trained policies, six controls with training ranks shuffled, six initial policies, one validation-selected hand scorer using the same routing code and one previously selected pure frontier. Each policy ran on the same 384 distinct 64×64 maps. For each terrain, its stored target and POI denominator was rebuilt from the raw grid.

The paired effects preserve the six trained seeds and match the map within every comparison. The checker computes each bootstrap draw as a joint weighted sum over seeds and maps. It uses the registered multinomial draws and 99.167% percentile intervals. The lower and upper endpoints for all 32 comparisons are available alongside each seed's mean effect. [Intervals](intervals.json)

For held-out map IDs 0 and 1, the checker independently operates the slot loop one lane at a time with three deployed motor policies. It uses learned seed 37, the selected hand scorer using identical routing code and the old pure frontier. Each motor runs with the hand and transferred radios. A separate set-based Python implementation reconstructs physical line of sight, map sensing, one-hop relay, simultaneous motion, fresh receipts, reward and the sender that replaces its motor action. It compares each step and all thirteen final physical metrics with the replay, then compares the final results against the original batched CSV. The twelve checks cover 6,144 simulated ticks. [Single-lane receipts](one_lane_replays.json)

Run from the research directory after the parent study produces its official CSVs.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m lunar.slot_survey_check
```

[Complete verification record](verified.json) · [All independent means](means.json)
