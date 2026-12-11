# Learning one radio bit from forked rover missions

The selected radio delivered an average of **2,325 distinct cells and 136.5 distinct POIs** with the frozen seed-101 navigator on the 48 original 64×64 validation maps. The requester and holder each use their own packet backlog and connectivity. They share one bit per contested slot.

| Candidate | Final cells, % | Final POIs, % | Mean of both, % |
|---|---:|---:|---:|
| 9 states, immediate feedback | 62.67 | 63.29 | 62.98 |
| **9 states, 16-tick continuation** | **66.91** | **66.60** | **66.76** |
| 16 states, immediate feedback | 64.93 | 65.30 | 65.12 |
| 16 states, 16-tick continuation | 66.52 | 66.32 | 66.42 |
| Transferred packet-task protocol | 60.67 | 59.44 | 60.05 |
| Always keep the slot | 61.24 | 60.75 | 61.00 |

All four learned candidates and both reference policies completed the same 512-tick evaluation on the same maps and action draws. The nine-state delayed candidate ranked first among the four on all three validation endpoints. The separately tuned hand-coded radio scored 66.51% joint, 66.08% cells and 66.93% POIs here. Model selection used these original validation maps. Generalization requires separate confirmation.

After model selection, replacing the true bit with zero gave 64.11% joint on the same validation maps. An independent fair coin gave 62.45%. Sampling bits independently at each slot from its empirical training-fork message frequency gave 64.20%. These are closed-loop interventions. The positions, receipts and later contested opportunities can change after the first altered grant. [Bit intervention results](validation_bits.csv)

## Training

The behavior policy ran on 256 original training terrains. The motor actor came from the original full-policy seed 101. At every contested slot, independent fair coin flips decided which rover would transmit on the main trajectory. Both invitees had a physical recipient in **6,440** slots. For each of those slots, two complete simulator copies executed the same proposed motor commands. One awarded the slot to the requester, and the other awarded it to the holder. We recorded each lander's delivered cell and POI counts immediately afterwards and after 16 additional ticks, or the deadline if earlier. Continuations shared the motor uniforms and subsequent grant coins. Each actor interpreted those uniforms against its branch's own observations.

Training used the difference in the two branches' true weighted science returns, with each endpoint divided by the mission's total of that type and both endpoints weighted equally. Repeated receipts of a previously delivered cell contribute zero. The delayed contrast includes peer forwarding, changes to navigation and all other effects within those 16 ticks. It does not identify the individual contribution of any one mechanism.

For each mission half, we enumerated the sender's possible binary codes, fixed the first state's code to zero to remove label symmetry, and computed the holder's best empirical reply for each private state and bit. Deployment is a table lookup. A nine-state protocol has 18 sender entries and 36 receiver entries across both phases. Fit optimality applies to the stored sample, chosen bins, two roles and lookahead.

The selected sender raises the bit during the first half only when it has a direct link and its locally unacknowledged cell count plus twelve times its locally unacknowledged POI count is at least 96. In the second half, it also raises the bit with this large backlog over a peer-only link, or at a weighted backlog of at least 24 when its direct link has been available for more than half of the last 16 observations. The holder uses its own corresponding bins and the bit. A rover can retain a large pending count after a peer has already uploaded overlapping cells because a direct upload acknowledges only its sender.

## Reproduction

Run from the research directory using the project Python environment. The first command collects and fits from scratch when the archived fork array is absent, then evaluates, selects and independently reconstructs the first validation mission.

```powershell
python -m lunar.slot_forkfit all
python -m pytest -q tests/test_slot_env.py tests/test_slot_forkfit.py
```

`load_policy()` in `lunar.slot_forkfit` loads the model named in [selection.json](selection.json) and verifies its hash. [protocol.json](protocol.json) records the seeds, private bins, grants, objectives and selection rule. [training_forks.npz](training_forks.npz) contains both branches' raw count endpoints, their common pre-slot counts, both private observations, map IDs and ticks. [validation_by_map.csv](validation_by_map.csv) holds 288 validation episodes.

The archived first validation mission delivered 2,265 cells and 131 POIs. The independent replay reconstructed 512 map transitions, 43 data sends and 999 unique first deliveries that none of the uploading rovers had personally observed. It also checked which motor action was replaced at every tick and reproduced all thirteen canonical mission metrics. [Trace](validation_trace.json) · [Replay result](validation_trace_check.json)
