# Does communication help through decisions or delivery?

On the 64×64 grid, letting a rover upload a teammate's discoveries improved the full policy's delivered-coverage area by **5.17 percentage points**. Giving its actor access to received information changed area by **0.31 points**, with uncertainty spanning effects in both directions. On 16×16 both interventions improved area. These comparisons use the same 20 published checkpoints on 200 fresh maps at each scale. [Paired seed and map intervals](seed_map_auc_intervals.csv)

## Experiment

The actor either reads its normal onboard map or receives an observation derived from personal sight, common launch information and peer positions learned by sight. In both conditions, rovers still transmit their entire maps to every reachable recipient. Two lander ledgers score each resulting trajectory:

- **Full packet.** A lander upload adds all previously missing entries in the sender's map.
- **Personal evidence.** The lander accepts a target only if its final uploader personally observed it by the start of the broadcast step. A rover may receive a teammate's entry, later observe the cell itself, and then upload it successfully.

All senders receive the ordinary radio acknowledgment for the transmitted packet. The private ledger rule never enters the actor observation or its action mask. Thus varying the ledger holds observations, policy actions, motion, peer packets and radio opportunities identical until the ordinary mission ends. If the full-packet ledger completes early, its score is frozen and the personal-evidence mission continues to its own completion or timeout. The actor can still learn where to move and when to transmit from its received map in either ledger condition. The study estimates the deployed policies' immediate responses to changed observations and their dependence on a receiver rule. A policy retrained with different receipts or communication costs could act differently.

Each frozen checkpoint receives one matched stochastic rollout per map and actor visibility condition. Both ledgers use that rollout. The 16,000 ledger outcomes therefore correspond to 8,000 distinct policy trajectories. The draw seed is 993017. Full-packet outcomes were independently rerun against the original published executable for every trajectory. All 13 metrics matched to absolute tolerance $10^{-10}$. A separate Python test reconstructs personal evidence, sight, motion and delivery timing from primitive actions, including a mission where personal-evidence scoring must continue after standard completion. [Run audit](audit.json) · [Tests](../../../tests/test_transport.py)

## Held-out delivered-coverage area

The entries below are area as a percentage of perfect delivery from the first step onward. Each entry averages 200 maps per checkpoint and five training seeds.

| Grid and trained reward | Read + full packet | Read + personal evidence | Hidden + full packet | Hidden + personal evidence |
|---|---:|---:|---:|---:|
| 16×16, full | 85.11 | 82.23 | 82.94 | 80.99 |
| 16×16, shared | 84.62 | 81.38 | 82.91 | 80.58 |
| 64×64, full | 42.83 | 37.67 | 42.52 | 37.78 |
| 64×64, shared | 39.56 | 34.41 | 39.25 | 34.48 |

| Grid and full-policy contrast | Difference in points | 95% interval over seeds | 95% interval over seeds and maps |
|---|---:|---:|---:|
| 16×16, full transport with readable messages | +2.88 | +2.66 to +3.15 | +2.25 to +3.59 |
| 16×16, readable messages with full transport | +2.17 | +1.90 to +2.43 | +1.66 to +2.69 |
| 16×16, reading × transport interaction | +0.93 | +0.75 to +1.07 | +0.52 to +1.37 |
| 64×64, full transport with readable messages | +5.17 | +4.75 to +5.66 | +4.52 to +5.90 |
| 64×64, readable messages with full transport | +0.31 | −0.17 to +0.98 | −0.53 to +1.27 |
| 64×64, reading × transport interaction | +0.43 | +0.02 to +0.89 | −0.12 to +1.07 |

The interaction measures how much extra benefit full transport provides when the actor can also read received information. On 16×16, the two uses of communication reinforced each other. Full-policy completion fell from 41.8% with both features to 35.6% with readable information and restricted uploads. On 64×64, the full policy's final coverage fell from 68.60% to 62.05% under the same restriction, and all four conditions timed out on every mission. The gain from the actor's information at this scale is small relative to the range supported by the crossed interval. The experiments still allow deliberate exploration, positioning and send timing in the hidden-information condition. [Seed means](seed_means.csv) · [All endpoint contrasts](contrasts.csv)

The seed-only percentile interval enumerates all 3,125 ordered resamples of the five paired seed means. The crossed interval uses 10,000 independent resamples of seed and map IDs. Each replicate applies the same map weights across seeds and conditions. Each interval conditions on one action stream per map, and five seeds limit precision. The per-map results include exposure, completion, time, POI outcomes, failures and sends for each cell. [Raw outcomes](raw/) · [Per-seed contrasts](seed_contrasts.csv)

From the research directory, reproduce with `python -m lunar.transport`, followed by `python -m lunar.transport --summarize`. The protocol, checkpoint list and archived confirmation maps determine all settings. [Follow-up protocol](../../../EXTENSION_PROTOCOL.md) · [Experiment runner](../../../lunar/transport.py)
