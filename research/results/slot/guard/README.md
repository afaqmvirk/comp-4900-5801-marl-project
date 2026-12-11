# A hand-rule comparison across rover navigators

**The learned one-bit radio and the hand rule selected across five navigators delivered nearly identical science on fresh terrain.** The learned radio delivered 2,260.19 distinct cells and 132.55 distinct POIs per mission. The hand rule delivered 2,259.44 cells and 132.58 POIs. The paired differences were **+0.75 cells** (95% interval −24.10 to +26.44) and **−0.04 POIs** (−1.67 to +1.64). These intervals leave room for small advantages in either direction. The message itself helped the learned receiver make better decisions about sending.

## How the new hand rule was chosen

The original hand rule, h252, won a 313-rule contest with one motor navigator. The new selection used five fixed motor navigators spanning the original ten training seeds, 101, 303, 505, 808 and 1010. Every rule ran on each navigator on the same 12 original validation maps. For each of cell fraction, POI fraction and their equal-weight mean, the top 12 distinct vectors of per-map deliveries advanced. Including h252 gave 17 distinct finalists. The other 36 original validation maps determined the winners. This second stage used 180 paired map–navigator combinations per finalist. No deployed learned weights changed.

The simpler h063 won all three second-stage endpoints. It counts pending cells and gives extra weight to pending POIs, discounts peer-only packets, and applies fixed thresholds to its own requested and granted slots. On those 36 maps, its joint score was 67.95%, compared with 67.37% for h252. The old rule ranked third joint, fourth for terrain and second for POIs. The new rule's validation advantage narrowed to 0.073 percentage points on the separate guard maps. [Screen ranks](screen_ranks.csv) · [Finalist ranks](final_ranks.csv) · [Selected rules](selection.json)

## Fresh-mission results

The candidate list, rule selections, archived motor models, software, new map hashes and action draws were sealed before confirmatory execution. Each of the seven arms ran on the same 192 previously unused 64×64 terrains, ten original motor navigators and two action draws. Each mission had three rovers, 512 ticks and one rotating data slot every eight ticks. The 3,840 missions per arm produced 26,880 total episodes. Each generated map had 205 target POIs.

| Radio | Cells delivered | POIs delivered | Cell coverage | POI coverage |
|---|---:|---:|---:|---:|
| Multi-navigator hand rule h063 | 2,259.44 | 132.58 | 65.04% | 64.67% |
| Original hand rule h252 | 2,256.52 | 132.46 | 64.95% | 64.61% |
| Direct transfer from the small relay task | 2,228.80 | 130.85 | 64.16% | 63.83% |
| One-bit radio learned from simulator forks | 2,260.19 | 132.55 | 65.06% | 64.66% |
| Learned threshold adjustments to h252 | 2,268.19 | 133.08 | 65.29% | 64.92% |
| Fork radio with bit held at zero | 2,223.48 | 130.45 | 64.00% | 63.63% |
| Fork radio with independently sampled bits | 2,231.05 | 130.96 | 64.22% | 63.88% |

| Paired contrast | Δ cells (95% interval) | Δ POIs (95% interval) | Δ cell coverage, pp | Δ POI coverage, pp |
|---|---:|---:|---:|---:|
| Fork radio − multi-navigator h063 | +0.75 [−24.10, +26.44] | −0.04 [−1.67, +1.64] | +0.022 | −0.018 |
| Fork radio − original h252 | +3.66 [−24.44, +32.57] | +0.09 [−1.71, +1.91] | +0.106 | +0.044 |
| Direct transfer − h063 | −30.64 [−60.48, −1.96] | −1.74 [−3.74, +0.24] | −0.883 | −0.847 |
| Learned threshold adjustments − h063 | +8.75 [−18.56, +35.93] | +0.50 [−1.34, +2.33] | +0.251 | +0.243 |
| Fork true bit − always zero | +36.71 [+6.24, +66.63] | +2.10 [+0.22, +3.97] | +1.058 | +1.025 |
| Fork true bit − frequency-matched independent bit | +29.14 [+3.81, +54.67] | +1.59 [−0.07, +3.28] | +0.839 | +0.774 |

The independent-bit treatment preserved the slot-specific transmission probability estimated on training terrain and broke the relationship between the bit and the current requester. All ten navigator means favored the actual bit for both counts. The paired joint score increased by 0.806 percentage points (95% interval +0.054 to +1.565). The POI count interval includes zero. Holding the bit at zero also changes how frequently the holder grants a request. These interventions include the effects of changed movement and subsequent communication after each altered grant. [All contrasts with intervals](contrasts.csv) · [Per-navigator effects](per_navigator.csv)

Differences were formed within each map, navigator and action draw. The two draws were averaged before 10,000 crossed bootstrap resamples of maps and navigators. Each trained radio remained fixed. The intervals in the table are pointwise. For the two primary count endpoints, the prespecified 97.5% intervals were −27.47 to +30.20 cells and −1.87 to +1.91 POIs. The design supports neither a learned advantage over the multi-navigator hand rule nor an equivalence margin. Direct transfer's two-endpoint-adjusted cell interval also included zero.

## Reproduction and checks

From the research directory, the first command reproduces the study or resumes from its completed stages. Verification reconstructs the selection ranks and all effect estimates, checks per-episode counts, checks the seals, and compares the map identities against the archived terrain collections. The final command regenerates one matched trajectory from every arm and independently reconstructs line of sight, packets, movement, arbitration and all thirteen mission metrics.

```powershell
python -m lunar.slot_guard all --workers 7
python -m lunar.slot_guard verify
python -m results.slot.guard.verify_replays
```

[Protocol](protocol.json) · [Software and candidate seal](seal.json) · [Terrain identity audit](terrain_disjoint.json) · [Archived episode hashes](audit.json) · [Independent replays](replay_checks.json)
