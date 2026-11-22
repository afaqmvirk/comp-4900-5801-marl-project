# Estimating duplicate packets before a shared radio slot

The current sender can know a packet was uploaded by a peer without receiving that peer's lander acknowledgement. The inference requires the sender to have personally decoded the earlier peer broadcast, know its source position, and have mapped every cell touched by the source-to-lander ray. In the simulator, an unobstructed path within radio range guarantees reception. A missing or blocked ray cell prevents certification. The scheduler discounts these certified cells when estimating its own remaining payload.

It also remembers maps received from each neighboring radio and the last contents it broadcast in peer contact. For a possible relay, it counts cells absent from the maps last heard from currently reachable peers and discounts repeat transmissions. These are estimates of a relay's value. A peer can discover or receive new cells after its last packet. The scheduler assumes locally identifiable neighbors and a source ID and position in an ordinary decoded map packet. It adds no acknowledgement transmissions or science bandwidth. Each contested slot still carries one request bit and only the granted rover gives up its motor action.

The learned and hand versions use exactly the same local packet history. Three searches per navigator optimized the equal-weight mean of final distinct terrain and POI coverage from simulated mission returns. Each search ran seven generations with 14 candidate radios and 16 paired original training maps per generation. The archives contain every training candidate and receipt. Each navigator also evaluated 24 hand-set rules and 42 learned finalists on all 48 original validation maps.

| Navigator | Radio | Joint validation score | Distinct cells | Distinct POIs |
|---|---|---:|---:|---:|
| Q2048 frontier | Learned receipt weights | 75.01% | 2,577.40 | 155.48 |
| Q2048 frontier | Hand receipt weights | 74.91% | 2,567.19 | 155.67 |
| Q2048 frontier | Original hand h252 | 74.22% | 2,561.15 | 153.19 |
| Fixed deterministic sweep | Learned receipt weights | 94.75% | 3,282.06 | 194.83 |
| Fixed deterministic sweep | Hand receipt weights | 94.68% | 3,285.12 | 194.38 |
| Fixed deterministic sweep | Original hand h252 | 94.66% | 3,279.50 | 194.62 |
| Fixed deterministic sweep | Directly transferred radio | 94.69% | 3,283.92 | 194.48 |

Both learned winners edged out their hand counterparts on the validation mean across the two endpoints. Each hand rule led its learned counterpart on one individual endpoint. The mean differences were small, especially with the sweep navigator. These are candidate selection scores. [Frontier results](validation_scores.csv) · [Sweep results](sweep/validation_scores.csv)

The independent audit rebuilt every role's eight private count features from set-valued sensor observations, audible packet events, local receipts and geometric line of sight. Across eight original-validation missions it matched all 12,288 feature values, verified that inferred lander receipts were a subset of actual receipts, and replayed all 4,096 physical transitions. A first rover's real uplink through a partly unmapped ray left a listening rover unable to certify it, as expected. Unit fixtures also cover inaudible uplinks and exact packet contents recorded by a listening rover. [Independent receipt](private_replay.json)

Run from the research directory.

```powershell
python -m lunar.ship_radio --workers 4
python -m lunar.ship_radio_sweep --workers 4
python -m lunar.ship_radio_check
python -m pytest -q tests/test_ship_radio.py
```
