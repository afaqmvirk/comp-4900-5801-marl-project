# Learned one-bit radio scheduling

Eight independently initialized cross-entropy searches learned how to assign the physical shared data slot from completed 512-tick mapping missions. The requester sends a binary threshold decision. The holder chooses whether to grant the slot using its own priority score and the received bit. Both scores use a shared nonlinear basis of locally available backlog, priority points, contact history and time. A weak initialization prior favors large pending packets and direct contact. The outcome labels come exclusively from terrain and point-of-interest receipts at the lander.

Each seed evaluated 20 candidates per generation on the same 24 training maps and movement-action streams, for seven generations. Map samples and paired streams change between generations. The top five candidates update the mean and diagonal spread. Each generation contributes its best training candidate and updated search mean to a 48-map validation comparison. The highest average of final target coverage and final POI coverage wins within each seed. The first qualifying candidate breaks an exact tie. All eight seeds use the frozen seed-101 navigator throughout fitting and validation.

Run these commands from the research directory after installing the study dependencies.

```sh
python -m lunar.slot_learn train --workers 5
python -m lunar.slot_learn verify --replay
```

`from lunar.slot_learn import load_policy, SEEDS` loads each seed's selected encoder/receiver. The archive stores the generation number starting at zero. The training and validation outcome arrays have axes candidate, map and endpoint, with endpoint names in `protocol.json`. Each file includes every parameter vector, common map IDs and movement draw, selection rank, sampling distribution and both finalist vectors. The feature named `unsent_x_peer_only` in the parameter records is an indicator for a recent personal transmission (fewer than 16 ticks since send) while only a peer link is available. At mission startup, its age input is elapsed time.

The ledger covers 26,880 fitting missions, 5,376 validation missions and 384 independent validation replays. Changing the evaluation batch size from 96 lanes to 16 reproduced all eight archived endpoint columns on each selected seed's 48 maps. The mean selected validation coverage was 64.97% and mean POI coverage was 65.17%. These are model-selection measurements on the same validation maps and common random draw. Fresh-map performance is evaluated separately.
