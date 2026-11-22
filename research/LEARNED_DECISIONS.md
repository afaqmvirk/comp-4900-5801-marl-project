# What the rovers learned

**The rovers learned when to turn, drive forward and transmit. Those decisions increased the amount of terrain information that reached the lander early.** On 256 unseen 64×64 maps, the trained policy delivered **41.38%** of the map on average over the 512-step mission clock. A controller that copied its action frequencies reached **23.81%**. The best separately tuned hand rule reached **37.72%**. All ten independent training runs beat both controls. This test uses the original rover environment, sensors, radios, and mission deadline. [Protocol](DECISION_PROTOCOL.md) · [Paired results](results/decision/contrasts.csv)

![Measured mission coverage and matched rover choices](results/decision/figures/learned-movement.png)

The left panel uses new terrain and two action draws per map. The error bars are crossed 95% bootstrap intervals over terrain and training seeds. The right panel queries both policies on identical observations from trained trajectories on the original validation maps. A motor decision is a turn or a forward move. Known obstructions include hazards, the lander and the grid boundary. [Behavior measurements](results/decision/behavior/summary.csv)

## Which decisions mattered?

At each tick, we split the policy into two decisions. First, what probability does the rover assign to broadcasting? Second, if it moves, what probabilities does it assign to driving forward, turning left and turning right? The control copies a particular trained rover's action probabilities from 128 training maps. It retains the mission phase, radio availability, direct lander contact and recent forward failure. It acts using the same four legal actions. We switched each trained decision back on separately and let the resulting team drive itself on the same fresh maps.

| Controller at 512 steps | Average delivered map |
|---|---:|
| Same network before training | 8.65% |
| Copy the trained action frequencies | 23.81% |
| Restore trained broadcast decisions only | 25.80% |
| Restore trained motor decisions only | 39.02% |
| Restore both trained decisions | 41.38% |
| Best hand rule selected for this deadline | 37.72% |

Restoring just movement gained **15.21 percentage points** [14.52, 15.95]. Restoring just broadcasting gained **1.99 points** [1.70, 2.29]. Restoring both gained **17.57 points** [16.79, 18.38]. Their interaction was 0.36 points [−0.20, 0.93]. Each conditional gain was positive for all ten trained teams. The full learned policy beat the best hand rule by **3.66 points** [2.74, 4.60] and ended with 65.95% final coverage, compared with 64.21% for the hand rule. No team finished a nominal mission in 512 ticks. [Seed-level effects](results/decision/seed_effects.csv) · [Action-draw replications](results/decision/draw_effects.csv)

A direct observation makes the learned behavior visible. Overall, trained and frequency-matched controllers chose forward for 86.3% and 86.2% of motor decisions. When the cell ahead was known to be blocked, forward probability fell to **7.7%** for the trained controller and stayed at **81.1%** for the copied frequencies. With a direct link to the lander, the trained probability of broadcasting rose from **11.6% with an empty backlog to 52.0% with at least 12 pending entries**. The control moved from 22.2% to 25.4%. These are queries on the same 737,280 rover observations, including 17,292 with a known obstruction ahead. The movement intervention measures the combined value of the trained movement decisions. The matched-state probe illustrates one such decision. [Per-map behavior](results/decision/behavior/map_bins.csv)

## Did the movement result travel?

The policies trained at a nominal 15% hazard density. On two more sets of 128 unseen maps each, the average coverage gain over copied action frequencies was **19.21 points** [17.92, 20.54] at 8% requested hazards and **10.72 points** [9.73, 11.75] at 25%. The learned team beat the strongest hand rule by 1.62 points on sparse terrain and trailed it by 1.61 points on dense terrain. Using early delivered coverage as the mission objective matters. At 512 ticks the hand rule had the higher final coverage on both transfer suites. [Terrain results](results/decision/terrain/README.md)

## What happened with time to finish a large map?

The earlier long missions suggested that training might be essential to choosing among frontier proposals. We retrained eight guided policies from scratch, gave every team an announced 2,048-step deadline, and tuned 164 hand-rule candidates on separate validation terrain. Completion rose from **50.07% before training to 99.27% after training**. Copying the trained action frequencies conditional on the suggested moves, radio availability and elapsed time already achieved 98.58%. The full guided policies took 1,242 steps on average, charging unfinished missions the full 2,048. A fixed reporting threshold completed 75.00%, and an adaptive hand rule completed 78.52%.

The strongest validation strategy was a stochastic rule that weighted three planner suggestions and gave extra weight to forward moves and broadcasts. It finished **100%** of its held-out missions in a mean **1,121 steps**. The search uncovered a simpler, faster finisher. The positive result in the original 512-step mission concerns learned movement without planner suggestions. [Long-clock selection](results/decision/baselines/selected.json) · [All navigation results](results/decision/summary.csv)

## Could a team learn the best possible radio decision?

We built a separate communication task small enough to solve exactly. Two scouts each hold a science product. One product can go through a relay immediately. The other must wait for a second contact that may fail. Each scout knows the value of its own product and its chance of later contact. One scout can send a single bit. Its teammate must use that bit and its own private information to allocate the immediate slot.

We collected encounters where a fair coin allocated the first slot. For each encounter the learner received the two private training observations, the actual allocation and the single science reward that resulted. It used those factual outcomes to fit the sender's one-bit code and the receiver's decisions. At deployment neither scout sees the other's private observations. No urgency formula or optimal action label was provided to the fitter.

At 4,096 training encounters **2 of 10** independent teams had learned an optimal protocol. At 16,384 it was **7 of 10**. By 65,536 it was **10 of 10**, and all remained optimal at both larger registered budgets. An independent calculation used the true mission probabilities to check every possible one-bit code and the receiver's best response. Every final learned policy made an optimal allocation in all **162 possible situations**. On 2,048 fresh missions it delivered **9.104 science units per opportunity**, against **8.825** for the mathematically best silent controller. The gain was 0.279 [0.267, 0.290]. A central dispatcher given both scouts' private information scored 9.158. The certificate applies to the stated one-bit mission.

On those missions, one learned bit recovered about **84% of the extra science available to a dispatcher with both private forecasts**, measured from the silent controller. The scouts learned the cost of making a product wait. For example, a five-unit product with no later contact can deserve the slot ahead of a twelve-unit product that is 90% likely to get another chance. A separate experiment used policy-gradient training from a shared reward. All ten of those teams also beat optimal silence, and one reached the one-bit optimum. [Exact certificate and learning curve](results/decision/relay_offline/README.md) · [Policy-gradient study and worked decision](results/decision/relay/README.md)

![Number of teams learning an optimal one-bit protocol at each training budget](results/decision/figures/learned-one-bit.png)

## Next steps for the project

1. **Demonstrate the learned motion decision.** Show the trained and frequency-matched controllers on the same map with the same clock, followed by the held-out movement and radio substitutions. The obstacle example explains the 512-step result in a way a learning curve alone cannot.
2. **Bring the learned radio decision into the full mapping world.** Let only one rover transmit per contact window and let unsent map patches wait for later contact. Compare the learned request/grant policy, silence, a fixed uplink schedule and an explicit urgency rule; measure unique terrain and science value received by the lander.
3. **Test transfer before training again.** Freeze the one-bit policy and vary outage rates, payload values and terrain density on disjoint maps. Compare timing and delivered coverage against the hand rules under each condition. This would show when the acquired protocol transfers and when retraining helps.

## Design and reproduction

The eight new guided fits used untouched training code and the original training and validation terrain. Every selected actor was paired with its actual step-zero weights. The ten primitive actors were all models in the previously specified seed replication. Their reconstructed initial weights reproduced their logged validation results. At each deadline we searched 164 hand-rule candidates on validation terrain using the endpoint for that deadline. Test terrains were excluded from controller fitting, calibration, checkpoint choice and baseline selection. Two paired action streams per nominal terrain were averaged before uncertainty estimation. The terrain-transfer and relay studies used separate held-out draws. Intervals are per comparison. [Baseline choices at 512 steps](results/decision/baselines_short/selected.json) · [Choices at 2,048 steps](results/decision/baselines/selected.json) · [Navigation seal](results/decision/navigation_seal.json)

Run the following from the research directory after completing the existing Python and compiler setup. The first two commands audit archived evidence and regenerate the navigation figure.

```console
python -m lunar.decision_results
python -m lunar.decision_figure
python -m lunar.decision_terrain verify
python -m lunar.decision_replay
python -m lunar.relay_assignment verify
python -m lunar.relay_offline verify
```

To refit and evaluate navigation from scratch, use a separate checkout with the historical study artifacts available and a fresh results/decision directory. Run one confirmation command for both clocks. The released guided checkpoints reproduced their original validation coverage on both Windows and Linux. Fresh initialization can differ slightly across numerical libraries, so a fresh fit produces its own evidence seal. [Environment setup](README.md)

```console
python -m lunar.decision_maps
python -m lunar.decision_train train --workers 4
python -m lunar.decision_baselines --horizon 512 --workers 2
python -m lunar.decision_baselines --horizon 2048 --workers 2
python -m lunar.decision_experiment short-frontier
python -m lunar.decision_experiment calibrate --workers 4
python -m lunar.decision_experiment seal
python -m lunar.decision_experiment confirm --workers 4
python -m lunar.decision_results --write
python -m lunar.decision_behavior
python -m lunar.decision_terrain run --workers 3
python -m lunar.decision_figure
```
