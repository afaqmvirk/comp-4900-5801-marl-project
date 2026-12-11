# What the rovers learned with one shared radio slot

The one-bit protocol from the two-scout exercise ran end to end in the three-rover mapping mission. With the same navigation, its mean delivery by tick 512 was **2,239.8 distinct cells and 132.25 points of interest (POIs)**, compared with **2,277.2 cells and 134.45 POIs** for the best hand rule in the original validation contest. The four learned radio designs all fell short of that rule on both sample means. Their uncertainty intervals allow small differences in either direction. [Primary means](results/slot/analysis/radio/means.csv) · [Paired contrasts](results/slot/analysis/radio/contrasts.csv)

A radio trained directly from mapping outcomes learned to convey useful information. Across two independently generated sets of 192 fresh terrains, replacing that radio’s bit with a random bit drawn at its training-time rate cost **27.9 cells per mission**. The adjusted interval was 1.7 to 54.8 cells. The associated difference of 1.31 POIs had an interval of −0.38 to +3.03. Forcing the bit to zero instead cost **33.6 cells and 1.85 POIs**. Learning about a sender's private situation affected the amount of science that actually reached the lander. [Two-cohort analysis](results/slot/analysis/replication.csv)

The strongest evidence for state-dependent motor decisions came from changing one component in an otherwise identical system. Replacing a frequency-matched motor with the trained motor inside a fixed frontier-navigation rule delivered **108.7 additional cells and 6.71 additional POIs per mission**. All six training seeds improved on both outcomes. [Independent component study](results/slot/component/README.md)

![Paired changes in terrain and POI delivery for learned radio and navigation decisions](results/slot/analysis/findings.png)

## What counted as a discovery

Three rovers explored previously unseen 64×64 terrains for 512 ticks with the original sensors, obstacles, collisions, onboard maps and line-of-sight peer relays. Every eighth tick, one of two rotating invitees could broadcast its full map. A rover needed line of sight to a physical recipient and spent its motor action to transmit. A separate reliable control channel carried the reservation bit between the two invitees. An eligible rover with no competing invitee received the slot automatically. Both radio designs faced the same quota and eligibility rules. Under the hand rule the average mission used 46.5 of its 64 slots, and in 22.8 slots both invitees could send.

A delivered cell is a distinct surveyable cell in the lander’s map by tick 512. A delivered high-value discovery is a distinct POI in that map. Each mission’s denominator was its own count of target cells or POIs. Repeated packets and unsent local observations could not inflate either count. A changed grant can change a rover’s next position and later contacts, so the measurement includes those downstream effects. [Frozen mission and comparisons](SLOT_PROTOCOL.md) · [Independent geometry and packet replays](results/slot/receipts/radio.json)

## Head-to-head radios

The hand bank contained 313 payload, link and deadline rules. Twelve original validation maps screened the bank with a frozen motor navigator, and 21 finalists advanced to the other 36. The same rule, h252, won the joint score, terrain and POI validation rankings. The primary test crossed ten frozen navigators with two action draws on each of 192 fresh terrains. Each contrast used identical terrain, initial positions, available slots and random draws. [Hand contest](results/slot/hand/selected.json)

| Radio | Cells home | POIs home | Terrain delivered | POIs delivered |
|---|---:|---:|---:|---:|
| Hand rule h252 | 2,277.2 | 134.45 | 65.55% | 65.58% |
| Original learned bit, transferred | 2,239.8 | 132.25 | 64.47% | 64.51% |
| Learned from whole mapping missions, eight fits | 2,257.2 | 133.23 | 64.98% | 64.99% |
| Learned from alternate grants at the same contested slot | 2,267.5 | 133.53 | 65.27% | 65.14% |
| Learned adjustment to h252 | 2,271.2 | 134.03 | 65.38% | 65.38% |

Direct transfer used the first registered source fit, its final sender and receiver, and a fixed conversion of backlog and contact history to its original three-level inputs. The mapping-trained alternative branched a real training mission at each of 6,440 contested slots, awarded the slot to each rover in turn, then used which branch delivered more new science to learn a sender code and receiver decision table. Only personally observed features and one bit were available at deployment. The whole-mission optimizer and the hand-rule refinement used terminal lander receipts on training terrain. All four models were frozen before the primary confirmation and all eight whole-mission fits entered the mean. [Transfer definition](SLOT_PROTOCOL.md) · [Training from alternate grants](results/slot/forkfit/README.md) · [Whole-mission fits](results/slot/training/README.md)

The original bit trailed h252 by 1.08 percentage points on terrain (99.375% interval −2.33 to +0.16) and 1.07 points on POIs (−2.42 to +0.18). None of the four comparisons established joint superiority. On the separate 96-map stress cohort, doubling or halving the slot frequency also failed to establish a joint advantage. [Bandwidth results](results/slot/analysis/bandwidth/contrasts.csv)

### Could a different hand selection or an uninformative bit explain the result?

The learned sender table can be read directly. In the first half of the mission, a 1 meant **“I have a large pending payload and a direct link to the lander.”** In the second half, the same sender also used 1 for a large payload that could reach only a peer, or a medium payload with a recently reliable direct link. Payload size counted a pending cell once and gave an extra 12 units to a pending POI, with thresholds at 24 and 96. The receiver could grant or keep the slot depending on its own backlog and contact history. The three backlog bins and link categories were supplied to the model. The mission-phase-dependent assignment of bits and grants came from training. [Exact learned tables](results/slot/forkfit/coarse_16.json)

The second contest used all 313 hand designs with five different navigators. Seventeen finalists advanced to the 36 remaining validation maps. The simpler h063 won terrain, POIs and their mean. We then tested this winner, the original hand rule and the frozen mapping-trained radios on **another 192 maps** with ten navigators and two draws. The radio trained on alternate grants delivered **2,260.19 cells and 132.55 POIs**. The new hand winner delivered **2,259.44 and 132.58**. Paired 97.5% intervals on the differences were −27.47 to +30.20 cells and −1.87 to +1.91 POIs. The experiment establishes no practical superiority or formal equivalence margin. [Multi-navigator contest and fresh confirmation](results/slot/guard/README.md)

Both radio cohorts included silence, a rate-matched random-bit intervention, and the same h252 comparator for the radio trained on alternate grants. A secondary pooled analysis averaged the draws first, resampled the same ten navigator IDs jointly across cohorts, and resampled maps separately within each cohort. Its 99.167% intervals cover three comparisons and two endpoints using a Bonferroni adjustment. Forcing silence reduced terrain and POI delivery. Randomizing the bit while maintaining its *slot-specific training frequency* reduced terrain delivery. The pooled h252 comparison was −3.0 cells and −0.41 POIs, with intervals of −29.1 to +23.2 and −2.04 to +1.24. These results concern one frozen code and a reliable control channel. [Pooled analysis](results/slot/analysis/replication.csv)

## What changed when the rovers learned to move?

A separate 192-map cohort paired six independently trained navigators under the hand radio and under the transferred radio. With the hand scheduler, the trained motors delivered 2,225.2 cells and 131.0 POIs, compared with 1,393.2 cells and 81.7 POIs for action-frequency controls. The controls preserved each policy’s historical frequencies by mission phase, contact, radio availability and last failed forward move. The **832-cell and 49.3-POI gain** shows how much the finer state-dependent actions mattered in a closed-loop mission. A wholly hand-coded frontier planner reached 2,611.5 cells and 153.4 POIs on those maps. [Motion means](results/slot/analysis/motion/means.csv)

Fine-tuning the motor network on shared-slot delivery failed to improve both endpoints. Learning a gate between the original motor and a frontier planner added 313 cells and 17.4 POIs to the original motor, but landed 72.5 fewer cells and 5.28 fewer POIs than a validation-selected hand gate with the same two proposals. That hand gate also contains a trained motor. This motivated a cleaner component swap. [Matched motion contrasts](results/slot/analysis/motion/contrasts.csv)

On a **third, independent 192-map cohort**, the identical hand-designed gate with the learned motor reached **2,607.8 cells and 154.01 POIs**, versus **2,499.1 cells and 147.30 POIs** with its frequency-matched replacement. The paired improvements were **3.13 percentage points of terrain** (97.5% interval 1.80 to 4.46) and **3.27 points of POIs** (1.60 to 4.94). Pure frontier on these maps reached 2,550.0 cells and 152.17 POIs. The intervals for the learned combination versus pure frontier included zero on both outcomes. [Component means](results/slot/component/means.csv) · [Component contrasts](results/slot/component/contrasts.csv)

### Did actual training feedback improve frontier choices?

Six independently initialized frontier scorers learned to rank routes using their own map, unknown terrain ahead, rover roles, last known peer positions and the deadline. The intervention ran the same optimizer with the same initialization, perturbations and validation budget, replacing its training rankings with random rankings. On **384 newly generated maps** with the hand radio, the agents trained on real lander receipts delivered **274.7 more cells and 16.09 more POIs per mission** than this sham procedure. The 99.167% intervals were 9.9 to 654.4 cells and 0.74 to 37.79 POIs. The result also held with the transferred radio (+266.4 cells and +15.89 POIs). Five of six paired fits improved on both outcomes. [Survey protocol](SURVEY_PROTOCOL.md) · [Paired survey results](results/slot/survey/contrasts.csv)

With the hand scheduler, the trained frontier scorers averaged 5.3 fewer cells and 0.25 more POIs than the best of 80 hand priors using exactly the same routing code. They also trailed the original frontier planner by 63.6 cells and 3.85 POIs on average. This experiment demonstrates a causal contribution from training feedback within the search procedure. It did not deliver a better operational navigator than the original frontier. [Survey means](results/slot/survey/means.csv) · [Independent episode and uncertainty audit](results/slot/survey/audit/README.md)

### Could the rovers learn when to return to radio contact?

We also gave each rover a persistent option to stop exploring, follow a path through its own known terrain to a previously confirmed lander contact, and wait for its own upload acknowledgement. This adds commitment to the original frontier planner, which already turns home near the deadline. The same route and acknowledgement rules were available to 193 hand triggers, six trained variants, and six versions given shuffled training feedback. All 12 fitted variants fell back to the same hand trigger under the rule fixed before evaluation. Their trajectories were identical across 384 new terrains. With the hand radio they averaged **2,600.39 cells and 154.06 POIs**, compared with **2,600.71 cells and 154.05 POIs** for the original frontier. Small changes in this comparison belong to the hand return rule. [Deadline-return evidence and sensitivity](results/slot/banking/README.md)

Deploying the best nonzero correction from each fit as a separate sensitivity check also failed to move either endpoint above the hand rule. Under the primary radio the mean change was −0.99 cells and −0.07 POIs. An earlier cutoff for returning could spend exploration time without gaining an additional useful slot. The primary measurements show the original frontier and the final hand return trigger were already close on this terrain family. [Frozen nonzero alternatives](results/slot/banking/diagnostic/contrasts.csv)

## Next experiment

Retain the hand radio and the wholly scripted frontier as deployment benchmarks. Give both the learned and hand radios the same extra private feature: how much of the rover's pending map falls outside the regions covered by the last maps it received from its peers. Two rovers can each have a large backlog that largely duplicates the other's. A test of spatial overlap would let the one-bit protocol learn whether an invitation is worth using for *new* science. Freeze both designs on existing training terrain, then compare terminal lander counts on a new terrain cohort, with both reliable and intermittent control-bit delivery.

## Reproduction

From the research directory, use Python 3.12, a C++17 compiler and the dependencies in requirements.txt. The native wrappers compile into a temporary cache. The commands below operate on the released evidence. The protocol, fixed source policy, selected checkpoints and all raw per-map receipts are included.

```sh
python -m pytest -q
python -m lunar.slot_results
python -m lunar.slot_receipts verify
python -m lunar.slot_guard verify
python -m lunar.slot_component verify
python -m lunar.slot_pool
python -m lunar.slot_survey verify
python -m lunar.slot_survey_check
python -m lunar.slot_banking_study verify
python -m lunar.slot_banking_diagnostic verify
python -m lunar.slot_plot
```

To regenerate the primary raw episodes in an independent checkout, keep the archived terrain and fit artifacts, move the three cohort folders out of results/slot/episodes, then run each cohort. The runner rechecks input and model seals, writes one group atomically and resumes missing groups. Recalculate the comparisons with the final command.

```sh
python -m lunar.slot_study run radio --workers 6
python -m lunar.slot_study run motion --workers 4
python -m lunar.slot_study run bandwidth --workers 3
python -m lunar.slot_results --write
```

The three primary cohorts contain 116,160 mission rows on 480 different terrains. Across all seven independently generated terrain suites, the archive contains **183,936 held-out evaluation rows on 1,632 different maps**. That row count includes repeated deployments of policies with identical behavior. Confidence intervals treat map, navigator and (where applicable) fitted policy as separate crossed sources of variation. Repeated action draws are averaged within the same map and policies. The training interventions use original training and validation terrain only, followed by locked runs on independently generated terrain. All conclusions concern these simulated three-rover missions, sensors and channel assumptions.
