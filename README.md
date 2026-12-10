# Lunar Survey

Three rovers share one radio slot every eight steps. They have 512 steps to explore a 64 × 64 lunar terrain and get each discovery back to their lander. Only the first receipt of each terrain cell or high-value discovery counts.

On **768 unseen standard missions**, the released team delivered **96.4% of the terrain and 96.5% of high-value discoveries** to the lander. It beat the strongest historical frontier team on every map, averaging **694 extra cells and 40 extra discoveries** by the deadline. The rovers divide the terrain at launch and use their own observations to switch routes when obstacles accumulate.

![The historical and released teams exploring the first held-out field terrain](research/results/ship/field/demo/mission.gif)

[Download the standalone mission replay](research/results/ship/field/demo/mission.html?raw=1) · [Try a new terrain](research/README.md#run-the-shipping-mission) · [Read the release results](research/FIELD_RESULT.md)

## Proposal study and instructor feedback

The proposal-completion study runs the experiments in the [project proposal](proposal.tex), with the changes the instructor's feedback asked for:

- shared-reward MAPPO as the main baseline;
- a single broadcast send;
- a shaping potential that drops only on delivery;
- hazards excluded from the mapping target;
- completion measured on 32×32 maps.

Its addendum tunes the blend weight w, repeats the comparison with the proposal's CNN actor, and trains and tests with five rovers. Both protocols were frozen before training.

Per-rover difference credit with shaping did not beat the shared team reward. On 64×64 maps it delivered less area in every version tested: −2.05 points with w = 0.75, −0.93 with the tuned w = 0.5, −1.30 with the CNN actor and −2.82 with five rovers. It beat the proposal's handwritten relay strategy by 15.9 points.

Two follow-up addenda tested longer budgets and the centralized critic's privileged inputs. Tripling training and doubling the 64×64 mission deadline still left per-rover credit behind shared reward by 3.15 coverage-AUC points at 512 ticks and 2.43 points at 1,024 ticks; neither learned team completed any held-out map at the longer deadline. Removing the critic's 46 privileged inputs reversed the comparison: per-rover credit led shared reward by 3.03 points (95% interval 2.39–3.66, all five seeds). These results are specific to this simulator and training budget.

- [Study results](research/PROPOSAL_STUDY_RESULT.md) and [protocol](research/PROPOSAL_STUDY_PROTOCOL.md)
- [Addendum results](research/PROPOSAL_ADDENDUM_RESULT.md) and [protocol](research/PROPOSAL_ADDENDUM_PROTOCOL.md)
- [Longer training and mission results](research/PROPOSAL_ADDENDUM2_RESULT.md) and [protocol](research/PROPOSAL_ADDENDUM2_PROTOCOL.md)
- [Critic-input results](research/PROPOSAL_ADDENDUM3_RESULT.md) and [protocol](research/PROPOSAL_ADDENDUM3_PROTOCOL.md)
- [What the proposal and the feedback asked for, and where it was answered](research/PROPOSAL_ADHERENCE.md)
- [Final results video](final-film/FINAL-FILM.md), with replays of real test missions

Three earlier frozen re-tests compare learned teams with the strongest hand rule: the [fair re-test](research/FAIR_RESULT.md), the [same re-test with four times the training](research/FAIR_LONG_RESULT.md) and the [learning-advantage confirmation](research/ADVANTAGE_RESULT.md).

## Earlier experiments

This repository contains the simulator, learning code, independent replay checker, trained policies and held-out experiments for the COMP 4900 / COMP 5801 project.

**[One shared radio slot in the full mapping mission](research/SHARED_RADIO.md)** tests the learned protocol against tuned hand radios on fresh terrains. It also isolates which learned motor decisions bring additional terrain and high-value discoveries home by the deadline.

**[What the rovers learned](research/LEARNED_DECISIONS.md)** shows which movement and transmission decisions improved mapping on unseen terrain, and how scouts learned an exactly optimal one-bit relay protocol in a separate communication task.

Across 65 trained policies and 17,900 held-out episodes, the full reward improved average delivered coverage over a mission by 3.07 percentage points on 64×64 maps relative to shared-reward MAPPO (paired 95% seed interval 1.08 to 5.05). On the primary 16×16 task the gain was 0.31 points (−0.04 to 0.68). The frontier planner completed 81% of those missions, compared with 36.4% for the full learned policy. The later proposal study (above) found the opposite on 64×64 maps: shared-reward MAPPO delivered 2.05 points more area than the full reward.

**[Read the research report](research/report/lunar-mapping.pdf)** or [run a trained policy](research/README.md). The [experiment protocol](research/PROTOCOL.md), [methods](research/METHODS.md) and [machine-readable results](research/results/) accompany the report.

Eight follow-up experiments revisit the reward, radio links, planners and time budgets on 700 fresh maps. The [follow-up guide](research/FOLLOWUP.md) summarizes the findings and reproduction commands. The [follow-up report (PDF)](research/report/followup/rover-followup.pdf) includes the full comparisons.

The original [project proposal](proposal.tex) and [presentation](presentation/) are also available.
