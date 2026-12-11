# Difference-Reward MAPPO for Cooperative Lunar Mapping

COMP 4900 / COMP 5801 group project by Ian Abcarius, Afaq Virk and Raiqah Islam.

Three rovers explore an unknown lunar grid and must get what they find back to a fixed lander. A rover can move, turn or broadcast its map to teammates, who can relay it around obstacles. Only cells that reach the lander count. The [proposal](proposal.tex) ([PDF](output/pdf/proposal.pdf)) asks whether per-rover **difference credit with potential shaping** helps MAPPO compared with a shared team reward.

## Results

The final study runs the proposal's experiments with the changes the instructor's feedback asked for: shared-reward MAPPO as the main baseline, a single broadcast send, a shaping potential that drops only on delivery, hazards excluded from the mapping target, and completion measured on 32×32 maps. Every study was frozen before training.

- **Main study.** On 64×64 maps, per-rover difference credit delivered less area than the shared team reward: −2.05 coverage-AUC points with w = 0.75 (95% interval −2.70 to −1.36, 0 of 5 seeds ahead). Per-rover credit still beat the proposal's handwritten relay strategy by 15.9 points.
- **Addendum 1.** The result held with the tuned blend weight w = 0.5 (−0.93), the proposal's CNN actor (−1.30) and five rovers (−2.82).
- **Addendum 2.** Three times the training and twice the mission length still left per-rover credit 3.15 points behind at 512 ticks and 2.43 points behind at 1,024 ticks.
- **Addendum 3.** Removing the critic's 46 privileged inputs reversed the comparison: per-rover credit then led by 3.03 points (2.39 to 3.66, all five seeds).

These results are specific to this simulator and training budget. [PROPOSAL_ADHERENCE.md](research/PROPOSAL_ADHERENCE.md) maps each part of the proposal and the feedback to the experiment that answers it.

| Study | Result | Frozen protocol |
|---|---|---|
| Main study | [PROPOSAL_STUDY_RESULT.md](research/PROPOSAL_STUDY_RESULT.md) | [protocol](research/PROPOSAL_STUDY_PROTOCOL.md) |
| Addendum 1: tuned w, CNN actor, five rovers | [PROPOSAL_ADDENDUM_RESULT.md](research/PROPOSAL_ADDENDUM_RESULT.md) | [protocol](research/PROPOSAL_ADDENDUM_PROTOCOL.md) |
| Addendum 2: longer training and missions | [PROPOSAL_ADDENDUM2_RESULT.md](research/PROPOSAL_ADDENDUM2_RESULT.md) | [protocol](research/PROPOSAL_ADDENDUM2_PROTOCOL.md) |
| Addendum 3: critic without privileged inputs | [PROPOSAL_ADDENDUM3_RESULT.md](research/PROPOSAL_ADDENDUM3_RESULT.md) | [protocol](research/PROPOSAL_ADDENDUM3_PROTOCOL.md) |

**Original study.** Before the proposal study, an earlier study trained 65 policies with a 1M-step budget. On 64×64 maps, the full reward improved delivered coverage by 3.07 points over shared-reward MAPPO (1.08 to 5.05). The later, longer-trained proposal study did not reproduce this result. See the [report](research/report/lunar-mapping.pdf), [methods](research/METHODS.md) and [protocol](research/PROTOCOL.md).

## Repository layout

| Folder | Contents |
|---|---|
| [`research/`](research/) | Simulator (C++), MAPPO learner, experiments, trained checkpoints and all results. [How to run](research/README.md) |
| [`final-film/`](final-film/) | The proposal video and the final results video (Three.js). The final video replays real test missions. [How to run](final-film/README.md) |
| [`proposal.tex`](proposal.tex), [`output/pdf/`](output/pdf/) | Project proposal source and PDFs |
| [`recovered-local-work/`](recovered-local-work/) | Local video and planning tools, kept for reference |

Earlier side experiments are not part of the final project and were removed from this branch. They include the shipping "Lunar Survey" team, shared-radio slots, navigation decisions, fair and advantage re-tests and other follow-ups. They remain in git history at commit `3e7e734`.
