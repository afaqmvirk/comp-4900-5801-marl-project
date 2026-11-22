# Cooperative lunar mapping with MAPPO

Three rovers explore an occluded grid and transmit what they learn to a lander. This repository contains the simulator, learning code, independent replay checker, trained policies and held-out experiments for the COMP 4900 / COMP 5801 project.

**[One shared radio slot in the full mapping mission](research/SHARED_RADIO.md)** tests the learned protocol against tuned hand radios on fresh terrains. It also isolates which learned motor decisions bring additional terrain and high-value discoveries home by the deadline.

**[What the rovers learned](research/LEARNED_DECISIONS.md)** shows which movement and transmission decisions improved mapping on unseen terrain, and how scouts learned an exactly optimal one-bit relay protocol in a separate communication task.

Across 65 trained policies and 17,900 held-out episodes, the full reward improved average delivered coverage over a mission by 3.07 percentage points on 64×64 maps relative to shared-reward MAPPO (paired 95% seed interval 1.08 to 5.05). On the primary 16×16 task the gain was 0.31 points (−0.04 to 0.68). The frontier planner completed 81% of those missions, compared with 36.4% for the full learned policy.

**[Read the research report](research/report/lunar-mapping.pdf)** or [run a trained policy](research/README.md). The [experiment protocol](research/PROTOCOL.md), [methods](research/METHODS.md) and [machine-readable results](research/results/) accompany the report.

Eight follow-up experiments revisit the reward, radio links, planners and time budgets on 700 fresh maps. The [follow-up guide](research/FOLLOWUP.md) summarizes the findings and reproduction commands. The [follow-up report (PDF)](research/report/followup/rover-followup.pdf) includes the full comparisons.

The original [project proposal](proposal.tex) and [presentation](presentation/) are also available.
