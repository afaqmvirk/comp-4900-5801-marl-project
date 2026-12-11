# Can the 64×64 mission finish with a longer deadline?

Three rovers explored 100 fresh 64×64 maps drawn independently of the original study and the 200-map confirmation suite. The original full-reward actor, the Q32 frontier planner and the guided actor were selected before observing the endurance outcomes. Both learned controllers use five frozen training seeds each. Every controller also launched separately on the same terrain with a 512-step deadline. The action draw for each map uses entropy 102227 and the map index. [Follow-up protocol](../../../EXTENSION_PROTOCOL.md)

**The guided actor finished all 500 long-deadline missions.** Its pooled median was 1,191 ticks. The untrained nominal prior also finished all 100 of its missions, with a median of 1,996. The learned actor's clearest advantage over this control was speed. Its mean completion time was 851 ticks shorter, with a paired seed-and-map 95% interval of 748 to 956 ticks faster. At 2,048 ticks, the guided actor had finished 99.8% of missions and the prior had finished 50%. [Paired contrasts](contrasts.csv)

| Controller | Complete by 1,024 | By 2,048 | By 4,096 | By 8,192 | Median completion tick | Mean final coverage |
|---|---:|---:|---:|---:|---:|---:|
| Original full actor | 0% | 0% | 0% | 0/500 | Unreached | 94.85% |
| Q32 frontier | 2% | 46% | 63% | 69/100 | 2,093 | 92.98% |
| Guided actor | 16.8% | 99.8% | 100% | 500/500 | 1,191 | 100% |
| Uniform eligible actions | 0% | 0% | 22% | 75/100 | 6,299 | 98.64% |
| Untrained nominal prior | 0% | 50% | 100% | 100/100 | 1,996 | 100% |
| Q128 frontier | 15% | 67% | 67% | 74/100 | 1,349 | 92.88% |

No controller completed a mission by step 512. The original full actor reached at least 99% coverage in 20.4% of its long missions, while every one of its 500 rollouts still had at least one missing target at the deadline. Q128 reached its median completion 744 ticks earlier than Q32, but a quarter of its missions were still incomplete at the end. Percentages for trained actors represent five deployments per terrain. The 100 distinct terrains are shared by all controllers. [All curves and intervals](curves.csv)

## What the time axis means

A mission launched with a deadline of 8,192 steps continues from its own current positions and accumulated maps at every reported tick. The policy sees the elapsed fraction of the announced horizon, and the planner uses the time remaining when deciding to return and report. A 512-step prefix of this mission can therefore differ from a mission launched with a 512-step deadline. The independent short launches measure that difference with identical action draws through tick 512. [Prefix curves](curves.csv) · [Matched contrasts](contrasts.csv)

Each raw row gives the first actual step at which the lander received at least 90%, 95%, 99% or 100% of targets. An empty time and its matching censoring flag record a threshold still unreached at the deadline. Coverage area is the mean post-step delivered fraction over the stated prefix. Completed episodes carry full coverage to the end of that prefix. With a single administrative censoring time, the Kaplan–Meier median is the earliest observed event time at which at least half the cohort has reached the threshold. An empty median means fewer than half reached the threshold. The restricted mean counts the actual completion step or the observation limit for an unfinished mission. The summary includes medians within each training seed and pooled descriptive medians. [Milestones](milestones.csv) · [Raw missions](raw/)

The post-observation controls were added after the first two guided checkpoints finished every mission on this suite. They test three alternatives already defined by the short-mission study. The first samples uniformly among distinct available frontier-proposed actions and an eligible broadcast. The second uses the same support and weights the nominal planner action by $e^{1.5}$. The third uses a deterministic frontier planner with a fixed payload threshold of 128. All three share the same maps, deadlines and draw protocol. Interpretation of these controls is exploratory. The measured completion times apply to the evaluated controllers and terrains.

The released representative trace uses the lower-median successful completion time for guided seed 11, breaking ties by map ID. On endurance map 17 the lander received every target after 1,234 steps, including 941 targets whose final uploaders had learned them through peers. The independent geometry and packet checker replayed every action and reconciled all thirteen final metrics with that map's archived evaluation row. [Compressed raw trace](guided_median_success.json.gz) · [Verification record](guided_trace_verification.json)

To reproduce the experiments from the research directory, run `python -m lunar.endurance`, then `python -m lunar.endurance --summarize` and `python -m lunar.endurance --trace`. [Experiment runner](../../../lunar/endurance.py) · [Tests](../../../tests/test_endurance.py)
