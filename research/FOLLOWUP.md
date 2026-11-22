# What helps a rover team finish its map?

**At 512 steps, the learned credit scheme improved how much of a large map reached the lander. Given more time, the choice of controller determined whether the last cells arrived.** Ten fresh training-seed pairs reproduced the large-grid coverage advantage. At an 8,192-step deadline, the planner-guided policy completed 500/500 missions and the original learned policy completed 0/500. An untrained controller using the same planner suggestions also finished all 100 of its missions, with a longer median time. [Follow-up report (PDF)](report/followup/rover-followup.pdf) · [Study protocol](EXTENSION_PROTOCOL.md)

The experiments use two mission scales. The base setting is 16×16 with 128 joint steps. The large setting is 64×64 with 512 joint steps unless a row specifies another deadline. **Area** is the fraction of target cells delivered to the lander, averaged over the mission clock. **Completion** requires every target. The original **full** policy uses blended per-rover deletion credit and discovery shaping. The **guided** policy learns to choose from frontier planners' primitive action suggestions and an eligible broadcast. Both use decentralized execution.

## Eight experiments

Watch one verified large-grid mission with both controllers side by side. At tick 1,234 the guided rovers had delivered all 3,476 target cells and the original rovers had delivered 1,877. The map was selected by the median successful finish for guided training seed 11. The other controller used the same terrain and random action draws. [Animated mission replay](results/extension/figures/endurance_map17_lander_coverage.gif) · [Replay verification](results/extension/figures/endurance_map17_lander_coverage.json)

| Experiment | What happened |
|---|---|
| 1. Switch from learned exploration to a frontier planner | On the base grid, validation selected a handoff after 16 ticks. It raised completion from 41.8% to 80.6%, a **38.8-point gain** with a 95% interval of 32.1 to 45.4. The planner alone completed 82.0%, while the handoff delivered more information early. On the large grid, the selected switch after 384 ticks changed area from 42.83% to 43.13%. [Handoff comparisons](results/extension/handoff/contrasts.csv) |
| 2. Learn which planner suggestion to follow | On the large grid, the guided actor's area was 37.31%, **4.27 points above** the nominal frontier planner and 2.04 above the validation-selected fixed threshold. The original full actor scored 42.83%. On the base grid, guided completion reached 89.9% versus 41.8% for the original full policy. [Paired effects](results/extension/hybrid/paired_effects.csv) |
| 3. Separate reading a peer map from uploading its discoveries | On the large grid, accepting peer-derived evidence at the lander raised full-policy area by **5.17 points** (4.52 to 5.90). Letting the actor read received information changed area by **0.31 points** (−0.53 to 1.27). On the base grid, both helped, by 2.88 and 2.17 points respectively. The scoring intervention holds rover links, packet exchange, acknowledgments and action masks fixed. [Transport study](results/extension/transport/README.md) |
| 4. Separate deletion credit from discovery shaping | In the large-grid 2×2 experiment, the average deletion-credit effect on area was **+2.08 points** (0.99 to 3.12), and the shaping effect was **+1.19** (0.17 to 2.32). The interaction was imprecise. Raising deletion credit from the 75% blend to 100% changed area by −0.67 points (−2.02 to 0.83). [Reward contrasts](results/extension/credit/sensitivity.csv) |
| 5. Vary team size under two resource limits | Increasing the full-policy team from two to five rovers on large maps **gained 17.86 area points** (16.46 to 19.32) at a fixed 480-tick clock. With 1,440 total rover actions available, it **lost 4.80 points** (3.44 to 6.06 lower). In the second comparison the two-rover team has 720 ticks and the five-rover team 288. Launch positions, sensor count and decision opportunities also change. [Team-size contrasts](results/extension/teams/contrasts.csv) |
| 6. Repeat the original large-grid comparison with new training seeds | All ten new pairs favored the full policy. Area was **42.22% versus 40.14%** for shared-reward MAPPO, a **2.08-point gain** (1.12 to 2.98, exact paired sign-flip $p=0.00195$). Final coverage increased 2.96 points (1.05 to 4.77). Every episode timed out at 512 steps. [Ten-pair replication](results/extension/replication/contrasts.csv) |
| 7. Extend a large mission to 8,192 ticks | Guided finished **500/500** by the long deadline with a pooled median of **1,191 ticks**. The Q32 frontier planner finished **69/100**, with a median of 2,093. The original full actor reached 94.85% mean final coverage and finished **0/500**. An exploratory control using the untrained nominal planner prior finished **100/100**, with median 1,996. Guided finished 851 ticks faster on average (748 to 956). [Endurance study and replay](results/extension/endurance/README.md) |
| 8. Test the 16-tick opening on another unseen suite | On 200 further base maps, using the original actor for 16 ticks and then the guided actor completed **91.8%** versus **37.6%** for the original actor alone, a **54.2-point gain** (48.4 to 59.9). Guided alone completed 90.1%. The handoff's 1.7-point completion advantage over guided alone had an interval of −1.4 to 4.9. Its area was 86.04% versus 82.54% for guided alone. [Dispatch contrasts](results/extension/dispatch/contrasts.csv) |

The first six experiments share 200 fresh maps per scale. The endurance and final handoff experiments each use a distinct holdout, with 100 large and 200 base maps respectively. All 700 additional maps were checked against prior splits. The endurance controls based on uniform proposals, the nominal prior and a high reporting threshold were added after the first guided endurance results. They are exploratory. Each 512-step and 8,192-step mission receives its own deadline at launch. Their first 512 actions can differ because both the neural policy and the planner can respond to the time remaining.

Intervals quoted above are paired 95% bootstrap intervals that independently resample the training seeds and the shared map IDs. Purely fixed controllers use a map interval when reported alone. The five original seed pairs and ten new replication pairs are analyzed separately. Each deployment has one stochastic action stream per map. Repeated ledger scores, shared controls and repeated terrain IDs make rows dependent. The reported transport effects concern the implemented lander rule and observation channels, and the reward effects concern the declared training recipe. Multiple follow-up comparisons are reported without a family-wide significance correction. [Machine-readable results](results/extension/) · [Frozen evaluation splits](data/extension/manifest.json)

## Reproduce and verify

Run these commands from the `research` directory after completing the environment setup. The original release supplies the frozen maps, checkpoints and training logs used by these follow-ups. For an independent rebuild, work in a fresh copy with the original study results and an empty `results/extension` directory. The 45 new training runs each use 1,048,576 joint steps. The PDF build requires pdfLaTeX. [Environment setup](README.md) · [Original research report](report/lunar-mapping.pdf)

```console
python -m pytest -q
python -m lunar.release
python -m lunar.extension_maps

python -m lunar.handoff validate
python -m lunar.handoff confirm
python -m lunar.handoff teams
python -m lunar.extension_analysis handoff teams

python -m lunar.hybrid_study static-validation
python -m lunar.hybrid_study train --workers 2
python -m lunar.hybrid_study confirm
python -m lunar.hybrid_study analyze

python -m lunar.transport
python -m lunar.transport --summarize
python -m lunar.credit_study plan
python -m lunar.credit_study train --workers 2
python -m lunar.credit_study seal
python -m lunar.credit_study confirm
python -m lunar.replication --workers 2
python -m lunar.extension_analysis replication

python -m lunar.endurance
python -m lunar.endurance --summarize
python -m lunar.endurance --trace
python -m lunar.endurance_animation
python -m lunar.dispatch plan
python -m lunar.dispatch run
python -m lunar.dispatch summarize

python -m lunar.extension_verify --write
python -m lunar.extension_verify
python -m lunar.followup_report
```

To check the archived release directly, run `python -m lunar.release` and `python -m lunar.extension_verify` against its existing inventories. The report command rebuilds numerical tables and figures from the archived CSVs and typesets the PDF. To regenerate only the plots, run `python -m lunar.followup_figures`. [Follow-up verification inventory](results/extension/verified.json)
