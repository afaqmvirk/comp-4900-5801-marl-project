# Follow-up study protocol

The first study found higher delivered-coverage area for the full policy on the large grid, but poor completion relative to a frontier planner on the small grid. These findings motivated six further experiments. Use the original 1,024 training maps and 48 validation maps at each scale for development. Confirmation uses 200 fresh maps per scale, checked for duplicates against all previous splits. All controllers use the same per-map action streams within a comparison (entropy 993017 and map index). The paired training seeds are 11, 22, 33, 44, 55. Previously published checkpoints are frozen.

## 1. Can two controllers finish what one started?

Evaluate the original full policy and the original frontier planner, plus switches from learned actions to frontier actions at 12.5%, 25%, 50%, and 75% of elapsed mission time. Also try a decentralized, irreversible per-rover switch when its private map covers 65%, 80%, or 90% of the bounded grid. Each rover keeps its accumulated map across a switch. Pick one switch per scale using validation scores pooled across the original five seeds. On the base grid select by mission completion first, coverage area second; on the large grid select by area first, final coverage second. Include the unswitched controls, the validation-selected strategy, and its reverse (swap the controllers at the same trigger) on confirmation. The primary comparison is the base-grid completion change against learned-only; evaluate the performance against the planner and report the area cost or gain as well. Fixed planner reporting thresholds stay at Q=12 (base) and Q=32 (large). Validation uses action entropy 1729, as in the original study.

## 2. Does learning add value to planner-proposed moves?

Train the shared-reward actor to choose among distinct frontier-proposed primitive actions from three Q thresholds (4, the nominal scale threshold, and 128), plus broadcast whenever available. Use a fixed prior favoring the nominal planner action. Compare against the nominal frontier planner, a uniform choice among eligible primitive actions, and the untrained prior. Train five new seeds per scale, with 1,048,576 joint steps per run. Choose each actor using validation area. The primary comparison is guided vs. nominal frontier area on the large grid. Report base completion and performance relative to the original learned policy as secondary comparisons.

## 3. Do peer maps help decisions, delivery, or both?

Cross actor access to peer map information (visible/hidden) with lander acceptance of peer-derived terrain (all cells/personally sensed by the final uploader). Peer links, send masks and upload acknowledgments follow the normal protocol. Keep the normal and restricted lander ledgers on the same trajectories up to their own termination. Evaluate frozen full and shared actors at both scales. Measure the coverage-area effect of restricting transport while both actors can see peer maps, the separate effect of hiding information, and the interaction. These are interventions on specific simulator mechanisms.

## 4. Which reward term explains the large-grid gain?

Fill the missing 64×64 reward-factorial cells by training difference-only and shaping-only actors. Train an additional shaped learner with 100% deletion marginal reward (baseline full uses 75%). All 15 new fits have the original optimizer, 1,048,576 joint steps and eight validation checkpoints. Include the original shared and full policies. The confirmatory endpoint is the main effect of deletion credit on delivered-coverage area, averaged over the shaping factor. Also report shaping, interaction, full minus shared and pure minus blended credit.

## 5. Is an extra rover worth more than extra time?

Deploy the original full actors and the nominal frontier planner with 2, 3, 4 and 5 rovers. Compare a fixed clock (120 base ticks, 480 large ticks) with a fixed maximum team action budget (360 and 1,440 total rover actions). The latter gives 2/3/4/5 rovers 180/120/90/72 ticks on base and 720/480/360/288 ticks on large. Both regimes coincide at three rovers. The primary comparison is five minus two rovers at fixed total budget on large-grid area. Compare with the fixed-clock change, during which adding rovers also increases total action capacity. Keep the original decentralized weights, map allocation and scale-specific Q. Team size changes the launch cells, sensor count, initial information and deployment distribution. Early completion can save actions.

## 6. Does the original large-grid result survive new training seeds?

Independently retrain both original large-grid algorithms from scratch at seeds 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010. Use identical optimizer settings, training/validation pools, 1,048,576 joint steps, and validation-only checkpoint choice. Evaluate on the 200 new 64×64 confirmation maps. The primary contrast is full minus shared on coverage area for these ten new pairs only; report a crossed map-and-seed bootstrap, a paired sign-flip test, the number of seed wins, final coverage and completion. Keep the original five seed pairs out of this replication estimate.

Team-size comparisons draw a five-rover vector at each map tick, then take the active rover slots. This preserves the common random sequence for a rover that appears in both team sizes. The first pass with team-width random arrays was archived locally before analysis and excluded from the reported estimates.

## Further exploration on a separate 100-map suite

The 512-step large-grid experiments prompted a separate question: how much terrain can each policy finish if allowed to keep working? Before inspecting endurance results we fixed a new 100-map 64×64 suite (split 7333), a separate action draw seed (102227), and a deployment deadline of 8,192. Evaluate the original full actors, Q32 frontier, and the new planner-guided actors across their preselected checkpoints. Record completion probability and coverage at ticks 512, 1,024, 2,048, 4,096 and 8,192, with first passage for 90%, 95%, 99% and 100%. These are prefixes of long-deadline deployments. Compare separately against short-deadline deployments if run. A rover sees its own deadline; extrapolation can change behaviour. The held-out endurance set is distinct from training, validation, earlier tests, and both 200-map confirmation sets.

## Following up the selected 16-tick handoff on 200 further unseen maps

The original validation search selected 16 ticks under the full actor before turning the base mission over to the planner. Confirmation showed strong completion gains over learned-only. Before deploying on the next suite, freeze seven 128-tick controllers: full, fixed Q12 frontier, planner-guided, full for 16 ticks then frontier, frontier for 112 ticks then full for 16, random eligible actions for 16 then frontier, and full for 16 then guided. The final combination uses two pretrained policies. Freeze the 200 new 16×16 maps (split 7349) and new action stream (284119). The primary contrast is full-then-guided vs. full on completion. Compare with guided alone and area, and compare early learned ticks with late learned ticks and random opening ticks. A mission ending before the late switch uses fewer learned ticks. All arms and losses are included. This follow-up is reported separately from the suite that prompted it.

## Additional endurance controls

High completion in the first guided endurance checkpoints prompted three control arms on that same 100-map suite. Use the already-defined untrained uniform and nominal-prior distributions over eligible planner suggestions and broadcasts, plus the fixed Q128 frontier planner, at both announced deadlines. Keep their results labeled as exploratory and compare speed as well as eventual completion. These controls distinguish the contribution of constrained action support from learned action selection.

## Reporting

Report all study families and controls, including losses. Summaries average paired map outcomes within each training seed. Seed-bootstrap intervals condition on the map suite. For the main comparisons also resample shared map IDs and seed IDs independently while preserving pairings. A no-learning fixed controller gets a map-based interval when reported alone. Effects are percentage-point differences unless a metric is in cells or steps. The one-rollout-per-map design and five training seeds limit precision. Multiple follow-ups motivated by the first study are presented as such.
