# Experiment protocol

## Question and endpoints

With the same mission objective, observation interface, action space and number of joint environment steps, does a rover-specific delivery credit plus discovery shaping improve the lander's mapping performance over shared-reward MAPPO?

The primary endpoint is delivered-coverage area. Compute the fraction of target cells delivered after each joint step, average across the common time limit, and carry complete coverage forward after early completion. This rewards both extent and speed and remains informative when few maps finish. The primary comparison is full minus shared on three rovers, 16×16, horizon 128. Completion within the time limit, censored time-to-completion, final coverage, POI delivery, overlap, useful sends and relay-dependent cells are secondary. Undelivered POIs receive time T. Also test the original 64×64, 512-step proposal setting and report it separately.

## Comparisons and evaluation

- On the base grid, train the four combinations of difference credit and shaping. Add flat-cell MAPPO, full-reward IPPO, lander-only training and free automatic broadcast training. Use the same actor interface across team sizes, with no ID. This makes a separate no-ID ablation redundant.
- On the original grid, train full, shared, flat and lander-only policies, with a frontier planner and random action policy as controls. Use five common training seeds (11, 22, 33, 44, 55) per learned condition.
- Each training scale has 1,024 frozen training and 48 validation maps. The baseline frontier payload threshold is selected separately at each scale for maximum mean validation coverage area among 4, 12 and 32 cells. Ties prefer the smaller threshold. Select learned checkpoints by validation coverage area. No return from testing to tuning.
- Evaluate on the same 100 held-out maps per condition. Use the trained stochastic policy, fixed per-map uniform random streams (seed entropy 81041 and the map index), and one rollout per map per checkpoint. The fixed streams pair deployments across methods. For a changed team size the shape of the draws changes. Repeatability here is conditional on the frozen maps and draws.
- Transfer the 16×16 full and shared checkpoints to 12×12 and 24×24 (128 steps), 64×64 (512 steps), 8% and 25% hazards, and teams of 2, 4 and 5. For the same base maps, remove peer communication at deployment, conceal received map/peer information only from the actor, and cap radio distance at 6 cells. The training-only credit calculator and lander remain physical in the observation-only intervention.
- Report each seed average over its 100 maps. Compute paired differences by identical training seed and map. Use a 95% percentile bootstrap over training seeds (enumerate all 5⁵ resamples for five seeds). For hand-coded controllers, uncertainty is over maps and seeded action streams, with 10,000 map resamples. Five seeds give limited power. Exploratory contrasts and transfer results do not receive multiplicity-adjusted significance claims.
- Preserve every map and checkpoint, all evaluation rows and seed aggregates. Store a full-policy trace from training seed 11 on its median-coverage-area test map and its lowest-coverage-area test map. Ties resolve by map index. Release real positions, actions and cumulative metrics, with the map and stochastic draw seed.

## Calibration and compute

Calibration uses only training and validation data. Before held-out evaluation, record the fixed run budgets and any calibration choice in the experiment configuration. Each joint step advances the entire team once. All methods at a given scale receive equal training budgets. A poor outcome is a result, including cases in which the handwritten strategy performs best.
