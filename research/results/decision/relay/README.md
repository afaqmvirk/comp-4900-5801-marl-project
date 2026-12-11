# Two scouts learn to arbitrate a science uplink

Ten independently trained scout pairs learned to use a single control bit to decide which science product should get the current relay window. They delivered **9.045 science units per pair of windows**, versus **8.846** for the best possible controller with a silent requester. The paired gain was **0.199 units** (95% interval 0.155–0.240), positive for all ten training seeds. Breaking the learned message link cost **0.387 units** (0.300–0.467). An exact hand-designed controller with the same one-bit allowance delivered **9.121 units**, exceeding the learners by **0.075** (0.036–0.118). The evidence supports learned cooperative signaling and quantifies the remaining opportunity for a controller with the exact mission model. [All paired contrasts](learned_minus.csv)

## A decision the scouts learned

Consider seed 71 in the higher-occlusion regime. The scout holding the grant has a five-unit product with a 45% chance of recovering it in the second window. The other scout privately observes its own product and sends one bit.

| Requester's private product | Learned bit | Grant holder's learned action | Expected science from that action |
|---|---:|---|---:|
| Five units, no later contact | 0 | Give the first window to the requester | 7.25 versus 5.00 if the holder kept it |
| Twelve units, 90% later contact | 1 | Keep the first window and defer the requester's larger product | 15.80 versus 14.25 if the holder gave it away |

The holder has identical local information in both cases until it receives the bit. The other scout has learned to distinguish circumstances where waiting is costly. The number assigned to each message is arbitrary and can reverse across seeds. Seed 71 recovered the exact optimal population return. Other seeds learned less effective conventions. [Learned sender and receiver tables](learned_codes.csv)

## Mission and learning

Two scouts each hold one science product at the start of a contact pair. A single relay can carry one product per window. The first window is clear for both scouts. Each privately observes its product's value (2, 5 or 12 units) and its own forecast for a usable second window (probability 0, 0.45 or 0.90). The control channel reliably carries one bit from the requester to the grant holder before window one. The holder chooses which scout sends first. The other product is delivered in window two if that scout's sampled contact succeeds. Otherwise it expires. The shared reward is the total value of products actually delivered.

The scouts alternate requester and grant-holder roles across 64 contact pairs per mission. Each pair has a public, equally likely terrain regime and conditionally independent private products and recovery chances. The two regimes change the frequency of high-value products and low-reliability contacts. They are synthetic scenario parameters. Independent contact pairs make this a cooperative contextual bandit with a two-window physical reward. The single-packet backlog, guaranteed first contact, reliable control bit and perfect knowledge of each scout's own forecast define the scope. This benchmark isolates allocation and message meaning from navigation, collision avoidance and path planning. [Frozen probabilities and protocol](protocol.json)

The two role policies are small lookup tables with 18 sender logits and 36 receiver logits. Both scouts execute the same role-specific policy. Teams train by sampling both local actions and applying joint REINFORCE updates to the realized team reward. A centralized training-only baseline estimates the expected return conditional on both private types. It uses outcomes from earlier batches. The gradient for each role uses its own log-probability and the same team advantage. Each seed trains for 1,200 updates of 2,048 contact pairs with Adam, learning rate 0.035. Every 100 updates, validation measures greedy deployment on the same 128 separate mission seeds. The best validation checkpoint is frozen before confirmation. There are no action labels, imitation targets or oracle gradients. [Training and observation model](../../../lunar/relay_assignment.py) · [Validation curves and checkpoints](runs/)

## Strong controls, ceilings and confirmation

A scout with product value $v$ and later recovery probability $q$ risks losing $v(1-q)$ by waiting. A coordinator that sees both scouts' forecasts gives the first slot to the one with the greater expected loss. A one-bit grant holder instead compares its private loss to the conditional mean requester loss given the bit and public regime. Enumerating all $2^9$ possible deterministic codes for nine private requester types, with the best response for each, yields the exact one-bit optimum. Randomizing a message or grant mixes deterministic actions and cannot improve the maximum expected return in this finite, cooperative game. The silent policy optimizes the same grant decision given only the public requester distribution. Separate controls search all codes restricted to private science value alone and to contact category alone.

| Controller or intervention | Held-out delivered science per pair |
|---|---:|
| Fixed time division, alternating first slot | 7.753 |
| Optimal silent requester | 8.846 |
| Optimal one-bit code based only on product value | 8.990 |
| Optimal one-bit code based only on recovery category | 8.980 |
| Jointly learned one-bit policies | **9.045** |
| Same learned receiver, unrelated same-regime sender bit | 8.659 |
| Both learned tables reset to their original random weights | 7.738 |
| Exact one-bit controller | **9.121** |
| Coordinator sees both scouts' forecasts | 9.179 |
| Coordinator also knows future contact realizations | 9.542 |

The learned policy gained 0.055 units over the best value-only code (0.012–0.095) and 0.065 over the best contact-only code (0.021–0.106). Those comparisons are secondary. The broken-link intervention replaces a bit with the learned sender's response to a fresh independent same-regime product. This preserves the conditional distribution of bits but severs their information about the actual requester's product. Its effect measures the trained receiver's reliance on meaningful messages. A receiver designed for silence makes a better decision than the same receiver acting on misleading bits. [Endpoint means](means.csv) · [Training-seed means](seed_means.csv)

The primary endpoint and policies were frozen after three development runs. Confirmation evaluated 2,048 fresh mission seeds with 64 pairs each, or 131,072 common contact opportunities per policy. Every method receives the same private products and potential contact outcomes. Ten new training seeds supply the learned policies and their matching reset and broken-link interventions. Confidence intervals resample the training seeds and the common mission IDs independently in 10,000 paired replicates. The primary exact two-sided sign-flip test over ten seed differences gives $p=0.001953$. The exact expected population optimum is 9.100873. Its realized score on the finite confirmation suite is 9.120583. [Development results](development.csv) · [Checkpoint seal](checkpoint_seal.json) · [Verification audit](audit.json)

## Reproduce

From the research directory, use the original project environment. The only training dependency for this experiment is NumPy. The confirmation array stores all eight endpoints by intervention, training seed and mission ID. Fixed controllers have one row group per mission. A separate verifier recomputes science lost and delivered, checks the saved summaries and intervals' point estimates, and retrains seed 71 to verify its selected weights. Tests independently integrate all possible link outcomes and verify the distributed optimum against a separate payoff enumeration. [Raw mission archive](mission_outcomes.npz) · [Tests](../../../tests/test_relay_assignment.py)

```console
python -m pytest tests/test_relay_assignment.py -q
python -m lunar.relay_assignment pilot
python -m lunar.relay_assignment plan
python -m lunar.relay_assignment train
python -m lunar.relay_assignment evaluate
python -m lunar.relay_assignment verify
```
