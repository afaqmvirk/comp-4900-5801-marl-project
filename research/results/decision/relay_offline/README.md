# A learned relay protocol with an exact optimality certificate

**All ten independently trained teams learned an optimal decentralized one-bit allocation protocol.** Each final team attained an exact population return of **9.1008728625 science units per contact pair**. The certificate checks every possible assignment of one-bit messages to private observations and the best receiver action for each message. All ten teams also matched the reference allocation on every one of the 162 positive-probability combinations of public regime and private scout states. [Integer certificate](certificate.json) · [Every seed and budget](certificates.csv)

On 2,048 fresh missions the learned policy delivered **9.10394** science units per pair, versus **8.82542** for the best possible silent-requester policy. The paired advantage was **0.27853** (95% crossed seed/mission interval 0.26706–0.28992). Replacing the requester's bit with the bit from an unrelated same-regime scout cost **0.57378** (0.56033–0.58723). The analytical one-bit solver makes the same decisions and received exactly the same science on each held-out mission. [Paired outcomes](holdout.csv)

## What the team learns

Two scouts each have one product and share two relay windows. Both can reach the first window. Only one can use it. A deferred scout may recover its product in the second window. Each scout privately sees its own product value and recovery category. Both see a public terrain regime. The requester sends one bit, then the holder selects who transmits first using only its own observation, the public regime and that bit. Roles alternate. Each trial renews both products, so this is a cooperative contextual-bandit task with a physical two-window payoff. [Mission specification](../relay/README.md)

The learned tables make a concrete trade-off in the higher-occlusion regime. Suppose the holder has a five-unit product with a 45% chance of later recovery. If the requester's own five-unit product would expire, the holder gives it the first window, yielding expected science of 7.25. If the requester instead has a twelve-unit product with a 90% chance of recovery, the holder keeps the first window, yielding 15.80. The sender conveys the change in priority with one bit. The holder's own observation is identical in both cases.

## Learning from randomized logged decisions

Each training record contains five fields: public regime, two opaque private-state IDs, one independent fair first-slot assignment and the scalar science actually delivered. The simulator samples the future contact outcome of the scout actually deferred. A lossless frequency table retains the number of times each complete record occurred for every training budget. The archive also includes a SHA-256 digest of the original ordered record stream. The fitting function receives this histogram alone.

For each joint private state, public regime and first-slot action, the fitter estimates return by averaging the observed rewards for that action. It weights states by their frequencies in the log. For each candidate sender code it sums the estimated returns over requester states yielding the same bit. The receiver selects the empirically better first-slot assignment for its own state and received bit. The sender code with the greatest resulting empirical team score wins. An unobserved action uses the pooled observed reward mean; a state with zero observations has zero empirical weight. No action labels are used. The closed-form utility, true type frequencies and rewards for unrealized actions are available only to the data generator or the evaluator. [Fitter, logging policy and evaluator](../../../lunar/relay_offline.py)

There are 18 sender bits and 36 grant decisions in the deployed tables. The fitter estimates 324 state-action means and 162 state frequencies centrally. A binary label swap gives the same physical policy when the receiver's columns swap too, so fitting can fix the first sender symbol and compare 256 sender codes per regime. The deployed rovers retain just their two local tables. The earlier joint REINFORCE study sampled the agents' own actions and updated stochastic parameters from shared reward. The offline experiment uses randomized data and optimizes empirical local decision tables directly. The earlier gradient learner reached the population optimum for one of ten training seeds. [Earlier gradient study](../relay/README.md)

## Sample budget

Four development seeds informed the final budget. The confirmation protocol fixed five nested prefixes, ten new training seeds and 2,048 new mission seeds before fitting any confirmation policy. Each prefix of a seed reuses the actual logging records already available at the smaller budgets.

| Randomized contacts per training seed | Exactly optimal teams | Mean science lost relative to the population optimum |
|---:|---:|---:|
| 4,096 | 2/10 | 0.026611 |
| 16,384 | 7/10 | 0.005423 |
| 65,536 | 10/10 | 0 |
| 262,144 | 10/10 | 0 |
| 1,048,576 (primary) | 10/10 | 0 |

The earliest **tested** budget at which all ten fits were optimal was 65,536 logged contacts. These observations give an empirical learning curve for this distribution. The primary result uses the frozen 1,048,576-contact budget. [Budget curve](budget_curve.csv) · [Development runs](development.csv) · [Frozen protocol](protocol.json)

## Why the certificate is stronger than a simulation tie

For evaluation, let $w_i$ denote the value of scout $i$'s product and $q_i$ its recovery probability. If the requester $A$ receives the first slot, expected science is $w_A+q_Bw_B$. If the holder $B$ keeps it, expected science is $w_B+q_Aw_A$. For each terrain regime the evaluator enumerates **all 512** possible one-bit encodings of the requester's nine private states. Given one encoding, each of the receiver's 18 observable information states has only two possible grants. Taking the better weighted payoff independently in each state gives that encoding's maximum. Taking the maximum over encodings gives the deterministic decentralized optimum. Randomized actions mix the same attainable payoffs. Independent renewal across pairs makes the bound applicable across a mission as well.

The evaluator performs this computation with integer probability weights. The optimum has numerator **182,017,457,250** and common denominator **20,000,000,000**. Every final policy has precisely that numerator. Reversing both signal labels, choosing either action at an exact tie or changing an unreachable response leaves a policy's certified value invariant. Each regime has two maximizing sender encodings, which are label reversals. Tests exercise label reversals and changes to unreachable receiver actions. [Per-policy integer numerators](certificates.csv) · [Independent checks](../../../tests/test_relay_offline.py)

The certificate concerns this specific mission law, reliable one-bit channel, finite private states and two-window objective. The exact hand solution ties the learned result when the mission law is known. A coordinator with both scouts' private forecasts obtained 9.15812 units on the same holdout, illustrating the cost of the communication constraint. The finite holdout mean can exceed the population expectation because the realized products and contacts vary.

## Reproduce

From the research directory, run the following commands. The verifier reconstructs every factual log from its training seed, checks the stream and checkpoint hashes, refits all 50 policies, rederives the exact population bound and independently checks each learned holdout score as offered science minus expired science. The raw holdout file stores a mission axis for each learned, reference and broken-message condition. [Sealed training archives](runs/) · [Checkpoint manifest](seal.csv) · [Per-mission outcomes](missions.npz)

```console
python -m pytest tests/test_relay_offline.py -q
python -m lunar.relay_offline pilot
python -m lunar.relay_offline plan
python -m lunar.relay_offline train
python -m lunar.relay_offline evaluate
python -m lunar.relay_offline verify
```
