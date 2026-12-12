# Difference-Reward MAPPO for Credit Assignment in Cooperative Lunar Mapping

**We trained a team of simulated lunar rovers with MAPPO to explore unknown terrain and radio their maps back to a lander, and tested whether rewarding each rover for its own contribution helps the team learn.**

Afaq Virk · Ian Abcarius · Raiqah Islam<br>
COMP 4900 / COMP 5801 Project Report · Carleton University · December 2026

[Original proposal (PDF)](output/pdf/proposal.pdf) · [Research code and results](research/) · [How to reproduce](#7-code-and-reproduction) · [Presentation videos](final-film/) · [Final slides][slides] · [Attribution](#8-team-and-attribution)

![A held-out test mission at step 512: the hand-written relay heuristic (left) and our learned MAPPO team (right) on the same 64 × 64 map](report/figures/fig01-test-episode.jpg)
*Figure 1. One held-out test mission, replayed from the real run. Left: our hand-written relay strategy. Right: a MAPPO team trained with our credit-assignment reward. Lit squares are terrain the lander has received. Dark blocks are hazards and the bright dots are points of interest.*

---

## Abstract

A team of small rovers exploring around a lunar lander has to keep balancing three options: keep exploring, drive back to report, or hand its map to a teammate who is closer to home. Only information that actually reaches the lander counts, and it often arrives long after it was discovered, carried there by a different rover's transmission. That makes this a hard multi-agent credit assignment problem. We built a grid-world simulator with line-of-sight sensing and radio relays and trained the rovers with multi-agent PPO (MAPPO). We proposed a per-rover reward that combines *difference rewards*, computed exactly by replaying each step with one rover's contribution removed, with *potential-based shaping* that pays for a discovery when it happens instead of when it is delivered.

MAPPO clearly learned to explore and report as a team. Starting from primitive actions, it beat our hand-written frontier-and-relay strategy by a wide margin across map sizes, hazard densities and team sizes. Relays between rovers, an explicit map memory and a convolutional encoder all made a measurable difference. Our credit-assignment idea did not hold up. Early experiments with about one million training steps per run showed a modest gain on large maps, and that gain held when we repeated it with ten new seeds. In our final pre-registered study, with eight times as much training, the same reward performed about two points *worse* than a plain shared team reward, and every robustness check pointed the same way. The reward helped only when we removed the centralized critic. Our reading is that the critic was already doing much of the credit assignment. We also found that learned teams rarely finish large maps, because they leave small pockets of terrain that no rover ever sees. Two lessons stand out: short pilots can mislead, and committing to the analysis before looking at the test data is what let us trust a negative result.

---

## 1. Introduction

The project started with NASA JPL's CADRE mission, which sends a few small rovers to explore cooperatively around a lunar lander [1]. When we read about it, the point that stuck with us was that finding something is only half the job. A discovery is useless to the mission until it makes it back to the lander. A rover that has wandered behind a crater rim has lost its line of sight home. It can keep exploring and risk never reporting, spend time driving back, or pass its map to a teammate that can still reach the lander. A good team would split up the terrain, form relay chains when needed, and only transmit when someone useful is listening.

Our course focuses on cooperative multi-agent reinforcement learning (MARL), and this mission makes one of the field's central problems unusually visible: **credit assignment**. The team is rewarded when the lander receives new map cells. That can be hundreds of steps after a rover found them, and the action that triggers the reward is often another rover's broadcast. With a single shared team reward, every rover gets the same signal whether it found the cell, relayed it, or sat idle. It seemed natural that telling each rover what *it* contributed would make learning easier, and the multi-rover literature gave us a ready-made tool for doing that [4].

We set out to answer two questions:

1. **Can MARL learn to explore and report as a team** from primitive actions (turn, move, broadcast), in a partially observable world where hazards block both sight and radio?
2. **Do difference rewards and potential-based shaping improve that learning** compared with giving every rover the same team reward?

In our proposal we predicted that the per-rover reward would lower overlap between rovers, produce better-timed broadcasts, deliver the map sooner, and help more as the team grew.

This report follows the whole research path: the proposal, the simulator, the calibration problems that changed our design, a first round of experiments, a set of follow-up investigations, and a final pre-registered study. The short version is that the answer to the first question is yes and the answer to the second, in the form we tested, is no. The longer version includes the moment our own pilot study pointed in the wrong direction, which turned out to be the most useful thing we learned.

## 2. Background

**Decentralized partially observable control.** Each rover acts on its own local history but shares the team's goal, so the task is a decentralized partially observable Markov decision process (Dec-POMDP) [2]. A common way to train agents for such tasks is *centralized training with decentralized execution* (CTDE). During training, a critic may look at global information. At deployment, each agent acts only on what it observes.

**MAPPO.** Yu et al. showed that PPO [8], with parameters shared across agents and a centralized value function, is a surprisingly strong and simple baseline for cooperative MARL [7]. We chose MAPPO because it is the standard on-policy CTDE method, one shared network can control any number of rovers, and it makes it easy to give each agent its own reward while leaving everything else fixed. Its sibling IPPO, in which each agent's critic sees only local information, is known to be competitive on some benchmarks [10]. We used it as an ablation.

**Difference rewards.** Agogino and Tumer studied a multi-rover domain in which rovers observe points of interest. They showed that paying agent $i$ its *difference reward* $D_i = G(z) - G(z_{-i})$, the part of the team score that would disappear without it, filters out the noise from other agents' actions while still pointing at the team objective [4]. Their domain is the closest existing environment to ours. However, it has no lander, no communication and no relays, so we could not reuse it directly.

**Potential-based shaping.** Adding $F = \gamma\Phi(s') - \Phi(s)$ to a reward leaves the optimal policy unchanged [11]. In multi-agent settings it leaves the Nash equilibria unchanged [5], and it has been combined with difference rewards before [6]. We used it to pay rovers for discoveries at the moment they make them.

**Other credit-assignment methods.** Value-decomposition methods such as VDN and QMIX [12, 13] and COMA's learned counterfactual baseline [14] approach the same problem from the learning side rather than the reward side. We listed them as fallbacks. We focused on a reward-level change because it was the cleanest thing to isolate in a matched experiment. As it turned out, the centralized critic in MAPPO is itself a form of learned credit assignment, and that mattered a lot (Section 5.6).

**Learned communication and classical exploration.** In most learned-communication work the agents also learn what to say [3]. To keep the problem manageable, we fixed the message content (a rover always sends its whole map) and only learned *when* to send. The classical way to explore unknown space is frontier-based exploration: drive toward the boundary between known and unknown cells [9]. It is strong and easy to interpret, so we turned it into our main hand-written baseline. We did not simply use it as the solution because it needs hand-tuned reporting thresholds for every map size and does not learn the tradeoff between exploring and reporting. We wanted to know whether learning could do better. (It is still very hard to beat when it comes to finishing the map, as Section 5.7 shows.)

## 3. Model

### 3.1 Environment

The world is a square grid of free terrain, hazards (about 15% of cells, in clustered "walls" and "crater rims") and points of interest (POIs, about 5% of cells, also clustered), with a single lander. By default three rovers start next to the lander. A generator builds maps from smoothed noise and rejects maps with unreachable regions. Before any training, we froze separate pools of training (1,024), validation (48) and held-out test maps and checked them for duplicates.

<table>
<tr><td width="50%">

**Sensing.** A rover sees its own cell and a forward 90° cone up to four cells deep. Hazards block line of sight, but the first hazard on a line is still visible. Positions are known exactly.

**Actions.** Each step, every rover chooses *turn left*, *turn right*, *forward* or *broadcast*. A forward move fails, while still using up the step, if the target cell is a hazard, the lander, off the grid, or contested by another rover.

</td><td>

**Radio.** A broadcast sends the rover's entire internal map to every teammate and the lander it has a clear line of sight to. There is no distance limit. Broadcasting costs the rover its move for that step. Receivers merge the map at the end of the step, so a map can hop rover → rover → lander, one hop per step. Broadcasting is masked out when nobody is reachable.

**Memory.** Each rover keeps an internal map of everything it has seen or received, plus a record of which cells it personally uploaded to the lander.

</td></tr>
</table>

An episode ends when the lander's map covers every reachable target cell $U$, or when the time limit $T$ runs out. Our main large setting is 64 × 64 with $T = 512$. We also used a smaller grid for questions about completing the map (Section 4.2).

### 3.2 Shared team objective

Let $C_t$ be the target cells the lander receives for the first time at step $t$. Every rover receives the same shared reward:

$$
r_t = \sum_{c \in C_t}\Big[\,1 + 0.05\big(1 - \tfrac{t}{T}\big) + 5\cdot\mathrm{POI}(c)\Big] \;+\; 0.1\,|U|\cdot\mathbf 1[\text{map complete}]
$$

Each new cell is worth one point, cells delivered earlier earn a small bonus, POIs are worth extra, and finishing the map earns a bonus proportional to the map's size. The task is a Dec-POMDP. Each rover's internal map acts as an explicit belief state, so the policy does not have to reconstruct the map from raw observations.

### 3.3 Our method, part 1: difference rewards ("who earned it?")

For each rover $i$ and step $t$, the simulator replays the episode's message history with everything rover $i$ observed and every packet it sent or received removed. The other rovers keep their actual movements and send times, and their packets are rebuilt from what they would still have known. The difference reward is the value of the cells in $C_t$ that the lander would no longer have, plus the completion bonus if removing $i$ would have prevented completion:

$$
D_{i,t} = G_t(z) - G_t(z_{-i})
$$

To make this exact and cheap, the simulator keeps a "shadow" lander map for each removed rover and updates all of them every step. This gives the behaviour we wanted. An idle rover, a rover re-mapping known ground, and a useless broadcast all earn zero. A scout and an indispensable relay rover *both* earn full credit for the cells they delivered together. One property needs care: if two independent routes could each have delivered a cell, removing either one changes nothing, so *neither* rover gets credit for it. For that reason we blend the difference reward with the shared reward: $(1-w)\,r_t + w\,D_{i,t}$. We used $w = 0.75$ and later swept it.

### 3.4 Our method, part 2: discovery shaping ("when was it earned?")

The team reward only arrives on delivery, so we added a shaping term that rewards discovery right away. Each rover's potential is a quarter of the value of the cells it knows about that the lander does not have yet:

$$
\Phi_i(s) = 0.25\sum_{c\,\in\,\text{known}_i \setminus \text{lander}} \big(1 + 5\cdot \mathrm{POI}(c)\big), \qquad F_{i,t} = \gamma\,\Phi_i(s_t) - \Phi_i(s_{t-1}), \quad \Phi_i = 0 \text{ at the end.}
$$

A rover is paid a little as soon as it sees something new. That payment is taken back when the lander receives the cell, at which point the team reward pays out. Our first version of this rule had a subtle bug in its incentives. When rover 1 handed its map to rover 2, rover 1's potential dropped, so **relaying was penalized**, which is exactly the behaviour we wanted to encourage. We revised the rule so that a sender keeps its potential until the lander actually receives the cells (Figure 2, right). The full per-rover training reward is

$$
r_{i,t} = 0.25\,r_t + 0.75\,D_{i,t} + F_{i,t}.
$$

![Left: difference reward example. Right: the original and revised shaping rule](report/figures/fig02-credit-and-shaping.png)
*Figure 2. Left: difference rewards on a small example. Two rovers that were each essential to a delivery receive full credit, and a rover whose removal changes nothing receives zero. Right: under our original shaping rule, rover R1 lost its discovery bonus (−7.3) the moment it relayed to R2. The revised rule holds the bonus until the lander receives the cells.*

### 3.5 Learning algorithm

We train with MAPPO under CTDE.

- **Actor (used at deployment).** One network shared by all rovers, with **no rover ID**, so the same weights can run a team of two to five rovers. Its input is 96 hand-built features summarizing the rover's own map: a pooled 9 × 9 crop around the rover, a coarse 3 × 3 summary of the whole map, and the rover's own state (pose, direction to the lander, who it can currently reach, how much undelivered map it is carrying, and so on). A two-layer, 64-unit tanh MLP outputs a distribution over the four actions. In the final study the actor also received the moves suggested by three frontier planners with different reporting thresholds, and learned how much weight to give them. We also tested a CNN version that replaces the 96 features with two small convolutional encoders (a 17 × 17 local crop and a 16 × 16 whole-map thumbnail).
- **Centralized critic (training only).** It sees the actor's inputs plus 46 privileged features (true hazard density, the whole team's knowledge, the lander's map, coverage, distances) and estimates rover $i$'s own return.
- **Optimization.** PPO with 64 parallel episodes, 32-step rollouts, GAE ($\gamma = 0.99$, $\lambda = 0.95$), clipping at 0.2, Adam at $5\times10^{-4}$ and minibatches of 1,024 rover transitions. Our first round trained each run for about 1 M environment steps. The final study used about 8.4 M, with learning-rate and entropy decay. During training we scored checkpoints on validation maps and kept the best one.

### 3.6 Baselines and variants

| Comparison | What changes | What it tells us |
|---|---|---|
| **Shared-reward MAPPO** (main baseline) | Every rover gets $r_t$ | Same objective, no credit assignment. Isolates our idea. |
| Flat-reward MAPPO | Every rover gets $\lvert C_t\rvert$ | The proposal's original baseline. Tests the objective itself. |
| Difference only / shaping only | One component at a time (2 × 2) | Which component matters |
| IPPO | Critic loses its 46 privileged inputs | Role of the centralized critic |
| Lander-only radio | No rover-to-rover relays | Value of relaying |
| Automatic broadcast | Every rover sends every step, for free | Upper bound on smarter send timing |
| Current view + GRU | No accumulated map, recurrent memory instead | Value of explicit map memory |
| Relay heuristic | Frontier exploration. Send to the lander or to a teammate closer to it, and drive home if the backlog grows too large. | The hand-written strategy from our proposal |
| Tuned heuristic | A stronger hand-tuned planner, added after the proposal; in the final study's frozen protocol as a reference, with no predictions | Strongest non-learning comparison |
| Random | Uniform over legal actions | Floor |

**Changes since the proposal.** (1) We switched the main baseline from flat reward to the shared team reward. Both MAPPO variants then optimize the same objective, so any gap comes from credit assignment rather than from a different goal. (2) We replaced addressed sends ("send to rover $j$") with a single broadcast action. This keeps the action space the same for any team size. (3) At first we used pooled features instead of the proposed CNN because they were faster and easier to inspect. The CNN came back in the final study. (4) We changed the primary metric, as explained next.

### 3.7 How we measure success

Our primary metric is **coverage AUC**: the fraction of target cells the lander has after each step, averaged over the whole episode, with full coverage carried forward if the map is finished early. It rewards both *how much* is delivered and *how soon*. We also report completion rate, final coverage, overlap (cells seen by two or more rovers), the share of broadcasts that delivered something new, and the share of cells that arrived through a relay.

Every method is trained with at least five seeds and evaluated on the *same* held-out maps with the *same* random action streams, so comparisons are paired. We report 95% bootstrap confidence intervals over seeds (and maps where relevant). Before any test map was opened, we froze the protocol: maps, budgets, checkpoint rule and comparisons.

## 4. Getting the setup right

### 4.1 Building a simulator we could trust

The simulator is written in C++ for speed and wrapped in Python, which let us run 64 episodes in parallel per learner. Computing difference rewards exactly in a world with multi-hop relays turned out to be the trickiest part of the whole project. Redundant routes, simultaneous packets and the completion bonus all needed careful handling. We dealt with this in two ways:

- **Unit tests** that compare the simulator's difference rewards against relay paths enumerated by hand, covering redundant deliveries, indispensable hops and completion bonuses. Other tests check that the discounted shaping sum telescopes correctly and that the collision and corner-occlusion rules behave as intended.
- **An independent replay checker**: a separate, pure-Python reimplementation of the rules. It reads saved maps and actions and re-derives every pose, every message and every coverage value. We also confirmed that re-running a full training run reproduced it byte for byte.

This investment paid off. Whenever a result looked strange later on, we could rule out a simulator bug quickly.

### 4.2 The original task was too hard to finish

Our proposal used *time to complete the map* as the main metric. Calibration on validation maps showed this would not work. A frontier planner finished 42 of 48 small (16 × 16) missions but **0 of 48** at 64 × 64 within 512 steps. If no method ever finishes, every method scores "512 steps", and large differences in how much map reached the lander become ties. We therefore (a) switched to coverage AUC as the primary metric and (b) used a smaller grid, 16 × 16 in the first round and 32 × 32 in the final study, for questions about finishing. Short calibration runs also showed that MAPPO could learn from primitive actions at both sizes, so we did not need the macro-action fallback from our proposal.

## 5. Experiments

### 5.1 First round: about 1 M steps per run

The first matched study trained 65 policies (five seeds for each learned variant in Section 3.6) and evaluated them on 100 held-out maps per setting, about 18,000 test episodes in total.

| Method | 16 × 16 AUC | 16 × 16 finished | 64 × 64 AUC |
|---|---:|---:|---:|
| MAPPO, difference + shaping (ours) | 0.849 | 36% | **0.433** |
| MAPPO, shared reward | 0.846 | 44% | 0.402 |
| MAPPO, flat reward | 0.842 | 41% | 0.419 |
| MAPPO, lander-only radio | 0.833 | 36% | 0.413 |
| Frontier planner | 0.799 | **81%** | 0.339 |
| Random | 0.494 | 0% | 0.088 |

![Validation learning curves from the first round](report/figures/fig03-pilot-learning-curves.png)
*Figure 3. First-round learning curves on validation maps (mean of five seeds). All three reward designs learn quickly. On the 64 × 64 grid, difference + shaping stays slightly ahead.*

Three things stood out:

- **MAPPO learned.** On both grids it delivered more of the map sooner than the frontier planner, and far more than random.
- **The learned teams didn't finish.** The planner completed 81% of small missions, compared with roughly 40% for the learned teams. The learned rovers were fast early but often left a small gap at the deadline.
- **Our reward looked promising on large maps.** On 16 × 16 the gain was tiny and not significant. On 64 × 64 it was about three points of coverage AUC, and all five seeds favoured it. Hiding received maps from the actor, or switching off relays, lowered performance, so the rovers were genuinely using each other's messages. Replacing the map memory with a recurrent network that sees only the current view was much worse. Free automatic broadcasting did best of all, which showed there was still room to improve *when* rovers send.

One warning sign in hindsight: on the small grid, the difference-reward component *lowered* completion rate. With five seeds it was easy to read that as noise.

### 5.2 Follow-ups: does the gain hold up, and why don't learned teams finish?

Sections 5.2–5.4 describe exploratory side studies. To keep this branch focused on the final study, their code and results were removed from it. They are preserved at commit [`3e7e734`][history].

We ran eight follow-up experiments on 700 freshly generated maps ([details][followup]).

- **Replication.** We retrained both methods from scratch with **ten new pairs of seeds** on the 64 × 64 grid. All ten favoured our reward, by about two points. A 2 × 2 study on the large grid suggested that both the difference reward and the shaping term contributed. At this point we were fairly convinced the effect was real.
- **Finishing.** Handing control from the learned policy to the frontier planner after the first few steps nearly doubled small-grid completion. A *planner-guided* actor, which learns to choose among frontier planners' suggested moves, did even better. In very long missions (8,192 steps), the planner-guided policy finished **every** map, while the original learned policy finished **none**, even though it eventually reached about 95% coverage (Figure 4). An *untrained* policy given the same suggestions also finished, just more slowly. The suggestions supply the ability to finish, and training makes the team faster.
- **Team size.** At a fixed deadline, five rovers easily beat two. With the same total number of rover-actions, though, two rovers running for longer beat five rovers running for a shorter time. More rovers are not free.

![Completion over time in long missions](report/figures/fig04-long-missions.png)
*Figure 4. Share of 64 × 64 missions completed when given 8,192 steps. The planner-guided MAPPO team finishes every mission, while the original learned policy (dotted, flat at 0) never does.*

### 5.3 What did the rovers actually learn?

We worried that a trained policy might just be learning good *action frequencies* ("drive forward most of the time") rather than reacting to what it sees. To test this, we built a control that copies each trained policy's action rates, conditioned on mission phase, radio availability and whether its last move failed, and runs it on the same fresh maps ([details][learned]).

The trained policies delivered far more of the map than their frequency-matched copies (Figure 5). When we put back only the trained *movement* decisions, most of the gap closed. Putting back only the trained *broadcast* decisions helped a little. The behaviour is easy to see once you look for it. When the cell ahead is known to be blocked, the trained policy almost never drives forward, while the copy keeps bumping into the obstacle. With a direct link to the lander and a large backlog, the trained policy becomes much more likely to broadcast.

![What reached the lander, and when rovers drove forward](report/figures/fig05-learned-decisions.png)
*Figure 5. Left: map delivered by the trained policy, its frequency-matched copy, and copies with only the trained radio or movement decisions restored. Right: how often each one drives forward, overall and when an obstacle is known to be directly ahead.*

**A side study on learned communication.** We also built a small relay task, two scouts and a single bit, that is small enough to solve exactly. Every training run eventually learned a provably optimal one-bit protocol. Moved into the full mapping mission with a shared radio slot, the learned bit still carried useful information (replacing it with a random bit cost terrain), but it did not beat a well-chosen hand-written scheduling rule ([details][radio]).

### 5.4 A detour: building the best team we could field

Partway through, we asked a practical question: what is the best team we can deploy under a stricter radio, with one shared upload slot every eight steps? Combining a hand-designed split of the terrain with route settings tuned from mission outcomes delivered about 96% of the map on hundreds of unseen maps, compared with about 76% for our best earlier team ([details][field]). Learning's own contribution on top of the hand-designed structure was small but measurable. The lesson was that, for this problem, good structure such as dividing up the terrain mattered more than fine-tuning behaviour with learning. This detour taught us a lot but took time away from the credit-assignment question, so we leave the details to the linked write-up.

### 5.5 Final study: pre-registered, with eight times the training

Full results, frozen protocols and independent audits: [main study](research/PROPOSAL_STUDY_RESULT.md) ([protocol](research/PROPOSAL_STUDY_PROTOCOL.md)), [addendum 1](research/PROPOSAL_ADDENDUM_RESULT.md) (tuned $w$, CNN actor, five rovers), [addendum 2](research/PROPOSAL_ADDENDUM2_RESULT.md) (longer training and missions) and [addendum 3](research/PROPOSAL_ADDENDUM3_RESULT.md) (critic inputs, Section 5.6). [PROPOSAL_ADHERENCE.md](research/PROPOSAL_ADHERENCE.md) maps every part of the proposal and the instructor's feedback to the experiment that answers it.

About 1 M steps is a small budget for MAPPO. Before the final presentation we wanted to confirm our main claim properly, so we committed to the whole design before seeing any results:

- about **8.4 M steps** per run, five seeds per configuration;
- 1,024 training maps, 48 validation maps, and **256 fresh test maps generated after the plan was fixed**;
- coverage AUC on 64 × 64 (512 steps) as the primary result, and completion on 32 × 32;
- the planner-guided actor inputs from Section 5.2, with both MLP and CNN actors.

**Question 1, whether MAPPO learns to explore and report, got a clear yes.** Validation coverage AUC rose from 27% for the untrained policy to more than 50% for every reward design (Figure 6). On test maps, MAPPO beat the relay heuristic from our proposal by about 16 points of coverage AUC on 64 × 64 (51.3 vs 35.4) and completed more 32 × 32 maps (91% vs 82%). The margin held, at roughly 10 to 17 points, for dense and sparse hazards, for smaller and larger maps, and for teams of two to five rovers (Figure 10).

![Final study training curves](report/figures/fig06-final-training-curves.png)
*Figure 6. Final-study learning curves (validation maps, five seeds each). All three rewards learn quickly. Our reward (blue) ends slightly below the shared and flat rewards.*

**Question 2, whether difference rewards and shaping help, came out the opposite of what we predicted.** On the 256 test maps our reward scored about **two points lower** than the shared team reward (51.3 vs 53.4, 95% CI roughly −2.7 to −1.4), and lower than the flat reward too. None of our five seeds scored above either baseline's mean (Figure 7). On 32 × 32, a 2 × 2 study separated the two components. Shaping was roughly neutral. The difference reward lowered completion by about four and a half points and made episodes about 30 steps longer.

![Final pre-registered result: coverage AUC by reward](report/figures/fig07-final-main-result.png)
*Figure 7. The pre-registered main comparison. Difference rewards + shaping (ours) score below both the shared team reward and the flat reward.*

We did not want to accept this without checking, so we ran a set of follow-up checks. **Every one pointed the same way**:

- **Weight $w$.** Tuning it on validation maps picked $w = 0.5$, but that was still worse than the shared reward on test maps.
- **CNN actor.** The CNN improved every reward design. Ours still came last.
- **Bigger teams.** The proposal predicted our advantage would *grow* with team size. Instead the gap widened in the other direction as rovers were added, and training with five rovers did not change that.
- **Three times the training (about 25 M steps).** Both methods improved, the gap grew to about three points, and none of our five seeds scored above the shared reward's mean.
- **Longer episodes.** At 1,024 steps the result was the same.

![Pilot versus final study](report/figures/fig08-pilot-vs-final.png)
*Figure 8. Our reward minus the shared reward on 64 × 64 coverage AUC. The roughly 1 M-step pilot showed a clear gain. The pre-registered 8.4 M-step study showed a clear loss.*

### 5.6 The one place it helped: without a centralized critic

The only setting where our reward helped was **IPPO**, where the critic loses its 46 privileged inputs (Figure 9). Without those inputs, the shared-reward team dropped by more than five points, while our reward barely moved. Our reward then came out about three points *ahead* (+3.03, 95% CI +2.39 to +3.66), and all five of our seeds scored above the shared reward's mean.

![With and without the centralized critic's privileged inputs](report/figures/fig09-centralized-critic.png)
*Figure 9. Removing the critic's privileged inputs badly hurts the shared reward but barely affects ours, which reverses the comparison.*

Our best explanation is that **a centralized critic already does much of the credit assignment** for a shared reward. It can see who is carrying what, who can reach whom, and what the lander already has, so its advantage estimates already separate useful actions from useless ones. Our hand-computed credit helps when the critic cannot do that. When the critic can, the extra signal seems to get in the way. This also fits the pilot result. Early in training, while the critic is still poor, the per-rover signal is useful. Once the critic is good, it adds bias. The difference reward measures necessity *on the trajectory that actually happened* and gives zero credit for redundant deliveries, even though redundancy is useful insurance in a relay network. Larger teams have more redundancy, which may explain why the gap grew with team size. We have not proven this mechanism, but it fits everything we measured.

### 5.7 What mattered instead, and the finishing problem

Several design choices made a clear, measurable difference:

- **Relays.** Allowing rover-to-rover relays raised coverage AUC by about two points over lander-only radio and cut overlap from about 70% to about 51%. At test time, hiding received maps from the actor, or disabling relays, cost roughly 2 to 7 points. The rovers really do use each other's messages.
- **Map memory.** On 32 × 32 maps, giving the actor an accumulated map beat a recurrent network that sees only its current view by about five points.
- **Centralized critic.** It did not change coverage much, but it made broadcasts more useful: 74% of sends delivered something new, compared with 55% for IPPO.
- **CNN actor.** It improved coverage AUC by about four points over the MLP, consistently across every test setting.
- **Send timing.** Free automatic broadcasting finished 32 × 32 maps about 50 steps sooner. That is an upper bound on how much smarter send timing could still gain.

![MAPPO minus the relay heuristic across test settings](report/figures/fig10-vs-relay-heuristic.png)
*Figure 10. The learned team beats the relay heuristic from our proposal in every test setting, including map sizes, hazard densities and team sizes it was not trained on.*

The weakness that remained is finishing. Our best learned policy (CNN, flat reward) delivered terrain faster than a stronger hand-tuned heuristic that we added after the proposal as a reference comparison. The heuristic still ended with more of the map. Given 1,024 steps, it finished about 95% of maps, while the learned teams finished none, even though both had similar coverage AUC. When we looked at why, **95% of the cells the learned teams missed had never been seen by any rover** (Figure 11). Reporting was not the issue. The learned rovers leave small, awkward pockets of terrain behind and never go back for them.

![Why the learned teams never finish](report/figures/fig11-why-no-finish.png)
*Figure 11. On one map, orange cells were never seen by the shared-reward team. The tuned heuristic found its last new cell at step 749. The learned team was still finding new cells at step 1,023.*

## 6. Conclusion

**What worked.** We built a simulator and evaluation pipeline we could trust, with exact counterfactual credit, unit tests, an independent replay checker and frozen map pools. MAPPO, starting from primitive actions, learned to explore, relay and report as a team. It beat our hand-written relay strategy across every setting we tried, and we could show that the rovers use their messages and their map memory. We could also point to specific learned behaviours, such as avoiding known obstacles and broadcasting when holding a backlog within reach of the lander. In a small communication task, the rovers learned a provably optimal one-bit protocol.

**What didn't.** Our main hypothesis was not supported. With a centralized critic and a realistic training budget, difference rewards plus shaping made the team slightly *worse* than a plain shared reward. They helped only when the critic was weakened. Separately, learned teams struggle to finish large maps because they leave small regions unexplored.

**What we learned from the difficulties.**

- *Defining "credit" in a relay network is harder than it looks.* We could compute the difference reward exactly, but "exact" here means exact given the trajectory that actually happened. Redundant routes earn nothing, and that is not necessarily what learning needs.
- *Shaping can quietly punish the behaviour you want.* Our first shaping rule penalized relaying, and we only caught it by drawing out small examples by hand.
- *The metric has to match the task.* Completion time looked like the obvious goal, but on large maps it gave the same score to everyone. Coverage AUC told the methods apart.
- *Short pilots can mislead.* Our 1 M-step results were consistent across seeds and survived a ten-seed replication, yet the effect reversed with eight times the training. In hindsight there were warning signs, such as lower completion on the small grid.
- *Pre-registration is what made the negative result trustworthy.* Because maps, budgets and comparisons were fixed before we looked, we could not keep adjusting things until our method won, and we trust the answer more because of that.
- *Scope creep is real.* Side questions such as the radio-slot study and the deployable team were interesting and taught us things, like how strong frequency-matched controls are and how much structure beats fine-grained learning, but they took time away from the core question.

**What we would do with more time.** First, test credit-assignment methods that are learned rather than hand-computed, such as COMA's counterfactual baseline or QMIX/VDN value decomposition. We would also try annealing $w$ toward zero as the critic improves, since our results suggest the per-rover signal helps most early on or with a weak critic. Second, measure the variance and bias of the advantage estimates under each reward directly, to test our explanation in Section 5.6. Third, fix the finishing problem with an exploration bonus for unseen pockets or an end-game handoff to a planner. Finally, make communication more realistic, with bandwidth limits, packet loss and range limits, and let the rovers learn *what* to send as well as when.

---

## 7. Code and reproduction

### Where everything lives

| Path | Contents |
|---|---|
| [`research/`](research/) | All research code and results: C++ simulator, Python environment, MAPPO/IPPO trainers, baselines, frozen map pools, trained checkpoints, raw per-episode results and analysis scripts. [How to run](research/README.md). |
| [`research/results/proposal/`](research/results/proposal/) | The final pre-registered study and its three addenda (Sections 5.5–5.7) |
| [`research/results/`](research/results/) (top level, `runs/`, `episodes/`) | The first-round study (Section 5.1) |
| [`final-film/`](final-film/) | The proposal video and the final results video, which replays real test missions |
| [`proposal.tex`](proposal.tex), [`output/pdf/`](output/pdf/) | The proposal |
| [`report/figures/`](report/figures/) | Figures in this report |
| [`recovered-local-work/`](recovered-local-work/) | Local video and planning tools, kept for reference |

### Setup

The code runs on the CPU with Python 3.12, a C++17 compiler (GCC or Clang) and the pinned dependencies (NumPy 2.2.6, PyTorch 2.8.0 CPU, pytest, matplotlib). The simulator compiles and caches itself the first time an environment is created.

```bash
git clone https://github.com/afaqmvirk/comp-4900-5801-marl-project.git
cd comp-4900-5801-marl-project
git checkout codex/local-recovered-tools
cd research
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python -m pytest -q
```

(On Windows, use `.venv/Scripts/python.exe` and `.venv/Scripts/Activate.ps1`. All commands below run from the `research/` directory.)

To install the C++ Compiler, use the following steps:
1. Download MSYS2 from the official website: https://www.msys2.org/
2. Run the installer and use the default installation directory (C:\msys64)
3. Open the MSYS2 UCRT64 terminal from the Windows Start menu
4. Update the MSYS2 package database and core packages:
```bash
    pacman -Syu
```
 5. Install the GCC compiler:
```bash
    pacman -S --needed mingw-w64-ucrt-x86_64-gcc
```
 6. Add the GCC installation directory to the Windows PATH environment variable:
```bash
   C:\msys64\ucrt64\bin
```
 7. Open a new PowerShell terminal and verify that GCC is installed:
```bash
   g++ --version
```

### Try a trained policy

```bash
python -m lunar.demo
```

This runs one held-out map with a released checkpoint alongside the frontier and random controllers.

```bash
python -m lunar.evaluate --pool data/test.npz --checkpoint results/runs/base/full/11/best.pt --output results/_scratch/full-11.csv --audit
```

This evaluates one trained seed on all 100 held-out maps and audits its coverage against the reported values.

### Check and reproduce the final study (Sections 5.5–5.7)

Each study was frozen before training. Every subcommand first checks the frozen code and input hashes. To check that nothing has changed, without retraining:

```bash
python -m lunar.proposal_study verify
python -m lunar.addendum_study verify
python -m lunar.addendum2_study verify
python -m lunar.addendum3_study verify
```

To rerun a study, use its subcommands in order: `build`, `prepare`, `train-all`, `evaluate-all` (and `evaluate-gpu` for the CNN arm), then `analyze`. Each protocol file explains every step. The result write-ups are generated from the result files, so no numbers are typed by hand:

```bash
python -m lunar.proposal_report     # also addendum_report, addendum2_report, addendum3_report
```

`python -m lunar.film_traces all` re-runs the test missions shown in Figures 1 and 11, checks them against the test results and writes the replays for the video.

### Reproduce the first-round study (Section 5.1)

A single training run with our reward:

```bash
python -m lunar.learn --train-pool data/train.npz --val-pool data/val.npz --output results/_scratch/full-11 --variant full --seed 11 --steps 1048576 --batch 64 --rollout 32 --minibatch 1024 --eval-every 131072
```

The whole matrix (calibration, 65 training runs, baselines, evaluation, analysis, figures and report). Run it in a fresh copy with an empty `results/` directory, because the released tree already contains finished runs and the launcher skips them:

```bash
python -m lunar.study tune
python -m lunar.study train --workers 4
python -m lunar.study baseline
python -m lunar.study eval --workers 4
python -m lunar.study traces
python -m lunar.analyze
python -m lunar.release --write
python -m lunar.figures
python -m lunar.report
```

To check the released results without retraining:

```bash
python -m lunar.release
python -m lunar.replay_check results/traces/base_median.json results/traces/base_lowest.json results/traces/large_median.json results/traces/large_lowest.json
```

The first command verifies the checkpoints, map splits and source hashes. The second replays four saved missions in the independent pure-Python simulator and checks every step. The [research README](research/README.md) lists every command for this branch. Commands for the side studies of Sections 5.2–5.4 are in their write-ups at commit `3e7e734`: [FOLLOWUP.md][followup], [LEARNED_DECISIONS.md][learned], [SHARED_RADIO.md][radio] and [FIELD_RESULT.md][field].

### From the report to the code

| Report section | Concept | Code |
|---|---|---|
| 3.1 | Sensing, line of sight, movement, broadcast and relays | [`native/sim.cpp`][sim], [`native/sim.hpp`][simh] |
| 3.1 | Map generator and frozen train/validation/test pools | [`lunar/maps.py`][maps], [`data/manifest.json`][manifest] |
| 3.2 | Shared team reward | [`native/sim.cpp` L232–L258][sim-team] |
| 3.3 | Difference reward via shadow lander maps | [`native/sim.cpp` L238–L260][sim-diff] |
| 3.4 | Discovery potential and shaping | [`native/sim.cpp` L190–L197][sim-pot] and [L305–L309][sim-shape] |
| 3.3–3.4 | Blending rewards per variant ($w$, shaping on/off, flat) | [`lunar/learn.py` `mix_rewards`][mix] |
| 3.5 | Actor observation features (96 inputs) and critic features | [`native/features.cpp`][features] |
| 3.5 | MAPPO / IPPO trainer, GAE, checkpoint selection | [`lunar/learn.py`][learn] |
| 3.5 | Planner-guided actor (frontier suggestions as inputs), first round | [`lunar/hybrid.py`][hybrid] |
| 3.5 | Planner-guided actor and trainer used in the final study | [`lunar/advised.py`](research/lunar/advised.py), [`advised2.py`](research/lunar/advised2.py), [`coord_advised.py`](research/lunar/coord_advised.py), [`proposal_train.py`](research/lunar/proposal_train.py) |
| 3.5 | CNN actor | [`lunar/mapnet.py`](research/lunar/mapnet.py), [`lunar/env_maps.py`](research/lunar/env_maps.py) |
| 3.6 | Current-view GRU ablation | [`lunar/recurrent.py`][recurrent] |
| 3.6 | Frontier / relay heuristic baseline | [`native/features.cpp` `frontier_action`][frontier] |
| 3.6 | Tuned heuristic and its search | [`native/coord.cpp`](research/native/coord.cpp), [`lunar/hand_coord.py`](research/lunar/hand_coord.py), [`lunar/hand_search.py`](research/lunar/hand_search.py), [selected rule](research/results/advantage/hand/coordW512-final/selected.json) |
| 3.6–3.7 | Experiment matrix, threshold tuning, paired evaluation | [`lunar/study.py`][study], [`lunar/evaluate.py`][evaluate] |
| 3.7 | Paired bootstrap confidence intervals | [`lunar/analyze.py`][analyze] |
| 4.1 | Credit and shaping unit tests | [`tests/native_cases.cpp`][native-tests], [`tests/`][tests] |
| 4.1 | Independent replay checker | [`lunar/replay_check.py`][replay] |
| 4.2 | Calibration record | [`CALIBRATION.md`][calibration] |
| 5.1 | First-round protocol, methods and report | [`PROTOCOL.md`][protocol], [`METHODS.md`][methods], [report PDF][report-pdf] |
| 5.2 (commit `3e7e734`) | Replication, reward factorial, handoffs, long missions | [`lunar/replication.py`][replication], [`lunar/credit_study.py`][credit], [`lunar/handoff.py`][handoff], [`lunar/endurance.py`][endurance], [follow-up PDF][followup-pdf] |
| 5.3 (commit `3e7e734`) | Frequency-matched controls, one-bit relay protocol | [`lunar/decision_experiment.py`][decision], [`lunar/relay_offline.py`][relay] |
| 5.4 (commit `3e7e734`) | Shared-radio and deployable-team studies | [`lunar/slot_study.py`][slot], [`lunar/field_trial.py`][fieldtrial] |
| 5.5 | Final pre-registered study: maps, seeds, training, evaluation, analysis | [`lunar/proposal_study.py`](research/lunar/proposal_study.py), [protocol](research/PROPOSAL_STUDY_PROTOCOL.md), [results](research/results/proposal/study/) |
| 5.5 | Follow-up checks: $w$, CNN, five rovers; 3× training; 1,024 steps | [`lunar/addendum_study.py`](research/lunar/addendum_study.py), [`addendum_train.py`](research/lunar/addendum_train.py), [`addendum2_study.py`](research/lunar/addendum2_study.py), [results](research/results/proposal/) |
| 5.6 | Removing the critic's privileged inputs | [`lunar/addendum3_study.py`](research/lunar/addendum3_study.py), [`addendum3_train.py`](research/lunar/addendum3_train.py), [results](research/results/proposal/addendum3/) |
| 5.5–5.7 | Result write-ups generated from the result files | [`lunar/proposal_report.py`](research/lunar/proposal_report.py), `addendum*_report.py` |
| 5.7, Fig. 1, 11 | Exact replays of real test missions | [`lunar/film_traces.py`](research/lunar/film_traces.py), [`film_traces_long.py`](research/lunar/film_traces_long.py), [`final-film/public/traces/`](final-film/public/traces/) |

## 8. Team and attribution

### Team

| Member | Planned role (proposal) | Main contributions (confirm) |
|---|---|---|
| Ian Abcarius | Environment and communication | Proposed the project idea and the rover world (map, hazards, POIs, actions, internal maps). Edited the proposal. Narrated in the videos. Cleaned up the final repository. |
| Afaq Virk | Learning system | Directed the AI coding agent that built the simulator, trainers, experiments and both videos. Ran the studies. |
| Raiqah Islam | Baselines, test maps and analysis | Narrated in proposal and project defence videos. Assisted in verifying proposal, final code, and final report.  |

### Major decisions

| Decision | When | Who decided | AI involvement |
|---|---|---|---|
| Project idea: rovers map an unknown grid and report to a lander | Oct 2026 | Ian | Minimal/None. Inspired by NASA's CADRE mission and CSA's BEACON mission |
| Research question: per-rover credit (difference rewards + potential shaping) with MAPPO | Oct 2026 | Group | Proposed during group meeting, formalized wording with Claude |
| World rules: line-of-sight radio with no distance limit, 64 × 64 maps, rovers send their whole map | 20 Oct 2026 | Group, from meeting notes | Claude used to compare notes with proposal to check constraints |
| Proposal baseline: MAPPO on a flat reward rather than IPPO | Oct 2026 | Group | Claude initially recommended algorithms and group filtered to MAPPO (QMIX filtered out at this step) |
| Team roles and schedule in the proposal | Oct 2026 | Group | First drafted by Claude, Completed by group |
| Shared-reward MAPPO as the main baseline; one broadcast action; shaping that drops only on delivery; hazards not targets; completion measured on 32 × 32 | After the proposal | Instructor feedback | AI assisted implementation (Human Validated + Designed for Test) |
| Primary metric changed from completion time to coverage AUC, because no method finished 64 × 64 maps | Nov 2026 | Afaq, from calibration runs | Calibration Notes ([CALIBRATION.md](research/CALIBRATION.md)) |
| Side studies (Sections 5.2–5.4) | Nov 2026 | Afaq | Largely designed using Codex |
| Final study with 8 × the training, plus three addenda | 3–11 Dec 2026 | Afaq | Codex assisted implementation and write-up |
| Remove the side studies and redundant presentation engine from the final branch | 11 Dec 2026 | Ian | Human planned, executed with Claude |

## References

1. NASA Jet Propulsion Laboratory. *CADRE: Cooperative Autonomous Distributed Robotic Exploration.* [Mission overview](https://www.jpl.nasa.gov/missions/cadre).
2. S. V. Albrecht, F. Christianos, L. Schäfer. *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches.* MIT Press, 2024.
3. C. Zhu, M. Dastani, S. Wang. "A survey of multi-agent deep reinforcement learning with communication." *Autonomous Agents and Multi-Agent Systems* 38:4, 2024.
4. A. Agogino, K. Tumer. "Multi-Agent Reward Analysis for Learning in Noisy Domains." AAMAS, 2005.
5. S. Devlin, D. Kudenko. "Theoretical Considerations of Potential-Based Reward Shaping for Multi-Agent Systems." AAMAS, 2011.
6. S. Devlin, L. Yliniemi, D. Kudenko, K. Tumer. "Potential-Based Difference Rewards for Multiagent Reinforcement Learning." AAMAS, 2014.
7. C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu. "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games." NeurIPS Datasets and Benchmarks, 2022. [arXiv:2103.01955](https://arxiv.org/abs/2103.01955).
8. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
9. B. Yamauchi. "A Frontier-Based Approach for Autonomous Exploration." IEEE CIRA, 1997.
10. C. S. de Witt, T. Gupta, D. Makoviichuk, V. Makoviychuk, P. H. S. Torr, M. Sun, S. Whiteson. "Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?" arXiv:2011.09533, 2020.
11. A. Y. Ng, D. Harada, S. Russell. "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping." ICML, 1999.
12. P. Sunehag et al. "Value-Decomposition Networks for Cooperative Multi-Agent Learning." AAMAS, 2018.
13. T. Rashid, M. Samvelyan, C. Schroeder de Witt, G. Farquhar, J. Foerster, S. Whiteson. "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning." ICML, 2018.
14. J. Foerster, G. Farquhar, T. Afouras, N. Nardelli, S. Whiteson. "Counterfactual Multi-Agent Policy Gradients." AAAI, 2018.

[slides]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/tree/codex/prelim-explainer/presentation/public/images/final-slides
[followup]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/FOLLOWUP.md
[learned]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/LEARNED_DECISIONS.md
[radio]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/SHARED_RADIO.md
[field]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/FIELD_RESULT.md
[calibration]: research/CALIBRATION.md
[protocol]: research/PROTOCOL.md
[methods]: research/METHODS.md
[report-pdf]: research/report/lunar-mapping.pdf
[followup-pdf]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/report/followup/rover-followup.pdf
[sim]: research/native/sim.cpp
[simh]: research/native/sim.hpp
[sim-team]: research/native/sim.cpp#L232-L258
[sim-diff]: research/native/sim.cpp#L238-L260
[sim-pot]: research/native/sim.cpp#L190-L197
[sim-shape]: research/native/sim.cpp#L305-L309
[mix]: research/lunar/learn.py#L26-L38
[features]: research/native/features.cpp
[frontier]: research/native/features.cpp#L222
[learn]: research/lunar/learn.py
[hybrid]: research/lunar/hybrid.py
[recurrent]: research/lunar/recurrent.py
[study]: research/lunar/study.py
[evaluate]: research/lunar/evaluate.py
[analyze]: research/lunar/analyze.py
[maps]: research/lunar/maps.py
[manifest]: research/data/manifest.json
[native-tests]: research/tests/native_cases.cpp
[tests]: research/tests
[replay]: research/lunar/replay_check.py
[replication]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/replication.py
[credit]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/credit_study.py
[handoff]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/handoff.py
[endurance]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/endurance.py
[decision]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/decision_experiment.py
[relay]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/relay_offline.py
[slot]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/slot_study.py
[fieldtrial]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/blob/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f/research/lunar/field_trial.py
[history]: https://github.com/afaqmvirk/comp-4900-5801-marl-project/tree/3e7e7349e30052bc0914b6e2b3ea8a300ca7c63f
