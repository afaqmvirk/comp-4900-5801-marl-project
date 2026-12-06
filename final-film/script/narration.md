# Final presentation: narration script

Runtime about 25 min 34 s with the draft voice. Each numbered block is one recording take; the suggested voice follows the proposal video's roles. Read it naturally: the timing follows whatever you record.

## Opening

**1. `open-0`** — Ian · about 13 s

Hi, I'm Ian Abcarius, presenting with Afaq Virk and Raiqah Islam. This is our final results presentation on difference-reward MAPPO for credit assignment in cooperative lunar mapping.

**2. `open-1`** — Ian · about 16 s

Picture a lander on the Moon. A few rovers drive off it and spread out. Their job is to map the terrain around the lander: where the hazards are, where it is safe to drive, and where the points of interest are that scientists want to study.

**3. `open-2`** — Ian · about 13 s

This is close to a real mission. NASA's Jet Propulsion Laboratory built CADRE, a team of small rovers designed to explore together around a lander. That project was our starting point.

**4. `open-3`** — Ian · about 16 s

The hard part is not driving. It is getting the map back to the lander. A rover can only transmit to someone with a clear line of sight, and rocks and crater rims block it. So a rover can hold a lot of information that nobody else has.

**5. `open-4`** — Ian · about 29 s

We asked two questions. Can a team of rovers learn to explore and report using multi-agent reinforcement learning? And does a specific reward design, difference rewards plus reward shaping, make that learning better? We'll recap the environment and the method, explain how we evaluated it, and then present the results. The first answer is yes. The second is no, and we'll show why that result matters just as much.

## The environment

**6. `world-1`** — Ian · about 28 s

The environment is a square grid of terrain cells. Our experiments use sixty-four by sixty-four; this view zooms in on one corner. About fifteen percent of cells are hazards, which block both movement and line of sight. A few cells are points of interest, or POIs. The lander sits on a clear patch of ground, and three rovers start next to it. A cell only counts as mapped once the lander has it.

**7. `world-2`** — Ian · about 18 s

Time advances in discrete steps. At each step, every rover picks one of four actions: turn left, turn right, move forward one cell, or broadcast its map. Moving into a hazard or a teammate fails, but still uses the step.

**8. `world-3`** — Ian · about 11 s

Each rover observes a ninety-degree cone up to four cells ahead. Hazards block line of sight, so terrain behind a rock stays unknown until a rover goes around it.

**9. `world-4`** — Ian · about 13 s

Each rover keeps its own map: the cells it has observed, plus anything it has received from teammates. There is no shared memory. A rover only learns what others know through messages.

**10. `world-5`** — Ian · about 23 s

Broadcasting costs the rover its action for that step. The message reaches everyone with a clear line of sight: the lander, and any teammates in view. This is what makes the problem interesting. A rover behind a ridge can broadcast to a teammate who can see the lander, and that teammate forwards the map on its next broadcast. That is a relay.

**11. `world-6`** — Ian · about 15 s

Each episode lasts five hundred and twelve steps. On a sixty-four by sixty-four map, that is not enough time for three rovers to map everything. So the question is how much of the map reaches the lander, and how quickly.

## Evaluation metric

**12. `score-1`** — Raiqah · about 25 s

Our main metric follows from that. At every step we record the fraction of the map that the lander has, and we take the area under that curve. We call it coverage AUC. A team that delivers early scores higher than one that delivers the same cells at the end. A hundred percent would mean the whole map was at the lander from the first step. Good teams in our tests reach about fifty.

**13. `score-2`** — Raiqah · about 18 s

We adopted this metric from the feedback on our proposal. At full size, teams almost never map everything, so time to completion is not informative there. We still report completion, on smaller thirty-two by thirty-two maps, where most teams do finish.

## Learning method

**14. `learn-1`** — Afaq · about 23 s

We train the rovers with MAPPO, multi-agent proximal policy optimization. Every rover runs the same policy network, called the actor, with shared weights. It takes features of that rover's own map and outputs a probability for each of the four actions. At the start of training the weights are random, so the rovers effectively wander.

**15. `learn-2`** — Afaq · about 15 s

Training runs thousands of episodes on a pool of about a thousand training maps. After each batch of experience, PPO updates the policy toward actions that led to more reward than expected, and away from actions that led to less.

**16. `learn-3`** — Afaq · about 27 s

During training, a centralized critic estimates how good each situation is. It has privileged information: the true map, every rover's position, and what each rover knows. That helps the actor tell a good action from a lucky one. At test time the critic is gone, and each rover acts on its own map alone. This is the standard setup of centralized training with decentralized execution.

**17. `learn-4`** — Afaq · about 13 s

The actor also receives suggestions from three simple frontier planners, which point toward the nearest unexplored cells. These are inputs, not commands: the policy learns how much weight to give them.

**18. `learn-5`** — Afaq · about 37 s

Here are the details. The actor is a two-layer MLP with sixty-four units per layer. Its input is ninety-six summary features of the rover's own map, plus the planner suggestions. The critic adds forty-six privileged features and uses two layers of a hundred and twenty-eight units. Training uses standard PPO: clipping at zero point two, generalized advantage estimation, sixty-four episodes in parallel, and eight point four million environment steps per run. Later, we also test a convolutional version of the actor.

## Hypothesis: difference rewards and shaping

**19. `idea-1`** — Afaq · about 25 s

Now the hypothesis we tested. It is about credit assignment. With a shared team reward, every rover gets the same reward for every cell that reaches the lander, no matter which rover found it. A rover that explored a new region and a rover that turned in circles receive identical feedback. In principle, that makes it hard for each rover to learn which of its own actions helped.

**20. `idea-2`** — Afaq · about 23 s

We proposed two changes. The first is difference rewards. A rover's difference reward is the team reward, minus the team reward the lander would have received if that rover's observations and messages were removed. If a rover delivered something nobody else would have, it gets the credit. If a teammate would have delivered it anyway, it does not.

**21. `idea-3`** — Afaq · about 28 s

The second change addresses delay. A rover is normally rewarded only when its map reaches the lander, which can be long after the discovery. Potential-based reward shaping adds a reward at the moment of discovery, and takes it back when those cells are delivered. Over a full episode, the shaping terms add up to a constant, so in theory the optimal policy does not change. The reward simply arrives earlier.

**22. `idea-formula`** — Afaq · about 25 s

Written out, the team reward pays for each cell that reaches the lander: one point, a small bonus for arriving early, five extra points for a point of interest, and a bonus for completing the map. The flat reward is simply one point per delivered cell. Our method gives each rover a quarter of the team reward, plus three quarters of its difference reward, plus the shaping term.

**23. `idea-4`** — Afaq · about 13 s

We predicted that this combination would make rovers spread out instead of mapping the same cells, time their broadcasts better, and deliver more of the map sooner, and that the advantage would grow with team size.

## Changes since the proposal

**24. `feedback-1`** — Raiqah · about 26 s

The feedback on our proposal changed the experiment in a few ways. First, the baseline. We had planned to compare against a flat reward of one point per delivered cell. But that changes two things at once: the credit assignment and the objective. So our main baseline is now the same MAPPO setup with the shared team reward. The flat reward remains as a secondary comparison.

**25. `feedback-2`** — Raiqah · about 15 s

Second, communication. We had planned for rovers to choose a recipient. But receiving a map costs nothing, so sending to everyone in range is never worse. Every message is now a broadcast.

**26. `feedback-3`** — Raiqah · about 27 s

Third, the shaping term. As we first wrote it, a rover lost reward when it passed its map to a teammate, which is exactly the behaviour we wanted to encourage. We adopted the suggested fix: the potential only drops when cells reach the lander. Finally, we removed everything that tied the network to exactly three rovers, so the same policy can be tested with two, four or five.

## Experimental protocol

**27. `test-1`** — Raiqah · about 14 s

Each configuration was trained with five random seeds, from scratch, for eight point four million environment steps. From each run, we kept the checkpoint that scored best on a separate set of validation maps.

**28. `test-2`** — Raiqah · about 24 s

The test maps were generated only after we pre-registered our analysis. Before any test map existed, we committed every comparison we would make, and the direction we predicted for each, to our repository. The maps were then generated from a public randomness beacon published after that commit. That rules out choosing maps or seeds that happen to favour our method.

**29. `test-3`** — Raiqah · about 13 s

Every comparison is reported with a ninety-five percent confidence interval, bootstrapped over both test maps and training seeds. If the interval excludes zero, we treat the difference as real.

**30. `test-4`** — Raiqah · about 22 s

We also compare against two hand-coded baselines. The first is the relay heuristic from our proposal. Each rover moves toward the nearest unexplored cell. It broadcasts when it can see the lander, or when it can reach a teammate who is closer to the lander. When it holds too many undelivered cells, it drives back.

**31. `test-5`** — Raiqah · about 19 s

The second is a tuned heuristic: the best hand-coded rule we found by searching tens of thousands of parameter settings. It is a much stronger baseline. All results from here on come from the pre-registered test set, and every replay is a real test episode, on a map chosen by a fixed rule.

## Result 1: learning beats the relay heuristic

**32. `result1-0`** — Raiqah · about 39 s

First, does learning work at all? These are the training curves: coverage AUC on the validation maps every half million steps, averaged over five seeds, with one standard deviation shaded. The untrained policy scores about twenty-seven. After half a million steps, every reward is in the high forties, and all three keep improving slowly. For the first two million steps, the three rewards are hard to tell apart. After that, our method, in blue, levels off near fifty-one, while the shared and flat rewards reach about fifty-three.

**33. `result1-1`** — Raiqah · about 12 s

Here is one test episode. On the left, the relay heuristic. On the right, MAPPO with our reward. Same map, same starting positions.

**34. `result1-2`** — Raiqah · about 16 s

The learned rovers split up quickly, each heading in a different direction. The flashes are broadcasts, and the highlighted cells are the lander's map. The learned team reports often, so the lander's map grows steadily throughout the episode.

**35. `result1-3`** — Raiqah · about 24 s

Across all two hundred and fifty-six test maps, the relay heuristic reaches a coverage AUC of about thirty-five. MAPPO reaches fifty-one, a gap of sixteen points, and all five seeds beat the heuristic. On the thirty-two by thirty-two maps, the learned team completes ninety-one percent of episodes, against eighty-two percent for the heuristic.

**36. `result1-4`** — Raiqah · about 15 s

The advantage holds in every test setting: denser and sparser hazards, smaller and larger maps, and teams of two to five rovers. In each one, MAPPO beats the relay heuristic, by ten to seventeen points.

## Learned behaviour

**37. `behave-1`** — Ian · about 8 s

So what do the learned policies do differently? Three patterns stand out, and the episode statistics confirm them.

**38. `behave-2`** — Ian · about 20 s

First, they broadcast a lot: about a hundred and thirty times per episode, roughly twice as often as the relay heuristic. About three out of four broadcasts carry new cells. As a result, the lander's map grows continuously, instead of in large, late jumps.

**39. `behave-3`** — Ian · about 22 s

Second, they rely on relays. Nearly half of all cells that reach the lander arrive through a teammate. For the relay heuristic, which was designed around relaying, it is under a third. And when we trained without relays, the rovers did not find another way to deliver those cells. Coverage AUC dropped.

**40. `behave-4`** — Ian · about 26 s

Third, and this surprised us, the learned rovers do not divide the map much better than the relay heuristic. About half of the observed cells are seen by more than one rover. We call this overlap. The tuned heuristic keeps overlap to about a third. So the learned teams win mainly by reporting early and often, not by a better division of labour. That is where we see the most room for improvement.

## Result 2: difference rewards did not help

**41. `result2-1`** — Afaq · about 8 s

Now the main research question. Do difference rewards with shaping outperform the shared team reward? They do not.

**42. `result2-2`** — Afaq · about 23 s

With the shared team reward, MAPPO reaches a coverage AUC of fifty-three point four. With the flat reward, fifty-three point seven. With our method, fifty-one point three. That is about two points worse than either, and both confidence intervals exclude zero. All five seeds of our method scored below both baseline means.

**43. `result2-3`** — Afaq · about 16 s

The thirty-two by thirty-two maps show the same pattern. With the shared reward, teams completed ninety-five percent of episodes. With our method, ninety-one percent, and episodes took about thirty steps longer on average.

**44. `result2-4`** — Afaq · about 9 s

To find which component was responsible, we ran the full two-by-two ablation: difference rewards on or off, and shaping on or off.

**45. `result2-5`** — Afaq · about 17 s

Shaping had no measurable effect on any metric. Difference rewards were the component that mattered, and they hurt. With them, teams completed fewer episodes, took longer, and, contrary to our prediction, had more overlap.

**46. `result2-6`** — Afaq · about 15 s

We also predicted that difference rewards would matter more as the team grew. The opposite happened. With two rovers, the difference is too small to call. With five, our method is more than three points behind.

**47. `result2-7`** — Afaq · about 25 s

So the answer is clear, and it is the opposite of our prediction. We cannot say for certain why. Our best explanation is the centralized critic. Because it sees the full state during training, it already gives each rover a good estimate of how its actions affect the team. The shared reward is less noisy than we expected, and the difference reward may mostly add noise.

**48. `result2-8`** — Afaq · about 27 s

There is also a lesson about experimental design. In an earlier pilot, with about one million training steps and a simpler training setup, difference rewards appeared to help. With eight times more training and a stronger setup, that advantage disappeared, and then reversed. In the training curves, the gap only becomes clear in the second half of training. A short pilot can point in the wrong direction.

## Result 3: what did matter

**49. `result3-1`** — Ian · about 18 s

So if credit assignment is not what makes a team good, what is? The first factor is communication. When rovers could only transmit directly to the lander, with no relays, coverage AUC dropped by more than two points, and overlap rose sharply.

**50. `result3-2`** — Ian · about 29 s

We also tested whether trained policies actually use the maps they receive. At test time only, we hid received map information from the actor's input. The messages were still forwarded; the policy just could not see them. Coverage AUC dropped by one and a half to three points. Disabling relays at test time cost about six points. So the policies do use received information, and they depend on relays to deliver it.

**51. `result3-3`** — Afaq · about 18 s

The second factor is memory. The actor's input summarizes everything the rover has observed or received. We replaced it with only the current field of view, plus a recurrent GRU memory. On the thirty-two by thirty-two maps, that version scored five points lower.

**52. `result3-4`** — Afaq · about 24 s

The centralized critic matters in a less obvious way. When we removed its privileged inputs, which gives independent PPO, or IPPO, coverage AUC was about the same, but far more broadcasts were wasted. With the centralized critic, about three quarters of broadcasts carried new cells. With IPPO, just over half.

**53. `result3-5`** — Afaq · about 23 s

How much is better broadcast timing worth? We tested an upper bound: free, automatic broadcasts to everyone in range at every step, so rovers never spend an action on communication. Those teams completed episodes about fifty steps sooner on average. So deciding when to broadcast still costs the learned rovers real time.

**54. `result3-6`** — Afaq · about 17 s

The largest single improvement came from the network architecture. Our proposal described a convolutional actor. It processes two images of the rover's own map: a seventeen by seventeen crop around the rover, and a sixteen by sixteen summary of the whole map.

**55. `result3-7`** — Afaq · about 13 s

With the CNN actor, our method reached fifty-five point six, four points above the MLP actor, and it improved in every test setting. It was the best configuration in the main study.

## Follow-up experiments

**56. `add-1`** — Raiqah · about 10 s

That left three fair questions. Our proposal had planned for all three, so we ran them as a second pre-registered study, with the same protocol.

**57. `add-2`** — Raiqah · about 27 s

First, we had not tuned how much difference reward to mix in. Our proposal planned to try weights of one half, three quarters and one, and to select on the validation maps. A weight of one half was best on the validation maps, and on the test maps it beat three quarters by about a point. But it was still about a point below the shared reward. The lower the weight, the better the team performed.

**58. `add-3`** — Raiqah · about 37 s

Second, the CNN actor had only been trained with our method. A fair comparison needs the same architecture on both sides, so we also trained it with the shared and flat rewards. The CNN actor improved every reward, by about four points. But with the same architecture on both sides, the shared reward still beat difference rewards by about a point, the flat reward beat them by a little more, and the gap grew with larger teams. The best configurations in the whole study were the CNN actor with the shared or flat reward, at about fifty-seven.

**59. `add-4`** — Raiqah · about 27 s

Third, our proposal said that if credit assignment did not help at this scale, we would repeat the comparison with a larger team. So we trained both rewards with five rovers from the start. With five rovers, difference rewards did reduce overlap slightly, the one prediction that held in this study. But coverage AUC was still almost three points lower, and the gap was no smaller than with three rovers.

## Comparison with the tuned heuristic

**60. `hand-1`** — Raiqah · about 16 s

Finally, the CNN policies against the tuned heuristic. Here is one test episode, where the heuristic comes out ahead. Single episodes vary a lot, which is why every result in this presentation is averaged over hundreds of maps.

**61. `hand-2`** — Raiqah · about 36 s

Averaged over all two hundred and fifty-six test maps, the comparison depends on the metric. On coverage AUC, the best learned policy, the CNN actor with the flat reward, reaches fifty-seven point three, against fifty-two point four for the tuned heuristic. But by the end of the episode, the heuristic has delivered more of the map: about eighty-nine percent, against eighty-seven. The learned policy reports early and often; the heuristic reports later but covers more. Which is better depends on the mission's priorities.

## Longer training and longer episodes

**62. `long-1`** — Ian · about 31 s

One question was still open: did we stop too early? Some runs were still improving when training ended. And at five hundred and twelve steps, no team can finish a full-size map, so we could only measure completion on the small maps. So we ran a third pre-registered study. We retrained our method and the shared team reward, five seeds each, with three times as much training: once on the standard episodes, and once on episodes twice as long.

**63. `long-2`** — Ian · about 29 s

With three times the training, both rewards improved. Our method gained about one and a half points of coverage AUC, and the shared reward gained two and a half. So the gap grew, from two points to just over three, and every seed of our method still scored below every seed of the shared reward. By the end, the training curves had levelled off. More training did not rescue difference rewards. It made the gap wider.

**64. `long-3`** — Ian · about 36 s

Then we doubled the episode length, to one thousand and twenty-four steps. We chose that length on the validation maps, before testing: it is the shortest length at which the tuned heuristic finishes nine maps out of ten. On the test maps, it finished ninety-five percent. The learned teams finished none, with either reward: not one of more than two and a half thousand episodes. On coverage AUC, the shared reward scored about the same as the tuned heuristic, and our method was again about two and a half points behind the shared reward.

**65. `long-4`** — Ian · about 21 s

Here is the same test map as before, now with the longer time limit. On the left, the tuned heuristic. On the right, MAPPO with the shared team reward. The learned team reports steadily, while the heuristic brings its map home in large batches. By the halfway point, the heuristic is ahead.

**66. `long-5`** — Ian · about 20 s

Then they diverge. The heuristic has seen every cell by step seven hundred and fifty, and from then on it only brings the map home. The learned team keeps exploring right up to its final steps, and ends with ninety-six percent of the map. The heuristic finished at step nine hundred and seventy.

**67. `long-6`** — Ian · about 29 s

Across all the test maps, the pattern is the same. About ninety-five percent of the cells the learned teams miss were never seen by any rover. On this map, they are a corner the team never reached, and small pockets along the edges and behind hazards. The learned rovers report early and often, but they have not learned to sweep the last corners of the map. That is what the tuned heuristic does, and it is what finishing a map requires.

## Conclusions and future work

**68. `end-1`** — Afaq · about 15 s

To conclude. First, multi-agent reinforcement learning works well here. MAPPO trained from scratch beat our relay heuristic in every test setting, and it is competitive with a heuristic tuned over tens of thousands of settings.

**69. `end-2`** — Afaq · about 22 s

Second, our proposed reward did not help. Difference rewards made learning slightly worse, and shaping had no measurable effect. With a tuned weight, the CNN actor on both sides, a five-rover team, three times the training, and episodes twice as long, the shared reward still came out ahead every time.

**70. `end-3`** — Afaq · about 11 s

Third, what mattered was what the rovers could observe and communicate: relaying through teammates, an accumulated map as input, and a convolutional actor to read it.

**71. `end-4`** — Afaq · about 10 s

Fourth, experimental design matters. Our short pilot pointed one way; the longer, pre-registered study pointed the other.

**72. `end-5`** — Afaq · about 22 s

For future work, we would add a radio range limit, so that distance matters and not just line of sight, and test relay beacons that rovers can deploy to extend their reach. We would also want the learned teams to finish a full-size map, as the tuned heuristic does, which means learning to sweep its last corners. Thank you for watching.
