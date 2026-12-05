# Final presentation: narration script

Runtime about 21 min 23 s with the draft voice. Each numbered block is one recording take; the suggested voice follows the proposal video's roles. Read it naturally: the timing follows whatever you record.

## Opening

**1. `open-1`** — Ian · about 19 s

Picture a small lander sitting on the surface of the Moon. A few rovers roll down off it and head out in different directions. Their job is to map the ground around the lander: where the rocks are, where it's safe to drive, and where the interesting spots are that a scientist would want to look at later.

**2. `open-2`** — Ian · about 14 s

That isn't science fiction. NASA's Jet Propulsion Laboratory has been building a team of small rovers like this, called CADRE, designed to explore together around a lander. That project was where ours started.

**3. `open-3`** — Ian · about 17 s

The tricky part isn't the driving. It's getting what you've found back home. A rover can only send its map to someone it has a clear line of sight to, and rocks and crater rims get in the way. So a rover can know a lot, and still not be able to tell anyone.

**4. `open-4`** — Ian · about 29 s

Our project asked whether a team of rovers could learn, on their own, to explore and report well, and whether one particular way of rewarding them would help them learn better. This is our final report. We'll recap the world we built and the idea we wanted to test, show you how we tested it, and then go through what we found. Some of it is what we hoped for. The most important part isn't, and we think that part is worth just as much.

## The world

**5. `world-1`** — Ian · about 37 s

Here's the world. It's a square patch of the Moon, cut into a grid of tiles. In the real experiments the grid is sixty-four tiles on each side; here we've zoomed in on a small corner so you can see what's going on. Some tiles are hazards, like big rocks, that a rover can't drive through. A few are points of interest: the spots scientists care about most. In the middle sits the lander, and the three rovers start right next to it. The lander is the team's mailbox. A tile only counts as mapped once the lander knows about it.

**6. `world-2`** — Ian · about 16 s

Every tick, each rover does exactly one thing. It can turn left, turn right, drive forward one tile, or stop and send what it knows. Driving into a rock, or into a teammate, just wastes the move.

**7. `world-3`** — Ian · about 12 s

As a rover drives, it sees a widening wedge of ground ahead of it. But it can't see through rocks. Anything hiding behind one stays dark until a rover drives around it.

**8. `world-4`** — Ian · about 13 s

Each rover keeps its own map: everything it has seen, plus everything its teammates have sent it. Nobody shares a brain. What one rover knows, the others only find out by being told.

**9. `world-5`** — Ian · about 26 s

To tell someone, a rover has to stop and send, which costs it that turn. The message goes to everyone it has a clear line to: the lander, and any teammates in sight. And this is the part that makes the problem interesting. If a rover is behind a ridge and can't see the lander, it can still send to a teammate who can, and that teammate passes it on. That's a relay.

**10. `world-6`** — Ian · about 17 s

Every mission lasts five hundred and twelve ticks. On the full-size map, that isn't enough time for three rovers to map everything; even a perfect sweep would run out of time. So the real question is how much of the map makes it home, and how soon.

## Keeping score

**11. `score-1`** — Raiqah · about 32 s

That's how we keep score. We don't just look at what reaches the lander at the very end. We track, tick by tick, how much of the map the lander has, and we measure the area under that curve. A team that brings things home early fills the curve sooner, and scores higher than a team that sits on everything until the last minute. If the whole map were somehow at the lander from the very first tick, the score would be a hundred percent. In practice, good teams in our tests land at around fifty.

**12. `score-2`** — Raiqah · about 21 s

This way of scoring came from the feedback on our proposal, and it was a good call. At full size, a team almost never maps everything, so "how long until it's finished" doesn't tell you much. We still measure finishing time as well, but on a smaller map, thirty-two tiles across, where most teams do finish.

## How the rovers learn

**13. `learn-1`** — Afaq · about 21 s

So how does a rover learn to do any of this? Each rover runs a small neural network, a kind of brain, that looks at its map and picks the next move. All three rovers share the same brain, but each one uses it from wherever it's standing. At the start, the brain knows nothing, so the rovers just wander.

**14. `learn-2`** — Afaq · about 20 s

Then we let them practise. Thousands of missions, on a pool of a thousand practice maps. After each batch, we nudge the brain toward the choices that led to higher scores, and away from the ones that didn't. That's reinforcement learning: learning by trial and error, guided by a score.

**15. `learn-3`** — Afaq · about 24 s

During practice there's also a coach. The coach sees everything: the true map, where every rover is, and what each one knows. Its job is to judge how good a situation is, so the rovers can tell a smart move from a lucky one. But the coach only exists in practice. On a real mission, each rover has nothing but its own map to go on.

**16. `learn-4`** — Afaq · about 13 s

We also give each rover a few hints: suggestions from simple path planners about where the nearest unexplored ground is. A rover can follow a hint or ignore it. It's never told what to do.

## The idea we tested

**17. `idea-1`** — Afaq · about 27 s

Now, the idea we set out to test. It's about credit. When the whole team shares one score, every rover gets the same reward for every tile that reaches the lander, no matter who found it. The rover that discovered a whole new valley and the rover that spent the mission turning in circles get the same pat on the back. In principle, that makes it hard for each rover to work out which of its own choices actually helped.

**18. `idea-2`** — Afaq · about 19 s

So we proposed two changes. The first is personal credit. Each rover is paid for the part of the team's score that would disappear if it weren't there. If you delivered something nobody else would have, you get the credit. If a teammate would have brought it home anyway, you don't.

**19. `idea-3`** — Afaq · about 23 s

The second change is about timing. Normally a rover is only rewarded when its map actually reaches the lander, which can be long after the moment it found something. So we added a small bonus at the moment of discovery. It's paid back later, when that ground is delivered, so the total never changes. The reward just arrives sooner.

**20. `idea-4`** — Afaq · about 15 s

We expected these two changes to help the team learn faster and do better: rovers spreading out instead of mapping the same ground twice, sends at better moments, more of the map home sooner, and an edge that grows as the team gets bigger.

## What the feedback changed

**21. `feedback-1`** — Raiqah · about 26 s

Before we started, the feedback on our proposal changed the experiment in a few important ways. The first was the baseline. We'd planned to compare against a flat reward: one point per tile delivered. But that changes two things at once. So our main comparison is now against the very same learning setup with one shared team score, and the flat reward stays as an extra comparison.

**22. `feedback-2`** — Raiqah · about 13 s

The second was sending. We'd planned for a rover to pick who to send to. But receiving costs nothing, so sending to everyone in reach is never worse. Now every send is a broadcast.

**23. `feedback-3`** — Raiqah · about 27 s

The third was the discovery bonus. The way we first wrote it, a rover would actually lose points when it relayed its map to a teammate, which is exactly the behaviour we wanted to encourage. We switched to the fix the feedback suggested: the bonus only shrinks when ground actually reaches the lander. And we removed everything that tied the brain to exactly three rovers, so we could test the same brain with two, four or five.

## How we tested it

**24. `test-1`** — Raiqah · about 20 s

Then we tested it, and we tried hard to make the test fair, including against ourselves. Every learning setup was trained five separate times, from scratch, for about eight million steps of practice each. From each run we kept the version that did best on a separate set of check maps it never practised on.

**25. `test-2`** — Raiqah · about 28 s

The final scores come from fresh maps, generated only after we had locked our plan. Before any of them existed, we wrote down every comparison we'd make, and which way we expected each one to go, and committed it to our repository. The maps were then generated from a public random number that was published after that commit. So there was no way for us to choose maps, or training runs, that happened to suit our idea.

**26. `test-3`** — Raiqah · about 12 s

Every result comes with a range: how far it might move if we'd drawn different maps or trained different runs. When that range doesn't include zero, we treat the difference as real.

**27. `test-4`** — Raiqah · about 20 s

We also compared against strategies written by hand. The first is the relay strategy from our proposal. Head for the nearest unexplored ground. Send home when you can see the lander, or pass to a teammate who's closer to it when you can't. And when you're carrying too much, drive back.

**28. `test-5`** — Raiqah · about 20 s

The second is the strongest hand-written rule we could find, tuned by a computer search through tens of thousands of variations. That one is a much tougher opponent. Everything you'll see from here on comes from the locked-in tests, and the missions we replay are real test missions, on a map picked by a fixed rule.

## Result one: learning works

**29. `result1-1`** — Raiqah · about 17 s

So, the first question: can rovers learn this at all? Here's a real test mission. On the left, our hand-written relay strategy. On the right, a team that learned. Same map, same starting positions.

**30. `result1-2`** — Raiqah · about 16 s

Watch how quickly the learned rovers split up, each heading off in its own direction, and watch the flashes: those are sends. The lit-up ground is the lander's map. The learned team reports home often, so its map keeps growing the whole way through.

**31. `result1-3`** — Raiqah · about 24 s

Across all two hundred and fifty-six test maps, the relay strategy scores about thirty-five. Our method scores fifty-one. That's a gap of sixteen points, and every one of the five training runs beats it. On the small map, where we can measure finishing, the learned team finishes ninety-one percent of maps, against eighty-two for the relay strategy.

**32. `result1-4`** — Raiqah · about 18 s

And it holds everywhere we looked: maps crowded with rocks, nearly empty maps, smaller maps, bigger maps, two rovers, five rovers. In every one, the learned team beats the relay strategy, usually by ten to seventeen points.

## What the learned rovers actually do

**33. `behave-1`** — Ian · about 8 s

So what are the learned rovers actually doing differently? Three things stand out when you watch them, and the numbers back them up.

**34. `behave-2`** — Ian · about 20 s

First, they talk a lot. A learned team sends about a hundred and thirty times per mission, roughly twice as often as our relay strategy. Not every send carries something new, about three out of four do, but the lander's map keeps growing the whole time, instead of in big, late jumps.

**35. `behave-3`** — Ian · about 20 s

Second, they lean on each other. Nearly half of everything that reaches the lander gets there through a teammate relay. For the relay strategy, which was designed around relaying, it's under a third. And when we took relaying away, that half didn't just find another way home. The score dropped.

**36. `behave-4`** — Ian · about 26 s

Third, and this one surprised us, they don't avoid each other's ground much better than the relay strategy does. About half of the ground they see is seen by more than one rover. The best hand-written rule keeps that down to about a third. So the learned teams win mostly by reporting early and often, not by dividing up the map more cleverly. That's also a hint about where there's still room to improve.

## Result two: the idea we proposed

**37. `result2-1`** — Afaq · about 12 s

Now the question we actually set out to answer. Does personal credit, together with the discovery bonus, help a team learn better than one shared score? It doesn't.

**38. `result2-2`** — Afaq · about 23 s

With one shared team score, the learned team scores fifty-three point four. With a flat point per tile, fifty-three point seven. With our method, fifty-one point three. That's about two points worse than either, and the ranges are nowhere near zero. All five of our method's training runs came in below both of the other averages.

**39. `result2-3`** — Afaq · about 14 s

On the small map it's the same story. With one shared score, the team finished ninety-five percent of maps. With our method, ninety-one percent, and on average its missions ran about thirty ticks longer.

**40. `result2-4`** — Afaq · about 10 s

To find out which part was responsible, we trained all four combinations: with and without personal credit, and with and without the discovery bonus.

**41. `result2-5`** — Afaq · about 18 s

The discovery bonus made no measurable difference to anything. Personal credit was the part that mattered, and it hurt. Teams trained with it finished fewer maps, took longer, and, the opposite of what we predicted, mapped more of the same ground twice.

**42. `result2-6`** — Afaq · about 15 s

We also expected personal credit to matter more as the team grew. That went the other way too. Tested with two rovers, the gap is too small to call. With five, our method is more than three points behind.

**43. `result2-7`** — Afaq · about 21 s

So that's a clear answer, and it's the opposite of our prediction. We don't know for certain why. Our best guess is that the coach already does most of the work. Because it sees the whole situation during practice, one shared score isn't nearly as confusing as we thought it would be, and the personal score mostly adds noise.

**44. `result2-8`** — Afaq · about 23 s

There's a lesson about testing here, too. In our earlier, shorter experiments, about a million steps of practice with a simpler setup, personal credit actually looked like it helped. With eight times more practice and a stronger learning setup, that advantage disappeared, and then reversed. A short pilot can point you the wrong way.

## Result three: what did matter

**45. `result3-1`** — Ian · about 19 s

So if personal credit isn't what makes a team good, what is? The first thing is communication. When we only let rovers send straight to the lander, with no relaying through teammates, scores dropped by more than two points, and the rovers mapped the same ground twice far more often.

**46. `result3-2`** — Ian · about 29 s

We also checked whether the learned rovers actually use what they hear. We took trained teams and, at test time only, hid incoming maps from their brains. The maps still got passed along; the rovers just couldn't read them. Scores dropped by about two points. When we switched relaying off entirely, they dropped by about six. These rovers really do listen to each other, and they depend on each other to carry messages home.

**47. `result3-3`** — Afaq · about 17 s

The second thing is memory. Our rovers carry a map of everything they and their teammates have seen. We tried replacing it with only what a rover can see right now, plus a learned short-term memory. On the small map, that version scored five points lower.

**48. `result3-4`** — Afaq · about 17 s

The coach helps in a quieter way. Without it, teams scored about the same, but far more of their sends were wasted, carrying nothing new. With the coach, three out of four sends were useful. Without it, barely more than half.

**49. `result3-5`** — Afaq · about 20 s

And how much is perfect timing worth? We tried giving rovers free, automatic sending to everyone in reach, every single tick, so nobody ever has to stop to send. Those teams finished about fifty ticks sooner on average. So deciding when to send still costs the learned rovers real time.

**50. `result3-6`** — Afaq · about 17 s

The biggest single improvement came from how a rover reads its map. Our proposal described a small image-reading network: the rover looks at a close-up of the ground around it, plus a zoomed-out view of the whole map, a bit like a driver glancing between the road and a mini-map.

**51. `result3-7`** — Afaq · about 13 s

With that, the same method scored fifty-five point six, four points higher than the simpler brain, and better on every kind of map we tried. It was the best team in our main round of tests.

## A second round of tests

**52. `add-1`** — Raiqah · about 11 s

That left three fair questions, and our proposal had actually planned for all three, so we ran them as a second round of locked-in tests, in exactly the same way.

**53. `add-2`** — Raiqah · about 27 s

First, we'd never tuned how much personal credit to mix in. Our proposal said we'd try mixing in half, three quarters, or all of it, and keep whichever did best on the check maps. Half did best on the check maps, and on the test maps it beat three quarters by about a point. But it still came in about a point below one shared score. The less personal credit we mixed in, the better the team did.

**54. `add-3`** — Raiqah · about 38 s

Second, the image-reading brain had only been trained with our method. A fair comparison needs the same brain on both sides, so we trained it with one shared score, and with the flat reward, too. The image-reading brain helped every reward, by three to four points. But with the same brain on both sides, one shared score still beat personal credit by about a point, the flat reward beat it by a little more, and the gap grew with bigger teams. The best teams in the whole study turned out to be the image-reading brain with a shared score or a flat point per tile, at about fifty-seven.

**55. `add-4`** — Raiqah · about 28 s

Third, our proposal said that if credit assignment didn't help at this scale, we'd repeat the comparison with a bigger team. So we trained both versions with five rovers from the very start. With five rovers, personal credit did make the rovers overlap a little less, which is the one prediction of ours that held up in this round. But the team still scored nearly three points lower, and the gap was no smaller than with three rovers.

## Against the best hand-written rule

**56. `hand-1`** — Raiqah · about 18 s

Last comparison: the image-reading teams against the strongest hand-written rule. Here's one of them on our replay map, where the hand-written rule actually comes out ahead. Single missions vary a lot, which is exactly why every result in this talk comes from hundreds of maps.

**57. `hand-2`** — Raiqah · about 39 s

Averaged over all two hundred and fifty-six test maps, it's close, and it depends on what you care about. On our score, how much gets home and how soon, the best learned team, the image-reading brain with a flat point per tile, averages fifty-seven point three, against fifty-two point four for the hand-written rule. But by the end of the mission, the hand-written rule has delivered more: about eighty-nine percent of the map, against eighty-seven. The learned rovers report early and often. The hand-written rule is slower to report but more thorough. Which one you'd want depends on the mission.

## What we learned

**58. `end-1`** — Afaq · about 17 s

So, what did we learn? First, learning works here, and it works well. A team that learned from scratch beat our hand-written relay strategy on every kind of map we tried, and it holds its own against a rule that took tens of thousands of tries to tune.

**59. `end-2`** — Afaq · about 19 s

Second, the idea we proposed didn't help. Personal credit made learning slightly worse, and the discovery bonus did nothing we could measure. Even with the mix tuned, the image-reading brain on both sides, and a bigger team, one shared score came out ahead every time.

**60. `end-3`** — Afaq · about 12 s

Third, what did matter was what the rovers could see and say: being able to relay through teammates, keeping a shared map in memory, and reading that map with the right kind of network.

**61. `end-4`** — Afaq · about 11 s

And fourth, how you test matters. Our early, short experiments pointed one way. Longer, careful, locked-in tests pointed the other.

**62. `end-5`** — Afaq · about 21 s

If we kept going, we'd add a radio range limit, so distance matters and not just line of sight, and try relay beacons that rovers could drop to stretch their reach. We'd also try longer missions on bigger maps, to see whether credit assignment finally starts to matter when the team is really large. Thanks for watching.
