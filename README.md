# fightprob

Real-time event-probability estimation for MMA fights, from round statistics and
single-camera broadcast video, evaluated against exchange prices.

The model predicts the winner while a fight is still in progress. It is scored at fixed
checkpoints (the end of each round, and every 30 seconds where video exists) against the
pre-fight market favourite, the stat-sheet leader, and the live Kalshi price.

This is a research project. It places no orders and holds no real money.

## Status

On the 58 newest fights (17 October to 21 November 2026, 110 round breaks) the model picked the
eventual winner at 76.4% of round breaks (95% interval 66.4% to 85.7%), against 68.2% for both
Kalshi and Polymarket at the bell, and its log-loss was 0.4576 against their 0.5077 and 0.5111.
Log-loss is the measure the model is tuned on: it rewards being confident and right and punishes
being confident and wrong. Over all 260 fights since 1 April 2026 the model picks 74.0% and the
markets lead it, Kalshi at 77.5% and Polymarket at 77.1%. In paper replays at $100 a card, its
prop-market rules made +$969 on $3,167 across 41 cards, +30.6% (+10.8% to +50.3%).

The current model, the winner of a [16-model
knockout](#the-prior-updating-model-from-a-16-entrant-knockout), replaced the previous one on
7 November 2026.

Since 13 November a second model works inside the round: every 30 s it updates the last
round-break reading from the knockdowns, takedowns, submission attempts and reversals the feed
logs. On May 2023 to April 2025 it passed a gate fixed in advance, with log-loss 0.0071 below
holding the last reading (0.0004 to 0.0138) and 0.165 below it at the first moment after a
knockdown. Kalshi stays 0.060 ahead of it across the priced moments of May 2025 to October 2026
and is level with it after a knockdown. The paper trader doesn't use it.

The tables below were frozen on 23 October 2026 on data to 10 October 2026; the data now runs
to 21 November 2026. In short:

- **The stats-only winner model** picks the winner at 75.8% of the 1,941 round breaks of the
  1,000 most recent fights to 10 October (76.0% for the current model), against 68.1% for the
  pre-fight favourite and 70.4% for the stat-sheet leader (both gaps exclude zero). Either of
  the previous model's two strongest parts on its own, the simulator or the boosted classifier,
  does as well as its full stack.
- **The market is better.** At the bell Kalshi's price is 4.2 points more accurate (1.2 to
  7.6) on the 814 round breaks it priced, and the round statistics add nothing detectable to it.
  The current model trails by the same 4.2 points and by 0.038 in log-loss where the previous
  one trailed by 0.046. On the 110 round breaks of the 58 newest fights the order flips: the
  model's log-loss is 0.4576 against Kalshi's 0.5077.
- **Paper trading** on where the model and Kalshi's prop markets disagree (decision, distance,
  "lasts") made money in backtests and in paper replays of 41 past cards (+30.6% at $100 a
  card, +10.8% to +50.3%); the two live paper cards in October, at $1,000 a card with the
  previous model, lost $774 and $84. The third, on 5 December at $100 a card, ran while UFC's
  feed was about ten minutes behind the fights; re-scored from its live orders with the 5-cent
  price floor added after it, the card made +$26 on $110 (+24%).
- **Video:** the fight clock, poses and which fighter is which work on broadcast uploads; the
  position rule (seconds at distance, in the clinch and on the ground) passed a test fixed in
  advance on 45 unseen fights; a strike spotter learned from UFC's per-round counts did not
  (no-go on its development fights); the impact head was not started; and a paper trader that
  buys only where the video agrees with the feed did worse than the plain model on 39 past cards.
- **Tried and not kept:** judges' known biases and per-judge leanings, fighters' records with the
  judges, finish histories and styles, weight class, position times, sportsbook method prices,
  age and reach. None cleared its bar on validation.
  Three more missed gates fixed in advance on 13 November 2026: a finish-risk shift for
  five-round fights (fitted near zero; distance log-loss -0.0010, -0.0020 to +0.0000, on 518
  round breaks); training on round statistics perturbed like the live feed's revisions (0.0029
  better on statistics as read, 0.0033 worse on final ones, where its gate allowed 0.0030); and
  five signals from the stored poses (guard, hand speed, forward movement, stance and lean),
  which did not predict the gap between Kalshi's price and the model's for fights left out
  (correlation +0.117, -0.104 to +0.294, on 107 round breaks of 50 fights).
  On 14 November frozen image features of each fighter (DINOv2-small, 75 stored fights) also
  showed nothing at the round level: correlation with the same gap -0.187 (-0.381 to +0.041) on
  114 round breaks.
  Two retests followed that afternoon, each with a new gate. Perturbed training passed on 1,012
  later round breaks by the width of its interval (-0.0030 as read, -0.0058 to -0.0001) and lost
  on the four newest cards, so it is not adopted. A knockdown probe on the same encoder passed
  once it read one crop around everyone in the cage: 23 of 34 knockdowns at 24 false alarms an
  hour of video. On every fight it never saw, it now finds 39 of 53 knockdowns, 74% (60% to
  84%), at the same rate of false alarms.
  Four later ideas lost or missed their gates: the winner of a 32-entrant arena of model changes
  (+0.0004 log-loss, -0.0005 to +0.0013), buying the knockdown scorer as the feed logs it
  (-55.5%), buying "by submission" after a submission attempt (-54.1%) and cross-venue
  arbitrage (-12.2%), the last three in paper replays.

What is built: data, market backfill and the stats-only winner model, measured against the
live Kalshi and Polymarket prices. The video work's first step ran on 30 fights: the fight clock is read off the broadcast (the official
rounds and finish time on all 30), and the seconds spent at distance, in the clinch and
on the ground are estimated from pose, to within 11 seconds a round of UFC's own
figures on fights the thresholds never saw, and 14 seconds on 45 later fights tested once
against a gate fixed in advance. Where both fighters are in view they are
told apart by two cues that agree 98% of the time, and which of them is the red corner
was confirmed on 14 fights, by eye and by their stance. A second pass takes the camera's
movement out, so each fighter's own steps can be measured, and tells two tangled fighters
apart well enough to say who was on top on the ground (UFC's controller in 34 of 38 rounds).
Every fight since May 2025 can be replayed on one page beside both venues' prices. A cross-venue research engine
compares Kalshi and Polymarket quotes in simulation, and a paper-trading test covers
the case where the model sides with one venue against the other.

## Results so far

The current model against both venues' prices at the bell, on fights after the data it was
built on. Each cell gives the share of round breaks where it picked the eventual winner, then
log-loss (lower is better):

| Fights | Round breaks / fights | Current model | Kalshi | Polymarket |
|---|---|---|---|---|
| 17 October to 21 November 2026 (newest) | 110 / 58 | 76.4% (66.4 to 85.7), 0.4576 | 68.2%, 0.5077 | 68.2%, 0.5111 |
| 1 April to 10 October 2026 (sealed) | 383 / 202 | 73.4% (68.1 to 78.6), 0.5322 | 80.2%, 0.4772 | 79.7%, 0.4745 |
| Both | 493 / 260 | 74.0% (69.3 to 78.7), 0.5156 | 77.5%, 0.4841 | 77.1%, 0.4828 |

Each venue's figures count only the breaks it priced: all 110 in the newest window, 378 and 375
in the sealed one, 488 and 485 in both. On the newest fights the model leads both venues; over
all 260 the markets lead. Against the previous model the current one's log-loss is 0.0213 lower
over the 260 fights. Read once, that gap's interval is -0.0394 to -0.0046; read every week, with
an interval that stays valid however often it's checked, it's -0.0478 to +0.0052, so the weekly
scorecard can't call it yet.

Share of correct winner picks at each round break, among fights still in progress. No
video is involved yet. The model stacks three predictors: a simulator (finish risk for
each remaining round, plus a decision probability from estimated scorecards), a boosted
classifier on the state of the fight, and a logistic regression. Everything is fitted on
fights before 7 October 2023 and tested on the 1,000 most recent fights that have a
pre-fight price. Each table gives the model as it stood before November 2026 (the previous
model) and, beside it, [the prior-updating
model](#the-prior-updating-model-from-a-16-entrant-knockout) that replaced it (the current
model). The knockout designed the current model on fights from May 2023 to April 2025 and
picked it on fights from September 2025 to March 2026, all of them among these test fights,
so its figures in these tables describe it without testing it. Its tests are the sealed fights
and the fights after 10 October 2026, both in that section.

| After round | Test fights | Previous model | Current model | Pre-fight favourite | Stat-sheet leader |
|---|---|---|---|---|---|
| 1 | 1,000 | 71.3% | 71.7% | 68.6% | 66.9% |
| 2 | 790 | 79.9% | 79.5% | 68.9% | 72.7% |
| 3 (five-round fights) | 80 | 83.8% | 86.3% | 60.0% | 78.1% |
| 4 (five-round fights) | 71 | 84.5% | 85.9% | 60.6% | 83.1% |

Across all 1,941 test checkpoints the previous model picks 75.8% correctly and the current
model 76.0% (log-loss 0.4886 and 0.4797), against 68.1% for the favourite and 70.4% for the
stat-sheet leader; each model's gap to each baseline has a 95% bootstrap interval, clustered by
fight, that excludes zero. Two caveats: after round 1 the previous model's lead over the
favourite alone (+2.6 points) is not conclusive, and after rounds 3 and 4 the samples
are too small to separate either model from the stat-sheet leader.

The scorecard model on its own agrees with the majority of the three judges on 85.8% of
held-out rounds, against 77.4% for the stat-sheet leader.

Tried and dropped, because they did not help on the validation period: fighter history
profiles and position-time statistics (`--profiles` and `--positions` reproduce this).
On the hold-out that variant scores about one point higher after round 1, which is
within noise; the choice was made on validation and is not revisited on the test set.
More attempts, and the one change that is kept as an option, are under
[Attempts to improve the model](#attempts-to-improve-the-model).

The stat-sheet leader is whoever has landed more significant strikes so far. Reproduce
with `uv run fightprob eval model` and `uv run fightprob eval baselines`.

### What each part of the model contributes

The previous model's stack weights refitted on the validation period for every set of its three
base models, and scored on the same 1,941 test round breaks, each against the full stack (95%
intervals from resampling fights):

| Base models | Accuracy | Log-loss | Log-loss against the stack |
|---|---|---|---|
| Simulator + boosted classifier + logistic (the previous model) | 75.8% | 0.4886 | |
| Simulator + boosted classifier | 76.0% | 0.4886 | +0.0001 (-0.0030 to +0.0030) |
| Boosted classifier alone | 75.7% | 0.4858 | -0.0028 (-0.0084 to +0.0028) |
| Simulator alone | 75.9% | 0.4914 | +0.0028 (-0.0006 to +0.0059) |
| Logistic alone | 75.1% | 0.5021 | +0.0136 (+0.0048 to +0.0225) |
| Pre-fight favourite | 68.1% | 0.6087 | +0.1201 (+0.0953 to +0.1463) |

The two strongest parts are interchangeable: the simulator (finish risk and estimated
scorecards) and the boosted classifier on the state of the fight each match the stack alone,
and only the logistic regression is clearly weaker. The stack was kept because it was chosen
on validation and costs nothing.

The current model's weights are fixed (0.25, 0.25 and 0.5), and an evidence model stands where
the logistic regression stood. Here each set's weights are fitted on the validation period and
the set is compared with the current model itself:

| Base models | Accuracy | Log-loss | Log-loss against the current model |
|---|---|---|---|
| The current model (fixed weights) | 76.0% | 0.4797 | |
| Simulator + boosted classifier + evidence (fitted weights) | 75.9% | 0.4798 | +0.0001 (-0.0013 to +0.0015) |
| Evidence model alone | 75.9% | 0.4803 | +0.0006 (-0.0021 to +0.0032) |
| Boosted classifier alone | 75.8% | 0.4820 | +0.0023 (-0.0015 to +0.0062) |
| Simulator alone | 75.8% | 0.4871 | +0.0074 (+0.0022 to +0.0126) |

Fitting the weights gains nothing over the fixed ones, the evidence model alone matches the
whole, and the simulator alone is now the one part clearly weaker. The current model was
designed on some of these fights, so the table shows how its parts relate and says nothing
about its accuracy on new fights. Reproduce with `uv run fightprob eval ablation`.

### Against the live market

The hard baseline is the Kalshi price at the same moment. UFC's live feed logs the
wall-clock time of every round start and end, and on finishes the Kalshi tape reacts
within about a second of that log, so each round break can be timed exactly. The market
price is the volume-weighted trade price over the 15 seconds ending at the stated
offset from the bell. Test set: the 814 round breaks of 425 test fights that have a
Kalshi market (May 2025 onwards), leaving out the few rounds the feed logs as shorter
than 295 s or longer than 720 s, which no real round is.

| | Correct picks | Log-loss |
|---|---|---|
| Previous model (round statistics only) | 75.1% | 0.506 |
| Current model (round statistics only) | 75.1% | 0.498 |
| Kalshi, 60 s before the bell | 76.1% | 0.488 |
| Kalshi, at the bell | 79.3% | 0.460 |
| Kalshi, 60 s after the bell | 78.9% | 0.457 |
| Equal blend of previous model and Kalshi (+60 s) | 77.9% | 0.463 |
| Equal blend of current model and Kalshi (+60 s) | 77.5% | 0.459 |
| Pre-fight favourite | 67.1% | 0.625 |
| Stat-sheet leader | 70.5% | |

**The market is better than the model.** At the bell the previous model trails by 4.2 points
(95% interval 1.2 to 7.6, resampling fights) and by 0.046 in log-loss (0.014 to 0.080).
The model with the whole round's statistics is about level with the price from a minute
before the round ended (1.0 points behind, interval -4.5 to +2.3). Averaging the model
with the price does not improve on the price (log-loss +0.007, interval -0.010 to
+0.024), so round statistics add nothing detectable to what the market already knows.
That is the gap the video work has to close. Two caveats: the model uses the final
official statistics, which the live feed revises after each round, and the
samples after rounds 3 and 4 are 35 and 32 fights. Reproduce with
`uv run fightprob eval market`.

The current model trails the price at the bell by the same 4.2 points (1.0 to 7.5) and by
0.038 in log-loss (0.006 to 0.072), and its blend with the price is level with the price
(log-loss +0.002, -0.015 to +0.019). The knockout picked the current model on some of these
fights, so the narrower gap describes them and the market still wins on them.

### The model, Kalshi and Polymarket side by side

Polymarket's public trade prints for the same fights are read the same way as Kalshi's.
Where both venues have a recent trade at a round break, 30 seconds after the bell (581
round breaks of 308 test fights, 15 November 2025 to 10 October 2026):

| | Correct picks | Log-loss |
|---|---|---|
| Previous model (round statistics only) | 75.6% | 0.497 |
| Current model (round statistics only) | 75.9% | 0.490 |
| Kalshi | 79.0% | 0.452 |
| Polymarket | 78.7% | 0.452 |

| Pair | Same pick | Mean gap in probability | More than 5 points apart | More than 10 |
|---|---|---|---|---|
| Kalshi and Polymarket | 97.2% | 1.7 points | 3.1% | 0.7% |
| Previous model and Kalshi | 82.4% | 11.5 points | 63.9% | 41.8% |
| Previous model and Polymarket | 82.8% | 11.5 points | 64.5% | 42.0% |
| Current model and Kalshi | 82.8% | 11.7 points | 64.9% | 42.3% |
| Current model and Polymarket | 82.4% | 11.7 points | 63.7% | 41.7% |

The two venues are the same price for practical purposes: Polymarket minus Kalshi is
-0.3 points of accuracy (95% interval -1.7 to +1.1) and 0.000 in log-loss (-0.004 to
+0.004). All three pick the same fighter at 81.2% of these round breaks. Either model
usually picks the same fighter as the venues but sits about 11 points away from them,
and it is the less accurate of the two views: the current model is 0.038 behind Kalshi in
log-loss here (0.002 to 0.075). Reproduce with `uv run fightprob eval venues`.

One fight in full, from the 10 October 2026 card (the previous model, fitted on earlier
fights only): `uv run fightprob eval fight allen duncan`.

| P(Brendan Allen wins) | Model | Kalshi | Polymarket |
|---|---|---|---|
| Before the fight | 0.515 | 0.515 | 0.509 |
| After round 1 | 0.402 | 0.469 | 0.500 |
| After round 2 | 0.591 | 0.753 | 0.736 |
| After round 3 | 0.560 | 0.738 | 0.749 |
| After round 4 | 0.245 | 0.792 | 0.780 |

Allen won by submission in round 5. After round 1 the model and Kalshi leaned to Duncan
and Polymarket was level; after rounds 2 and 3 all three had Allen; after round 4 the
model switched to Duncan on the round's statistics while both venues stayed with Allen.
On the same card the opposite happened in Godinez against Souza: the model held Godinez
at 0.77 and 0.69 at the two breaks while both venues fell below 0.15, and Godinez won a
unanimous decision. One fight proves nothing either way; the tables above are the
evidence.

### Inside the round

Between round breaks the feed logs each knockdown, takedown, submission attempt and reversal with
the second it happened. A second model starts from the round-break model's last reading (the
pre-fight price in round 1) and updates it every 30 s from what each fighter has done so far in
the round. Its chance for a fighter can only rise with the last reading, with a knockdown lead and
with how recently that fighter last scored a knockdown. Fitted on fights from January 2019 to April 2023
and scored once on May 2023 to April 2025, it had to beat holding the last reading over all
moments and at the first moment after each knockdown, under a gate fixed in advance. It passed
both:

| Moments, May 2023 to April 2025 | Moments | Fights | In-round model | Holding the last reading | Change (95% interval) |
|---|---|---|---|---|---|
| All | 16,572 | 788 | 0.4996 | 0.5066 | -0.0071 (-0.0138 to -0.0004) |
| First after a knockdown | 146 | 134 | 0.4139 | 0.5785 | -0.1646 (-0.2266 to -0.0977) |

The gain grows through the round, from -0.0010 in its first minute to -0.0150 in its last. Against
Kalshi at the same moment (the volume-weighted price over the 15 s before it), on fights from May
2025 to 10 October 2026 with every model fitted before May 2025:

| Moments with a Kalshi trade in the 15 s before | Moments | Fights | In-round model | Holding | Kalshi | Model minus Kalshi |
|---|---|---|---|---|---|---|
| All | 11,165 | 608 | 0.5248 | 0.5289 | 0.4647 | +0.0601 (+0.0365 to +0.0844) |
| First after a knockdown | 143 | 126 | 0.4976 | 0.6067 | 0.5067 | -0.0091 (-0.0693 to +0.0538) |

The first table is a test on fights the model never saw. The second describes fights the model
knockout already used: the market stays well ahead across all moments, and after a knockdown
the two are level. Both flatter the model a little. It counts an action from the second the feed logged it,
though the live feed posts actions some seconds later, and a moment's clock time is the round's
logged start plus the seconds gone, which runs early when a round is paused. The paper trader
doesn't use the model. Reproduce the second table with `uv run fightprob eval inround`.

Buying the knockdown scorer's winner contract where this model sat 0.10 above Kalshi's ask
(`paper rehearse --knockdowns`) lost in paper replays: -55.5% (-76.8% to -30.1%) on the 35
recorded cards and -85.3% (-100.0% to -59.0%) on the 5 cards after 10 October. More than half
of its buys came after a stoppage that the market had already priced and the feed had not yet posted, so the
live paper trader leaves the rule off.

### Attempts to improve the model

Every variant was compared with the current model on the validation period only (981
fights, 2021 to 6 October 2023; current model log-loss 0.5035, accuracy 74.7%), paired
by fight. A change is adopted only if its interval excludes zero.

| Change | Log-loss change (95% interval) | Verdict |
|---|---|---|
| Sportsbook method-of-victory prices (decision, knockout, submission per fighter) | +0.0009 (-0.0032 to +0.0049) | No gain |
| Age and reach | +0.0006 (-0.0025 to +0.0039) | No gain |
| Weight division and women's bouts | +0.0008 (-0.0018 to +0.0036) | No gain |
| All three together | +0.0006 (-0.0039 to +0.0052) | No gain |
| Eight other model families in place of the boosted classifier | -0.0008 to +0.0006 | None clears zero |
| Training on the 1,300 fights from 2018 on instead of all 4,200 | 0.0000 (-0.0068 to +0.0068) | The model is not short of data |
| Refitting on newer fights (15 months fresher; the last 534 validation fights) | -0.0038 (-0.0106 to +0.0016) | Small, consistent, not conclusive |

The method prices do carry information: they improve a prediction of whether the fight
goes the distance (log-loss -0.0086, interval -0.0180 to -0.0001). That does not move
the winner prediction, because who wins depends only weakly on how.

The refit was the one candidate taken to the test fights, once. Refitting the base
models every six months, instead of freezing them in October 2023, gives 76.0% against
75.8% over the 1,000 test fights (+0.25 points, interval -0.3 to +0.8; log-loss -0.002,
-0.005 to 0.000), and 74.2% against 72.8% over the 202 most recent (+1.3 points, 0.0 to
+2.7). The direction matches validation and the size is within noise, so it is offered
as an option (`--refit-months 6`), not claimed as a gain.

**Judges, finishes and styles (22 October).** Measured on fights before the test period,
judges lean a little to a home fighter in front of a crowd (+0.07 in log-odds a round, not
established; gone in the empty arenas of 2020-21), not at all to the previous round's
statistical winner, and to the betting favourite about as much as the model already allows;
and the three judges of a fight lean the same way across its rounds beyond the statistics. None
of it improved the model on validation: a home-fighter feature (+0.0006 judge-round log-loss), a
recalibrated favourite (+0.0004), a lean shared across the fight in the decision simulator
(-0.0058, -0.0162 to +0.0032). Nor did the feed's position times, fighters' finish histories,
weight class, style profiles (how each wins and loses, pace, submission attempts, takedown
defence) or matchup terms improve whether a fight goes the distance; weight class came closest
(-0.005, -0.013 to +0.003). Any added column costs this boosted model a little on its own (a
placebo of 14 noise columns: +0.003 to +0.009), so styles, about 0.01 better than noise on the
winner, may carry some information without beating the model.

**Fighters and judges in the scorecard model (29 October).** Three more candidates were scored
on validation judge-rounds (8,226 rounds, 2021 to 6 October 2023) under a rule fixed in advance,
and none is kept:
- **A fighter's record with the judges:** how many more rounds than their statistics they won
  before. It points the right way but is not shown: -0.0016 judge-round log-loss, -0.0038 to
  +0.0004.
- **The leanings of the judges named in earlier decisions on the same card:** -0.0004, -0.0009
  to +0.0001. UFC's feed names a fight's judges only with its result, but by the later fights
  of a card most of the night's judges are known.
- **Weighting recent rounds more:** worse within the training years at every half-life tried.

Even the actual judges' own leanings do not help (+0.0002), so the scorecard model is unchanged.

A model that also reads the Kalshi price does beat the current model on new fights.
With weights fitted on fights before April 2026 (0.95 on the price at the bell, 0.42 on
the model) and scored on the 202 fights after: 78.0% against 73.0% (+5.0 points,
interval +1.0 to +9.0). It is still worse than the price by itself (80.2%; -2.1 points,
-4.1 to -0.3), so the best available predictor on these fights is the market price,
and the statistics add nothing to it. Reproduce with
`uv run fightprob eval market --anchor-from 2026-04-01`.

The last round of changes, 32 entrants tested against each other in late November 2026, left the
model as it is: the winner scored +0.0004 log-loss over 260 fights (-0.0005 to +0.0013) and failed
its gate, which was fixed in advance. The data on hand supports only changes far smaller than 260
fights can detect, about 0.02 in log-loss.

### The prior-updating model from a 16-entrant knockout

From 29 October to 7 November 2026, 16 agents each changed the model on a branch of their own
and met in a single-elimination knockout, every match going to the lower log-loss on hidden
fights from September 2025 to March 2026. The winner, entrant F09, replaced the logistic
regression and retuned the rest:

- An evidence model takes the logistic regression's place. It fits a ridge logistic regression
  per round break (breaks 3 and later share one fit) that starts from the pre-fight price's
  log-odds and adds the rounds so far: the scorecard lead, saturating shares of strikes, control
  and takedowns, plus terms for body and ground strikes, five-round fights, pace, women's bouts,
  and light heavyweight and up.
- The boosted classifier also reads the evidence model's log-odds.
- The round scorer, the future-round scorer and the boosted classifier can only raise fighter
  A's chance as A's prior, statistics or scorecard lead grows; strike and takedown attempts
  stay free.
- The finish-risk model is shallower (depth 3, at least 120 rows a leaf, 100 trees), and the
  future-round scorer gets 300 trees.
- The stack uses fixed weights, 0.25 on the simulator, 0.25 on the boosted classifier and 0.5
  on the evidence model, because weights fitted on one two-year stretch did worse on the other.

Log-loss at the round breaks, the last three windows counting only breaks with a Kalshi or
Polymarket price at the bell:

| Fights | Round breaks | Previous model | This model | Change (95% interval) |
|---|---|---|---|---|
| May 2023 to April 2025 | 1,210 | 0.4693 | 0.4588 | -0.0105 (not computed) |
| May to August 2025 | 147 | 0.4740 | 0.4687 | -0.0053 (-0.0309 to +0.0216) |
| September 2025 to March 2026 | 305 | 0.4712 | 0.4675 | -0.0037 (-0.0231 to +0.0133) |
| April to 10 October 2026 | 378 | 0.5537 | 0.5324 | -0.0213 (-0.0458 to +0.0010) |
| 17 October to 7 November 2026 | 69 | 0.5695 | 0.5157 | -0.0538 (-0.0983 to -0.0167) |

The knockout picked this model on the September to March fights, so its figure there flatters
it. The April to October fights stayed sealed until the final, and the referee scored them
once: the interval still just includes zero, and the gap to the price at the bell narrows from
+0.0765 to +0.0551 against Kalshi and from +0.0798 to +0.0584 against Polymarket.

The last row is the four cards held after the data the knockout used, 38 fights that reached a
round break. The same referee scored them on 12 November 2026 with only its two dates moved,
and the change is the first whose interval excludes zero. On those 69 round breaks the model's
log-loss is also below both venues' at the bell (0.5330 for Kalshi, 0.5320 for Polymarket), by
a margin 38 fights cannot tell from zero (-0.0173 against Kalshi, -0.0934 to +0.0564). Three
things keep this a first reading: the model read the final official statistics, which the
live feed revises after each round; the row grows by a card a week and will be read again each
time; and these cards were hard for everyone, the market included.
For the change against the model before it, an interval that stays valid however often the row
is read has to be wider. One that assumes only the values' bounds runs from -1.83 to +1.74 on
these 38 fights. A narrower one (an asymptotic confidence sequence) was checked on 14 November
2026 against streams of 500 fights drawn from real differences with their mean removed: it
wrongly excluded zero in at most 3.2% of them, where a plain 95% interval read after every card
did in 20% to 34%. Over the 260 fights since 1 April 2026 that chose nothing (the sealed window
and the six cards to 21 November) it gives -0.0213 (-0.0478 to +0.0052), with zero inside at
each of 30 weekly looks. So the gain over the previous model holds for a single reading of those
fights (-0.0394 to -0.0046) and not yet for repeated ones. If later fights resemble these, half
of the redrawn streams get there by about 349 fights.
With the six cards to 21 November (110 round breaks of 58 fights) the model's log-loss is
0.4576, below Kalshi's 0.5077 and Polymarket's 0.5111 ([Results so far](#results-so-far)).

### Paper trades when one venue is the outlier

If the model sits within 5 points of one venue and at least 10 from the other, the far
venue is treated as mispriced: the fighter it underprices is bought there ($100), and
the other fighter is bought on the near venue as a hedge, contract for contract.
Positions are held to settlement and pay taker fees on both venues. An order is filled
only against later trades in which someone else bought the same fighter at or below its
limit, so fills are an upper bound. No real order is placed anywhere.

Across 578 round breaks of 308 fights on both venues, the rule fired 6 times and 3
orders filled.

| Strategy | Signals | Filled | Paid | Profit |
|---|---|---|---|---|
| Far venue only | 6 | 3 | $206 | +$239 |
| With the hedge | 6 | 3 | $490 | -$45 |
| Model against Kalshi alone, same thresholds, wherever Kalshi has a fresh price | 434 | 303 | $28,792 | +$1,213 (95% -$5,031 to +$8,729) |
| Venues 6 points apart, no model, hedged | 40 | 15 | $1,454 | -$484 (95% -$1,072 to +$120) |

**There is no evidence of a profit here.** The +$239 is one 20-cent underdog that won;
the other two filled trades lost. Looser thresholds give up to 83 signals, and every
interval on their profit includes zero, with the sign changing from one setting to the
next. The rule rarely fires because the venues are within 5 points of each other at
97% of round breaks while the model is typically 11 points from both. Further limits:
Polymarket's trade times run about 5 seconds behind Kalshi's (median over 269
finishes), so some gaps seen right after the bell are clock, not price; seven fights
that ended in a draw or no contest are left out; and the model uses the final official
statistics. Reproduce with `uv run fightprob eval outlier`.

### Where the model's bets paid, and whether it lasted

A wider test of the same question: one $100 paper bet on the model's side at Kalshi at
every round break where the model and the price differ by at least 5 points, filled
and settled as above. Over the whole Kalshi era that is 457 bets in 306 fights.

| Fights | Bets | Paid | Profit | Return (95% interval) |
|---|---|---|---|---|
| All, May 2025 to October 2026 | 457 | $42,898 | +$454 | +1.1% (-16.0% to +19.0%) |
| Before April 2026 | 206 | $17,461 | +$4,244 | +24.3% (-6.3% to +56.6%) |
| From April 2026 | 251 | $25,437 | -$3,790 | -14.9% (-33.2% to +5.1%) |

The model made money on the earlier fights and lost it on the later ones. 48% of bets
won, and the ten best made $6,590 between them, every one a fighter bought at 20 cents
or less: the profit is a handful of long shots, not a steady edge.

To see whether anything about the winning bets carries over, each bet was described by
eight things known when it was placed (rounds left, price paid, size of the gap, whether
the model named a different winner, favourite or underdog before the fight, decision
likely or not, whether the fighter backed leads on the model's own scorecard, three or
five rounds). On the earlier fights 17 of the 18 groups made money, which says only
that the period was a good one. Four did so with an interval above zero. On the later
fights:

| Bets where | Earlier fights | Later fights |
|---|---|---|
| The price paid was over 0.70 | +17.4% (+8.1% to +24.3%) | -2.2% (-14.6% to +9.1%) |
| The model backs the pre-fight favourite | +37.3% (+7.5% to +67.5%) | -10.6% (-30.9% to +13.8%) |
| The model backs its own scorecard leader | +33.8% (+1.9% to +75.0%) | +1.3% (-18.8% to +22.4%) |
| The fight is three rounds | +34.9% (+1.3% to +76.8%) | -9.7% (-30.0% to +14.1%) |
| All four at once | +18.7% (+10.1% to +24.7%) | -2.4% (-18.5% to +11.0%) |

**None of the patterns made money on fights that played no part in finding them.**
The one that held its sign is the scorecard: when the model backs the fighter who leads
on its own estimate of the cards, it roughly breaks even after fees (+1.3% on the later
fights; -6.3% at Polymarket's prices; +5.0% and +6.7% with the refitted model). When it
backs the fighter it has behind, it loses heavily (-56.2% on the later fights, interval
-86.6% to -16.4%). That is a reason not to place the second kind of bet. It is not a
way to make money, and it was noticed after both halves had been seen, so its only fair
test is on fights that have not happened yet: every fight after 10 October 2026, with
`uv run fightprob eval patterns --refit-months 6 --split 2026-10-11`.

One idea was written down before any profit was looked at: with a round to go, the
model's scorecard leader is not the fighter the market favours. It returned +13.3% on
15 earlier bets and +11.7% on 21 later ones, with intervals as wide as -66% to +107%. Too few
bets to say anything. Reproduce with `uv run fightprob eval patterns`.

**Checked again on 13 October 2026.** No UFC fight has taken place since the data ends
on 10 October, so the forward test above still has no bets. Two things could be run.
The order books of both venues were recorded for the 25 upcoming fights that both list
(three polls, `uv run fightprob edge snapshot --polls 3`, then `edge run`): the widest gap was 2 cents before
fees and minus 0.9 cents after, and no pair of orders would have locked in a profit.
And the newest card on disk, 10 October, taken on its own with the refitted model:
9 paper bets in 5 fights paid $856 and made $661, of which one bet (a fighter bought at
0.13 whom the model had at 0.69, and who won) made $691. Five fights that had already
been counted in the figures above are not a test.

### Trading rules tried on both venues

`uv run fightprob eval strategies` tries 100 paper trading rules and settings on the trade tapes of both
venues: following whichever venue moved first, following or fading sharp moves, buying the
fighter who just scored a knockdown, takedown, reversal or submission attempt, and buying
favourites or long shots at round breaks. Every order arrives two seconds after its signal
and fills only against later trades at the price seen plus two cents or better, pays
taker fees and is held to settlement. Each fill is also marked to the venue's price one
and five minutes later, which shows whether the price moved its way without the noise of
the result. Each rule's setting is chosen on fights before April 2026 and scored once on
the fights after.

Polymarket's trade times are block times, about 3.5 seconds after the match. On its raw
clock Kalshi seems to move first; once that is corrected the two venues move within a
second or two of each other. A rule that bought on Polymarket after Kalshi moved made
+18.5% on the raw clock and nothing on the corrected one: the stale prices it filled at
had been traded before Kalshi moved. No rule that follows one venue held up.

| Rule (best setting on earlier fights) | Earlier fights | Later fights | Price one minute later, later fights |
|---|---|---|---|
| Buy the knockdown scorer on Kalshi 5 s after the knockdown | 51 bets, +29% | 84 bets, +9% (-7% to +29%) | +6.7c (1.7c to 12.0c) |
| Buy on Kalshi after Polymarket moves 5 points | 59 bets, -3% | 128 bets, +34% (-3% to +75%) | +4.7c |
| Buy on Polymarket after Kalshi moves 15 points | 46 bets, +20% | 126 bets, 0% (-22% to +26%) | +0.7c |
| Follow a 30-point move on Kalshi | 215 bets, +4% | 164 bets, +1% | +0.3c |
| Buy the takedown scorer on Kalshi at 5 s | 459 bets, +9% | 550 bets, -4% | -0.2c |
| Favourites at 90-97 cents at a round break, Kalshi | 60 bets, +3% | 59 bets, +4.5% (0.1% to 6.8%) | -2.6c |
| Long shots at 3-10 cents at a round break, Kalshi | 58 bets, -52% | 59 bets, -72% | +0.3c |

**Knockdowns are the one thing that held up.** After a knockdown the price keeps moving
towards the fighter who scored it for about a minute: bought at 5 seconds, it stood 11.4c
higher a minute later on the earlier fights (5.9c to 16.4c) and 6.7c higher on the later ones
(1.7c to 12.0c), and still 7.3c higher at five minutes. Bought at 15 or 30 seconds the gain is
smaller, and at 60 seconds there is none. This is the underreaction to public news that a
2026 study of prediction markets describes. About $800 changed hands near the signal price
in the twenty seconds after a typical knockdown on Kalshi (more than $16,000 after one in
ten), and far less on Polymarket. Two refinements look larger but rest on few bets and
were noticed after looking: where the model already rated the fighter who scored the
knockdown above the price paid (+17c and +21c a minute later, 16 and 11 bets), and where one
venue had not yet moved when the other had (+15c, 12 bets).

What this needs is speed, not a better model: the knockdown has to be known within about
fifteen seconds, and streamed broadcasts run later than that. A detector that looked for a
fighter falling out of an open stance in the stored poses found 4 of 9 knockdowns on the
fifteen choosing fights with 24 false alarms an hour; it would need training on many logged
knockdowns. The favourite-longshot pattern is real but small: long shots lose heavily,
favourites barely pay. The model at round breaks still trails both venues (section above).

Two faster rules, tested on paper on 28 November 2026 with their settings fixed first, lost.
Buying a fighter's "by submission" contract 11 s after the feed logged their submission attempt,
and selling 2 minutes later, lost 54.1% (-68.8% to -40.5%) on 18 buys over the cards after
10 October, since the price had already moved by the time the feed posted the attempt.
Cross-venue arbitrage, buying Polymarket first and then Kalshi when the pair cost 0.97 or less,
lost $654 of $5,343 (-12.2%) over six cards: the paired trades made about 1%, but Kalshi often
refused the second leg once its price had moved, and the single legs lost.

### Using the model itself to trade

Three ways of trading on the model's own numbers were tried on the tapes, each judged on
fights from April 2026 after anything was chosen on earlier ones.

**The decision window does not work.** After a fight goes the distance, Kalshi trades for
a minute or two while the cards are collected. The model's scorecard part reads every round
at the final bell, yet on the 126 close decisions still open then, the market called the
winner 81.7% of the time and the model 70.6%; adding the model to the price changed nothing
(log-loss 0.407 against 0.406). The market sees what the judges see, and the statistics do not.

**Quoting around the model loses money.** Resting bids a few cents under a fair value at
each round break were filled whenever later trades went through them. With the market price
as the fair value they broke about even (-3.5% at four cents' margin); with the model it lost
26.7% (-38.7% to -14.4%). An off-market quote is taken by whoever knows more, which is
exactly when the model is wrong.

**The distance market does.** `uv run fightprob eval distance` sets the model's chance that a
fight goes the distance against Kalshi's "To Go The Distance" market (from January 2026; 510
round breaks of 271 fights). Before the first bell that market is well calibrated; once the
fight is under way it prices finishes too high:

| Market price at a round break | Fights | Went the distance |
|---|---|---|
| Under 20 cents | 17 | 35% |
| 20-40 cents | 78 | 62% |
| 40-60 cents | 155 | 63% |
| 60-80 cents | 189 | 77% |
| 80-100 cents | 71 | 87% |

The model, which adds up the finish risk of every round still to come, sits close to what
happened, and its gap to the price sorts the bets: on the later fights, buying "goes the
distance" lost 6% where the model was below the price, made 16% where it was up to ten points
above, 31% from ten points and 68% from twenty (+23% to +108%, 50 bets of $100). Taking at
most $500 a signal over five minutes, the ten-point rule paid $59,665 and made $12,515
(+21%, -6% to +46%). Those fills are trades that went to someone else, so they are the most
that could have been had, and the market is thin: a median of nothing traded near the price
in the twenty seconds after a signal. Resting a bid instead loses (-20%): it is filled when a
finish becomes likelier. The fights after 17 October 2026 are the clean test.

**The round-of-finish market shows the same bias.** `uv run fightprob eval rounds` sets the
model's chance a fight ends before round k against Kalshi's "Round of Finish" contracts
(`KXUFCROUNDS`; 141 round breaks with a price traded in the last thirty seconds, from 710
markets). In-fight the market again prices finishes too high, and most of all where it is
surest: at 89 cents a finish came 56% of the time, at 33 cents 23%. Buying "the fight lasts"
where the model's finish chance was under the price, at most $500 a signal over five minutes,
made 41% on the later fights (81 signals, $12,403 paid, +13% to +66%) and 37% from ten
points below (+5% to +61%). The earlier fights have almost no fresh prices (six signals), so
nothing here was chosen on them; it is the distance result again on a second market, and
the two bets overlap.

**So does the method-of-victory market, which trades far more.** `uv run fightprob eval method`
sets the model against Kalshi's "Method of Victory" contracts (`KXUFCMOV`: each fighter by
decision, by KO/TKO/DQ or by submission, or a draw; 3.17 million trades, 6.5 times the
distance market's). The model splits each fighter's chance of winning into a decision and a
finish, and shares the finish between KO and submission as the market does. At round breaks
(2,453 outcome prices traded in the last thirty seconds, 267 fights) the market priced a
knockout at 20 cents on average and one came 11% of the time (model 10%); submissions 9 cents
against 6% (model 5%); decisions 32 cents against 37% (model 39%). Buying a fighter's decision
where the model was ten points above the price, at most $500 a signal over five minutes, made
41% on the later fights ($78,018 paid, -4% to +87%), against 24% for buying every decision
(-2% to +49%) and 67% from twenty points (-3% to +152%). Unlike the distance market, quick
fills mostly hold up: $100 taken only from trades in the next twenty seconds made 26% at ten
points (-9% to +63%), and the price had moved 1.2 cents its way five minutes later. Betting
against finishes pays little (+4% on every one, +14% from ten points). Seven of ten months were
positive. Both decisions together are the distance bet, so this is the same bias a third time,
on the same fights, with more room to trade.

The figures above are the previous model's. With the current model the three rules pay about
the same on the later fights, each taking at most $500 a signal over five minutes:

| Rule | Previous model | Current model |
|---|---|---|
| "Goes the distance", model ten points above the price | +21% on $59,665 (-6% to +46%) | +22% on $59,739 (-5% to +49%) |
| "The fight lasts", model's finish chance under the price | +41% on $12,403 (+13% to +66%) | +42% on $12,714 (+15% to +67%) |
| A fighter by decision, model ten points above the price | +41% on $78,018 (-4% to +87%) | +39% on $81,712 (-1% to +87%) |

The rules were fixed before the knockout, which judged entrants on the winner's probability
alone. The current model's design fights still overlap these months, so its column describes
it; the cards after 10 October 2026 are its test.

### Trading the fight winner

The winner rule (`--winner`) trades each fighter's Kalshi winner contract from a pot of its own.
At each round break it sells the contracts it holds where the best bid is 0.10 or more above the
model's chance, then buys where the model is 0.10 or more above the ask. In paper replays at
$1,000 a card it made +39.2% on the 35 recorded cards (-15.2% to +136.9%) and +29.8% on the 6
cards after 10 October (-10.2% to +68.4%). Both intervals include zero, so the rule isn't
settled yet.

### Paper trading during a card

Replayed at $100 a card ($5 a buy, $40 kept for the main card, and the winner rule's own $100)
on the 74 cards since Kalshi listed UFC fights in May 2025, every rule made money on paper.
Prop markets exist on 41 of those cards.

| Rule | Cards | Paper profit | Return (95% interval) |
|---|---|---|---|
| Decision | 41 | +$582 on $1,664 | +35.0% (+5.7% to +65.2%) |
| Goes the distance | 41 | +$288 on $1,225 | +23.5% (+6.6% to +39.8%) |
| "Lasts" past a later round | 41 | +$99 on $278 | +35.8% (+3.2% to +66.7%) |
| All prop rules | 41 | +$969 on $3,167 | +30.6% (+10.8% to +50.3%) |
| Fight winner, buys and sells | 74 | +$609 on $1,969 | +30.9% (-7.0% to +93.1%) |

On the 6 forward cards alone the prop rules made +17.0% (-26.2% to +63.0%) and the winner rule
+31.3% (-8.5% to +70.0%). Within a card, buys where the model sat more than 0.25 above the price
returned +85% on the earlier cards (+26% to +173%) and +34% on the forward ones (-21% to +98%).
Replays read high: they use the final statistics, which the live feed revises, and fill at the
best price in the next 30 s of trades.

`fightprob paper live` runs the three in-fight rules above during a real card, on paper. It
reads the recorder's log (`fightprob feed watch`), and 30 s after each round's bell, with the
fight still on, it reads that fight's round statistics from UFC's live feed, runs the model
(fitted once before the card and kept on disk), reads the Kalshi order books of the fight's
decision, distance and round-of-finish contracts, and writes a simulated buy wherever the
model is ten points or more above the ask: the displayed asks are taken cheapest first, at
most $50 a contract a break, with Kalshi's taker fee, and $1,000 for the whole card (fees
included; a buy is cut to what is left, and once it is gone the signals are still written
down), of which $400 is kept for the main card. On the two October cards a second model ran
beside it on the same reads of the feed and the books, with its own budget and folder: the
same model with a shorter finish-risk model (100 boosting rounds instead of 200). The current
model has that setting itself, so the second trader is gone.
The rehearsals below used $500 a buy and no budget, to compare with the backtests. Every "order" is a line in a file;
Kalshi is read through its public API, which has no way to place one. A round that ended with
time on the clock, a logged "fight over" or a result on the fight's page stops it from acting.

Checked before use: the feed's round statistics equal the official ones the model was
trained on in all 41,680 fighter-rounds where both exist, for all 16 statistics, and on last
Saturday's card (`paper rehearse --event 1344`) the model gave the same probabilities from
either source (largest difference 0). The rehearsal replays the saved feed on a simulated
clock and stands the next 30 s of trades in for the order books. On all 35 cards since
January 2026 it acted on every one of 524 round breaks 30 s after the bell, with the model
fitted on fights before each card; its probabilities were within 0.014 of the backtest's on
average (fitted on other dates), and identical whether read from the feed's statistics or the
official ones. Its paper buys made $38,803 on $117,288 (+33%; fight-clustered 95% range +11%
to +55%), and +28% on the fights from April (+4% to +54%, 559 buys of 179 fights): decision
+32%, distance +20%, "lasts" +68%. 20 of the 35 cards made money. Replayed on 12 November
2026 with the current model, the same 35 cards made $41,959 on $117,014 (+36%): $3,156 more
than the previous model, a difference these fights do not settle (-$922 to +$7,863). The stand-in books are
trades that went to someone else, so live fills will be smaller and worse; the live run is
the test of that. `feed mark`
logs a key press each time a video stream shows a round ending; `feed delay` sets those
against the feed's cageside times to measure how late the stream is.

### The first live paper card (17 October)

Both models ran on paper through a 13-fight card with $1,000 each, $400 of it kept for the main
card. Every system worked: 10,294 reads of the feed (21 HTTP 502s, recovered), round ends posted
a median 9 s after the cageside time, all 12 round breaks traded 30 to 32 s after the bell.
The card was the rules' worst case: 12 of 13 fights were finishes, five of them in the last
minute of a round. Both models made the same 23 buys and won 4: -$774 on $1,000 (decision -83%,
distance -83%, "lasts" -55%). The market was right every time that night; two fighters with
heavy control, whom the round statistics made decision winners, won by late submission. One
card does not overturn 35 rehearsed ones, but it shows what the round totals cannot see.

### The second live paper card (24 October)

UFC 333 had 14 fights, 9 of them with Kalshi markets, and three paper traders: the two above
and the one checked against the video (below). Seven of the nine gave nothing to act on: one was
over before the traders started, five ended inside round 1, and the main event's only break came
after the recorder and traders had stopped (every one of their terminal tabs closed at once at
16:37, an app restart rather than a fault in the tools). Volkov against Kuniev reached two breaks
and no ask was ten points below the model. All the bets were on Yan against Dvalishvili: after
rounds 3 and 4 the model had Dvalishvili clearly ahead and bought him by decision at 39 and 22
cents; the judges gave Yan a unanimous decision, as the market had leaned. Settled on Kalshi's
results: the current model -$83.66 on 4 buys (its "goes the distance" and "lasts" buys won), the
shorter one -$104.86 on 2, the one checked against the video -$102.08 on 3.

The video ran live off a stream in Chrome on a second display, at 9.5 looks a second for about
three hours (one crash, on a frame faded to black, fixed and restarted). On the six rounds it
checked, its clinch and ground seconds were within 10 s of UFC's own on three and within 35 s on
all six (the largest gap, Yan's first round, was about 30 s of clinch counted as ground), so it
agreed with the feed every time and held nothing back; it acts once the stream has shown the
round's end, about 35 s after the other two, at slightly different prices. The stream ran 64 s
behind the cage, the feed about 15 s.

The round statistics the traders read 30 s after the bell are not the final ones: on all 18
breaks of the two live cards UFC revised them afterwards (one fighter's significant strikes by a
median of 3, up to 11), moving the model's chances by a median of 0.04 and up to 0.21. Replayed
on the final figures, the 24 October breaks make +$355 where the live trader lost $84, almost all
from one buy the final figures supported and the live ones did not; on 17 October the two agree.
Every backtest here is scored on final figures. Re-scored with the newest round's figures
perturbed the way the live ones were (the 18 observed revisions, drawn at random, 10 seeds), the
model loses about a point of accuracy on the hold-out (75.8% to 74.7%; log-loss +0.016, +0.023
if every round is perturbed). The current model loses more (76.0% to 74.8%; log-loss +0.022,
+0.030 if every round is perturbed; 5 seeds), which cuts its lead over the previous model from
0.009 on final figures to 0.003 on perturbed ones. The previous model's 35 rehearsed cards make +$35,200 instead of +$38,803 (+30.8%
instead of +33.1%; the change is -9%, 95% range -$8,300 to +$1,200), almost all of it on the
decision rule; the distance and "lasts" rules hardly move. The trader now logs every round's
statistics as it read them at each break, so each card adds to this measurement.
A search on 28 November 2026 found no live statistics source shown to be closer to UFC's final
figures than its own feed.
Training on perturbed statistics recovers little of that +0.022: a model whose training rows
read each break's newest round with a random live revision scores 0.0029 better on statistics
as read (-0.0054 to -0.0003, 2,594 development breaks) and 0.0033 worse on final ones, above
the 0.0030 its gate allowed, so the model still trains on final figures.
A second version, which perturbs half of the training fights, was judged alone on 14 November
on 1,012 later round breaks (May 2025 to 10 October 2026). The model was refitted every six
months, as it would be in real time, and at each break it was given the newest round as read.
It scored 0.0030 better there (-0.0058 to -0.0001) and 0.0019 worse on final figures, a pass
by the rule fixed in advance. It has not been adopted. The simulator's chance, which the paper
trader reads, did not move (-0.0004, -0.0038 to +0.0033). And on the 69 round breaks after
10 October the same version was 0.0130 worse as read (+0.0003 to +0.0253), and 0.0333 worse on
the 18 breaks replayed from the trader's own readings (+0.0035 to +0.0655).

### The third live paper card (5 December)

UFC Fight Night: Adesanya vs. Kopylov had 14 fights, all with Kalshi markets, and one paper trader
at $100 a card: $5 a buy, $40 of the prop rules' $100 kept for the main card, and the winner
rule's own $100. The run started itself at 09:30 on a laptop left on, and settled itself after
the card. The feed answered 12,602 of 12,658 reads (56 HTTP 502s, recovered) and the trader acted
at all 26 round breaks, 30 to 58 s after the bell. Settled on Kalshi's results, the 17 prelim
buys at ordinary prices made +$60 on $75, while 15 buys at $0.01 and the 8 main-card buys at
ordinary prices all lost.

UFC's feed fell behind the fights. On the first four it logged each fight's end within two
minutes of the moment Kalshi's winner market settled; from the fifth on it logged the end 8 to 10
minutes after the market was sure, decisions included, and the market can't know a decision
before the scorecards. For most of the card the trader read each round about ten minutes late
while the market priced what had happened since, so a $0.01 ask was a fighter who had already
lost.

The trader now skips any buy whose best ask is under $0.05 (`--floor`, on by default; `--floor 0`
turns it off; the winner rule's sells aren't affected). Taken from the live run's own orders,
the card with the floor made +$25.98 on $110, +24%. The trader ran without the floor, so this
figure is a re-score, and the money the skipped buys would have freed is left unspent. On the 74 replayed cards the floor costs money:
the prop rules make +$904 instead of +$969, and the winner rule +$115 instead of +$609, because
the floor removes the one $0.01 winner buy that paid $495. Those replays assume a feed 10 s
behind the cage. The floor stays on, and each later card is scored with and without it from the
same orders.

The floor catches a late feed only when the market has already gone to a cent. The trader now
also reads an independent fight clock at every break: Kalshi's public live data for each fight,
which comes from OpticOdds rather than UFC, and gives the current round and whether the fight
is over. After round k the fight should be in the break or in round k + 1; when the clock is in
round k + 2 or has the fight over, the trader buys nothing at that break and logs why. All 14
fights of this card had a clock and all 14 now read closed; on 11 its last round matches UFC's,
and the other 3 carry no round at all, so for fights like those the check can only catch the
end. It hasn't run on a live card yet, so its timing is still unchecked; every break logs the
clock's reading, and the next card will show whether it catches a late feed.

### The model checked against the video

A third paper trader (`paper live --vision-looks`) runs the current model but takes a buy only
where the video agrees with the feed about the round just fought: the video's clinch and ground
seconds within 35 s of the feed's (about the 95th percentile of the video's single-round error
on the 30 development fights), the round not ending with 40 s or more of its last minute on the
ground, and enough of the round seen (looks covering 80% of it, a fighter in view in half of
them). During a card `fightprob video watch` reads the display showing the stream about ten
times a second through the same pose model and position rule as the stored videos, and writes
one line of numbers per look; no frame is kept. A round's stretch of stream is the feed's round
moved by the stream's delay, from the owner's `feed mark` presses.

Tested before its first card on every past card with a fight that has stored video (39 cards,
79 fights; `paper rehearse --vision`, no budget), against the same trader without the check,
on those fights only: the plain trader made +$4,824 on 49 buys, the checked one -$1,157 on 27.
The 22 buys it held back made +$5,982: +$2,048 in one fight whose stored clock was misread (so
no video), +$2,951 where the video and the feed disagreed, +$983 where the round ended on the
ground. Six fights decide it, but where the video disagreed with the feed, the model's buys
paid. The check is run live as a test, not as an improvement.

### Every fight, replayed

`uv run fightprob eval dashboard` writes one self-contained page,
`data/dashboard/fights.html`, that replays the model against both venues on every UFC
fight since May 2025 with a market on either (650 fights). For each fight it draws both
venues' prices from half an hour before the first bell to the end, the model's
probability before the fight and at every round break, and the paper bets of the section
above on both venues. Above the fights it shows the scoreboard, accuracy by round,
calibration and the running paper profit. It uses the model refitted every six months, as
anything run live would, so its figures differ a little from the tables above: on the 581
round breaks priced on both venues, 76.2% for the model against 79.0% for Kalshi and 78.7%
for Polymarket. The page loads nothing but its fonts; it is git-ignored because it holds
market prices.

### Video: a timeline of the fight, checked on thirty fights

The first video step turns a broadcast into a timeline without any hand labelling.
`uv run fightprob video batch` stores, for every video in a folder, the rounds read off
the fight clock and the poses of the people in view. Thirty fights were processed (10
May to 4 October 2025: 86 rounds, 235,091 frames at ten a second, about 90 minutes on
the laptop). No footage is kept, only the numbers.

**The fight clock.** The clock's digits are isolated by brightness, and which shape is
which digit is learned from the countdown itself: whenever the tens of seconds change,
the units have just gone from 0 to 9 and then fall by one a second. On all 30 videos
the clock gives the official number of rounds and a last round that ends within two
seconds of the official time. The first version managed 14 of 30. Three things were
wrong with it. The broadcast bar is drawn at three different heights across uploads,
so its height is now searched for. The colon's lower dot can hang a pixel below the
digits, which dropped one look in six on some uploads. And clocks stop: the referee
calls time and the video runs on, the timekeeper holds the clock for a second or two
inside a round, and during one stoppage a second timer counted up in the clock's place.
A round is now every run of readings until the clock goes back up, cut into the
stretches in which the clock kept step with the video.
Uploads from before April 2022 draw the clock elsewhere: right of the logo in the centre bar
(2016 to March 2022), in a bar at the bottom left (2014), or larger in Fox Sports' box at the
bottom left (2014 to 2016). The reader tries the current place first and takes an older one
only where the current one shows no clock, so every video it read before reads the same. On 30
older uploads it now finds the clock on 29; 12 still disagree with the record, 11 of them because
broadcasts before 2020 take the bar off about 9 s before each horn and the rule allows 2.
The broadcasts of 14 June 2026 draw it dark on a light panel, left of centre at the very bottom;
the reader tries that place last and inverts its crop.

**Where the fight is taking place.** A person detector and a pose model run on ten
frames a second. Two fighters standing apart are found as two people; tied up, they are
nearly always found as one, so the count is the main signal, with the trunk's lean and
the box's shape separating distance, clinch and ground. The referee is set aside by
dress and the crowd by size. The seconds per round are scored against UFC's own, as the
mean error per round and state. For scale, the last column is the error of guessing
that every round splits like the average UFC round.

| Rule | Scored on | Rounds | Mean error | Average-round guess |
|---|---|---|---|---|
| First version, thresholds from two rounds of one fight | that fight | 5 | 10.4 s | 47.0 s |
| The same | the 29 other fights | 81 | 29.0 s | 66.8 s |
| With the referee told from black cloth by its warmth | the 29 other fights | 81 | 18.5 s | 66.8 s |
| Thresholds chosen on 15 fights | those 15 | 50 | 8.7 s | 68.5 s |
| The same thresholds | **the 15 fights kept apart** | 36 | **11.3 s** | 61.7 s |
| The same, unchanged, tested once | **45 later fights** | 106 | **13.6 s** | 60.9 s |

The first version did not survive other fights: 10 seconds on the fight it was written
on, 29 on the rest. Its worst case was `-Dkp5HBB9qw`, where both fighters' stored colours
were dark above and below, so the rule set both aside as the referee. A patch in shadow
can measure as dark as black cloth, but it is redder than blue, where black cloth is not.
A warmth test (red minus blue above 10) keeps those patches as fighters; it took that
fight from 106 seconds to 31 (10 with the chosen thresholds). The other fault was counting
a lone fighter, the other out of view, as a clinch; a lone box no wider than half its
height is now read as distance.

The thresholds were then chosen on 15 fights and scored on 15 others (`corpus/position_split.csv` says which; it was written while the
pose pass was still running. The default-threshold table for all 30 fights was printed in
the same run that chose the new thresholds, before they were set; the choice used the 15
fights only. `uv run fightprob video positions --choose` reproduces it). On the fights
kept apart the error is 11.3 seconds per round and state: 10.5 for distance, 15.0 for
the clinch and 8.5 for the ground. The middle fight is off by 5 seconds and the worst
by 34; 69% of the figures are within 10 seconds and 82% within 20. All thirty fights
are from five months of 2025 with the same broadcast graphics, so older fights are
untested, and the clinch is the weakest of the three.

**A clean test on 49 later fights.** The rule was then run once, unchanged, on 49
market-era fights it had never seen (October 2025 to July 2026, the `new` part of the split
file), against a gate written before any of them was processed: a mean error of at most 15
seconds per round and state, and a gain over the average-round guess whose 95% interval,
resampling whole fights, is above zero. A fight whose clock could not be read, or
disagreed with the record, is left out by name, and more than five left out would have
meant no verdict; four were (two clocks never found, two against the record).
`uv run fightprob video positions --test-part new` reproduces it. It passed: 13.6 seconds
on 45 fights against 60.9 for the average-round guess, though the error's own interval
(10.3 to 17.3) does not show it to be under 15. The clinch is the weak state, at 17.6
seconds: the rule counts about 9 seconds a round too few, because a clinched pair seen as
two boxes is read as distance, and rounds that UFC scored 30% clinch or more are off by 33
seconds. These fights had more clinch than the first thirty; a model of the error fitted
on those thirty put them at 12.5 seconds before the run. Fights in which neither fighter
appeared among the first thirty did worse (16.1 seconds on 29) than those with one who
did (9.7 on 16).

**Which fighter is which.** Colour in a single frame cannot say: a spot on the hip
lands on skin as often as on cloth, and on two fights out of four it separated the
fighters no better than chance. Two things work when taken over a few seconds. While
both fighters are in view each is followed by where its box is, and over such a
tracklet the median colour of the shorts is steady. And the tape on the gloves is red
for one corner and blue for the other. The cues are independent, so how often they put
the two fighters in the same order measures both with nothing labelled by hand: 98.4%
of frames on the choosing half, four of whose fights the method was written on, and
98.5% on the half kept apart (`uv run fightprob video identity`). A fighter is named in
a little over half of all frames. The rest are the clinch and the ground, where the two are one box and nothing
yet says who is on top.

That the redder wrists belong to the red corner was then checked two ways. By eye, on
twelve frames of five fights: the fighter labelled red wore red tape every time, and
where a name was printed on the shorts it was the corner the official record gives.
And by the feet: an orthodox fighter stands with the left foot forward and a southpaw
with the right, so in the ten fights with one of each on record the feet say which
named fighter is which. In nine of them they agree with the labels; in the tenth both
fighters led with the right foot all night, which says nothing either way. None of the
nine is among the five checked by eye. The same command reports this check.

**A second pass: the camera, and fighters tangled together.** `uv run fightprob video second`
goes through each video again and stores two more things, still as numbers only. First, how
the camera moved between looks: corners on the background (people and the broadcast bar left
out) are followed from one look to the next and fitted with a shift, zoom and turn, which is
known at 95% of the 235,091 looks. A fighter's own movement is then what is left once the
camera's is taken away. Second, the looks where the first pass saw one box for both fighters
in the clinch or on the ground (71,970 of them) are looked at again with a one-stage pose
model that finds people without boxing them first (RTMO, pinned like the other weights); it
finds two or more people on 83% of them. Each is named by the glove tape, which was chosen
over the shorts on the fifteen choosing fights (the top fighter it gave matched UFC's in 89%
of rounds, against 74%). On the ground, the named fighter whose hips are higher is on top.
`uv run fightprob video moves` checks both against the record:

| Check | Choosing half | Fifteen fights kept apart |
|---|---|---|
| Rounds with 20 s or more of UFC ground control: the video's top fighter is UFC's controller | 24 of 27 (95%: 72% to 96%) | 10 of 11 (62% to 98%) |
| The 4 s before a logged takedown attempt: the shooter came forward more than the other | 53 of 71 (63% to 83%) | 30 of 48 (48% to 75%) |
| The same, with the camera's movement left in | 52% | 48% |

Who is on top holds up on fights that played no part in the choice. Forward movement points
the right way on both halves and only measures anything once the camera is taken out, but on
the kept-apart half alone its interval still reaches a coin flip. Naming inside a tangle is
noisy look by look (the tape and the shorts agree on 64% and 71% of the looks where both can
be read); the per-round majority is what holds up.

**Strike labels: a pilot that did not work.** Placing strikes in time needs labels, and the
live feed logs takedowns and knockdowns but not strikes. Labels were therefore made by
looking at frames: sheets of every stored look, ten a second, cropped to the two fighters.
On the first 88 seconds of Prochazka against Rountree, round 1, this gave 46 strikes marked
as sure, where UFC's statisticians count 56 in the whole 300-second round, about three
times their rate. Looked at again at the full 30 frames a second, three of four of the
"jabs" were hand-fighting at range, which the official count leaves out. Labels taken from
stills are not good enough to test a strike spotter against. UFC's own per-round counts, by
fighter, target and position, exist for every round and are the labels to use.

**The strike spotter: no-go.** A spotter learned from those counts had to beat a fair baseline
(each fighter's earlier rate of significant strikes at distance, times the video's own distance
time) by 10 strikes a round on its development fights, the smallest gain a test on the 45
unseen fights could show. Arm extensions towards the opponent, the best of 64 settings, gained
5.5 a round on the fights they were chosen on and -0.9 on the other half. The events rank
rounds within one set of fights but do not follow pace across fights: most of them are feints,
guard movement and keypoint jitter firing at a near-constant rate. Requiring the wrist to
reach the opponent raises the gain to about 9 a round on the development fights (chosen after
the no-go, so optimistic); the 45 unseen fights are still untouched for strikes and are the
test of that. The impact head (step 4) depended on the spotter and was not started.

**Frozen image features: nothing at the round level, knockdowns found with a wider crop.** A frozen
image encoder (DINOv2-small, run through onnxruntime) turned each identified fighter's crop into
384 numbers at every second stored look: 268,204 looks of 75 fights in about an hour on this
laptop. Two uses had gates fixed in advance. The difference between the two fighters' mean
features over a round did not predict the gap between Kalshi's price and the model's for fights
left out (correlation -0.187, -0.381 to +0.041, on 114 round breaks of 54 fights), and an
attention probe over the round's looks did no better (-0.019, -0.254 to +0.196). A probe for
knockdowns needed 25 of them to score and got 6. Its windows need both fighters identified in
most of their looks, which fails around a knockdown, when the detector tends to find tangled
fighters as one person: 37 of the 44 knockdowns logged in these fights had no usable window,
and one fell outside the video. Of the 6 it found 1 at 24 false alarms an hour of video.
A second probe, with its gate fixed before it ran, dropped the need for identification: one
crop around every person the detector stored at a look (usually both fighters and the referee),
through the same encoder. It could score 34 knockdowns in 14.5 hours of video and found 23 of
them at 24 false alarms an hour (0.68, where the gate asked for 0.60), on fights left out of
its fitting. Random scores find 2, and the same probe on the crop's box alone (its size,
position and head count, with no encoder) finds 8. Twenty-three of 34 is one reading with a
wide margin (about 0.51 to 0.81), and the feed already logs knockdowns within seconds, so the
result says the encoder sees what happens in the cage; it adds nothing to the model yet.
The probe's high scores away from logged knockdowns don't warn of a finish either: added to a
model of a finish in the next minute, under a gate fixed in advance, they moved its log-loss by
+0.0007 (-0.0001 to +0.0017) over 1,587 moments of 73 fights with 37 finishes.
Under a second gate fixed in advance, the frozen probe then ran on 30 fights from August 2020 to
April 2023 that it had never seen, drawn with older graphics: it found 18 of 29 knockdowns at 24
false alarms an hour (0.62, about 0.44 to 0.77), a pass by one knockdown, and the threshold
stored with it finds 0.59 at 20 false alarms an hour.
Two later readings without a gate added the 13 older fights that reading left out, whose clock
disagrees with the record, and 5 fights from 2025 and 2026: over all 48 fights the probe never
saw, the threshold stored with it finds 29 of 50 knockdowns (0.58, about 0.44 to 0.71) at 15 false
alarms an hour.
`uv run fightprob video embed` writes the per-fighter features, and with `--scene` the wider
crop's.

## Setup

```bash
uv sync --locked
uv run pytest
```

## Pipeline

```bash
uv run fightprob data fetch            # pinned statistics, scorecard and odds files
uv run fightprob data crawl-live       # per-round judges' scores (resumable)
uv run fightprob feed watch            # live, during a card: when each feed entry is posted (owner's call, see --help)
uv run fightprob feed report           # each entry's posting delay; Kalshi's price around knockdowns
uv run fightprob feed mark             # while watching: Enter each time the stream shows a round end
uv run fightprob feed delay            # how far behind the cage the stream ran
uv run fightprob paper check           # before a card: find it, match its fights to Kalshi, fit the model
uv run fightprob paper live            # during a card: simulated buys at each round break
uv run fightprob paper rehearse --event 1344   # the same trader on a past card, from saved data
uv run fightprob paper rehearse --event 1294 --vision  # with the check against the stored video
uv run fightprob paper live --vision-looks FILE --marks FILE  # adds the trader checked against the video
uv run fightprob paper live --winner   # also trades the fight-winner markets from a pot of their own
uv run fightprob paper live --floor 0  # turns off the 5-cent floor (no buy under $0.05; on by default)
uv run fightprob paper rehearse --event 1344 --winner      # the winner rule on a past card
uv run fightprob paper rehearse --event 1344 --knockdowns  # buys after each knockdown (lost; off in paper live)
uv run fightprob paper settle          # after a card: each simulated buy settled on Kalshi's result
uv run fightprob kalshi backfill       # public trade tape for UFC winner markets
uv run fightprob kalshi backfill --series KXUFCDISTANCE   # and for the distance markets
uv run fightprob kalshi backfill --series KXUFCROUNDS     # and for the round-of-finish markets
uv run fightprob kalshi backfill --series KXUFCMOV        # and for the method-of-victory markets
uv run fightprob kalshi verify         # tape volume against published volume
uv run fightprob polymarket backfill   # public trade prints for closed fight markets
uv run fightprob data build            # processed tables under data/processed/
uv run fightprob eval baselines        # accuracy of the baselines per checkpoint
uv run fightprob eval model            # walk-forward test of the winner model
uv run fightprob eval ablation         # each set of the model's base models against the stack
uv run fightprob eval market           # the model against the live Kalshi price
uv run fightprob eval venues           # the model beside Kalshi and Polymarket
uv run fightprob eval inround          # the in-round model against the last reading and Kalshi's price
uv run fightprob eval fight allen duncan   # one fight, round by round
uv run fightprob eval outlier          # paper trades when one venue is the outlier
uv run fightprob eval patterns         # where bets on the model paid, tested on later fights
uv run fightprob eval dashboard        # the model beside both venues on every fight, as one HTML page
uv run fightprob eval strategies       # paper trading rules on both venues' tapes, chosen early, scored late
uv run fightprob eval distance         # the model against Kalshi's goes-the-distance market
uv run fightprob eval rounds           # the model against Kalshi's round-of-finish market
uv run fightprob eval method           # the model against Kalshi's method-of-victory market
uv run fightprob corpus list           # list full-fight uploads (ids and titles only)
uv run fightprob corpus build          # match uploads to fights, write corpus/manifest.csv
uv run fightprob video fetch-models    # pinned pose, person-detector and image-encoder weights
uv run fightprob video benchmark FILE  # how long one fight takes to process
uv run fightprob video timeline FILE   # rounds from the fight clock; seconds in each position
uv run fightprob video batch           # the clock and poses of every video in data/video
uv run fightprob video watch --screen 1  # during a card: the state of the fight in each look at a display
uv run fightprob video positions --choose  # thresholds chosen on some fights, scored on others
uv run fightprob video positions --test-part new  # the committed rule once on unseen fights, with its gate
uv run fightprob video identity        # which fighter is which, by shorts and by glove tape
uv run fightprob video second          # second pass: camera motion, tangled fighters told apart
uv run fightprob video moves           # forward movement and who is on top, against the record
uv run fightprob video embed           # frozen image features of each fighter at every second look
uv run fightprob video embed --scene   # the same for one crop around everyone stored at a look
```

## Data

| Source | What it provides | Access |
|---|---|---|
| ufcstats.com via [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) | Results and round-by-round statistics, 1994 onwards | Pinned commit and SHA-256 |
| UFC live-stats feed | Each judge's score per round, position-time statistics, wall-clock round times | Crawled, gzipped locally |
| [shortlikeafox/ultimate_ufc_dataset](https://github.com/shortlikeafox/ultimate_ufc_dataset) | Closing sportsbook odds and method-of-victory prices, 2010 to March 2026 | Pinned commit and SHA-256 |
| [komaksym/UFC-DataLab](https://github.com/komaksym/UFC-DataLab) | Judges' total scores, 2020 to 2024 | Pinned commit and SHA-256 |
| Kalshi public API | Every trade in UFC winner markets since May 2025 | No account needed |
| Polymarket public API | Trade prints of fight winner markets since November 2025 (for fights before November 2026, only the most recent 10,000 or so per market) | No account needed |
| YouTube channel listings | Ids, titles and durations of full-fight uploads | Metadata only |

No video, market data or third-party statistics are stored in this repository: `data/`
is git-ignored. `corpus/manifest.csv` holds video ids and fight ids only. Video is
downloaded by the user and referenced by id and timestamp.

Each fight's prior is the vig-free sportsbook probability where one exists, otherwise
the Kalshi price over the hour that ends five minutes before the first bell, as UFC's
live feed logs it. Nothing about the result is used to place that window. On the 302
fights that have both, the two differ by 1.7 points on average.

## Dependency safety

Every dependency is checked before and after it is installed:

- `uv.lock` pins each package to a SHA-256 hash, and `uv sync --locked` refuses anything else.
- `no-build = true`: wheels only, so installing never runs a third-party setup script.
- `exclude-newer`: only versions that have been public for at least two weeks are resolved.
  One deliberate exception (`exclude-newer-package`): certifi 2026.10.19, which drops root
  certificates whose intermediate keys were compromised (GHSA-6q48-6c7w-9gw2). The audit lists
  it for review on every run instead of passing it silently.
- `tools/audit_env.py` checks the lock (PyPI-only sources, known advisories including
  malware entries from OSV, release age, project age) and the installed environment
  (installed set matches the lock, every file matches its wheel's RECORD hash, no
  unexpected startup files, pattern scan of Python sources).
- Data files and model weights are pinned to a SHA-256, and only the model file is
  taken out of each downloaded archive. The image encoder is a plain model file from Hugging
  Face, pinned to a commit and to the SHA-256 its publisher lists.

```bash
uv run --no-project python tools/audit_env.py --venv .venv
uv audit --locked
```

These checks establish provenance and integrity. They are not a line-by-line code
review, and compiled extensions cannot be read at all.

## Cross-venue research engine

`fightprob.edge` looks for moments when the same outcome is priced differently on two
venues, and tests whether the difference survives fees, delay and limited size. It is a
simulator: it reads public market data and cannot place an order.

- **Detector.** Buys at one venue's ask and sells at the other's bid, both directions,
  and explains every comparison: the quotes used, each cost line, and the reason it was
  or was not a candidate (stale quote, time skew, crossed book, missing size, costs).
- **Simulator.** Replays quotes in event time. A candidate becomes a two-leg order that
  arrives after a delay and fills against what each venue displays then, never a later
  quote. Legs fill independently, so a shortfall leaves a residual position that is
  tracked and marked.
- **Synthetic presets.** Nine seeded scenarios with known answers (a real discrepancy,
  a stale-quote trap, a time-skew trap, thin depth, costs erasing the edge, a partial
  fill, a corrupt book, out-of-order delivery, and a clean market).
- **Real venues.** `edge snapshot` records Kalshi and Polymarket order books for fights
  listed on both. On 12 October 2026, across 13 fights and three polls, no gap survived
  fees: the best was one cent before fees and two cents short after them.
- **Evidence.** Each run writes a JSON summary, CSV candidate and fill reports and a
  self-contained HTML report, with checksums, the dataset's SHA-256, the resolved
  configuration and the code version.
- **API and dashboard.** `edge serve` starts a local REST API (documented at `/docs`)
  and a dashboard: load a preset, configure and launch a run, watch its status, filter
  candidates and open each one's calculation, and export the results. Runs are stored
  in SQLite and move through `QUEUED`, `RUNNING`, `COMPLETED` or `FAILED`.

A cross-venue pair is not riskless: the two venues settle a cancelled fight
differently. See `documentation/edge/` for the method, the data dictionary, the known
limitations and the decisions taken, and `benchmarks/edge_benchmark.md` for timings.

```bash
uv run fightprob edge run --preset brief_discrepancy --sensitivity --holdout
uv run fightprob edge snapshot --polls 60 --interval 5   # record both venues' books
uv run fightprob edge run --dataset data/edge/datasets/NAME --sensitivity
uv run fightprob edge benchmark        # engine timing at 10k and 100k quotes
uv run fightprob edge serve            # local API and dashboard at http://127.0.0.1:8000
```

Market data for the engine comes from the Kalshi and Polymarket public APIs (live order
books, no account needed). Nothing recorded from them is stored in this repository.
