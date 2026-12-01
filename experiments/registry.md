# MIRA experiment registry

Use this page to find out which results change what SOL should build. The primary target is the mover rated 2000–3000 in the game's Lichess speed pool. Local screens can include the four lower-rating bands and report their results separately. All decisions below use development games. Confirm production choices against a compact MIRA checkpoint and a fresh set of games.

## Implementation decisions

| Idea | What the evidence supports | Implementation decision |
|---|---|---|
| Compact board model and legal move scorer | A working reference is needed to measure the gain from every proposed change. | **Build as the reference** after the cohort and splits are frozen. Include pre-move clock context and a think-time output. [Model plan](../plan/feature-compact-model-4.md) |
| Anticipate an opponent reply | Owner selected this as the first funded architecture comparison. Its benefit is still open. | **Implement for comparison** against the initial model and an equally informed candidate scorer; select for live play only if the registered gain and cost criteria are met. [Training plan](../plan/process-training-selection-5.md) |
| Six chess habits voting on moves | On 4,356 high-rated decisions, the mixture fixed 83 choices and spoiled 83. The flat scorer assigned higher probabilities to human moves. | **Retain the flat scorer as a local control. Skip this mixture** for the paid run. Other chess programs would need their own evidence. [Results](../reports/local-habit-pilot.json) |
| Hand-built memory of piece and destination choices | Real chronological ordering and the controls produced similar predictions on 2,699 decisions. | **Defer this feature.** A learned model of persistent plans remains open. Test it against ordinary memory once reusable board features and complete prefixes exist. [Results](../reports/local-history-pilot.json) |
| Predict consequences, restrict the model's attention, choose a chess question, edit an opponent's plan | Each has a proposed experiment. Human predictive gains remain unknown. | **Keep as research candidates.** The inexpensive first tests and reasons to stop are documented separately. [Moonshot review](../plan/design-moonshot-architectures-8.md) |

## All-rating local round

**1 December 2026.** Source is the August 1 development prefix. Compare the models within each experiment on the same decisions. Several experiments reuse this source; agreement between them does not count as replication on a fresh population. October remains sealed. No Colab budget is assigned to this round. [Sample and fingerprint](../benchmark/manifest/local-pilot-2026-08.json)

| Experiment | Question fixed before scoring | What would justify another test? |
|---|---|---|
| Lower-rating transfer | At fixed training exposure, does replacing every fifth high-rated example with a same-speed lower-rated example improve prediction? Both arms get the same rating information. | Examine paired high-rated results first, then low-rated scores and speed/rating coverage. A lower-band gain only can support a secondary product objective. |
| Destination families | Does choosing a destination and then choosing among legal moves to that square improve human-move probability over scoring every move directly? | Require an advantage over the parameter-matched flat head with the same facts. Check that any overall gain holds up in the primary population; record fixes and regressions. |
| Clock specialists | Do separate hurried and ample-time move scores add anything beyond one small scorer that already knows the clock? | Look for a paired gain within comparable speeds and clock conditions. Check support under time pressure, the primary panel and measured cost before advancing. |

The experiment scripts and result records specify sampling, clocks, tie handling, controls and uncertainty for each comparison. A local win can earn an independent replication. Uncertain results keep their status even when an individual rating band looks promising.

### August results and build decisions

| Tested change | Outcome on the development sample | What SOL should implement |
|---|---|---|
| Train on 80% primary and 20% lower-rated moves | Both arms trained on 1,815 examples, sharing 1,452. Among 987 primary decisions, mixed training changed top-choice accuracy by −0.61 percentage points (95% interval −1.41 to +0.05). Across all twelve lower-rating speed/band cells, equally weighted, the mixed model assigned more probability to the played move: log loss fell by 0.0213 nats (0.0083 to 0.0320). Lower-band top-choice accuracy was inconclusive. | **Retain lower-rating data and the matched mixture comparison.** A benefit for lower-rated players alone cannot select the primary checkpoint. The July replication below repeats this comparison with settings fixed. [Transfer result](../reports/local-rating-transfer.json) |
| Choose a destination before choosing the move | With the same 15 weights per model, the direct scorer got 21.46% correct and the destination-first model got 16.46% on 3,536 decisions from 66 games. The destination model lost 5.01 percentage points (95% interval −6.19 to −3.88). It lost in both primary and secondary groups. | **Use direct legal-move scoring. Drop this destination-first head from the training shortlist.** This screen tested a fixed grouping with a small learner; it leaves learned groupings open. [Destination result](../reports/local-destination-family.json) |
| Two clock specialists with fixed pressure weights | Both models saw rating, clocks, increment and the pressure weight and had 1,056 parameters. Specialists lost 0.18 percentage points on 555 primary decisions (95% interval −1.90 to +1.46) and 1.32 points on 3,801 lower-rated decisions (−1.99 to −0.66). Only four primary decisions had under 15 seconds left. | **Build one clock-aware scorer. Defer this specialist design.** The screen provides little evidence about severe time trouble or long classical thinks; revisit only with enough such games. [Clock result](../reports/local-clock-specialists.json) |

These screens use small models with distinct cohorts. Compare each candidate to its own matched reference. The August transfer panel contained no primary classical decisions and just two at 2800–3000. Zero or sparse counts are reported in the individual result files.

### July replication and the training choice

We repeated the entire transfer experiment on a separate July 1 archive prefix after observing August. We refit both models on the earlier part of July's sample and evaluated on later-starting July games. The learner, seed, replacement schedule, split rule and metrics stayed fixed. Each model trained on 2,365 examples. All twelve lower-rating speed/band cells appeared again, although the under-1000 classical cell contained only two decisions from one game.

| Mixed training compared with high-only | August screen | July replication |
|---|---:|---:|
| Lower-rated human-move log loss, reduction in nats | +0.0213 | +0.0129 |
| Lower-rated top-choice accuracy, percentage-point change | −0.17 | −0.84 |
| Primary top-choice accuracy, percentage-point change | −0.61 | −0.08 |

Positive log-loss reductions mean the model gave the moves people played higher probability on average. The July 95% interval for the reduction was +0.0075 to +0.0196. Yet the July interval for lower-rated top-choice accuracy was −2.23 to −0.09 percentage points. Lower groups receive equal weight by speed and rating here, so sparse cells can influence the summary. Both screens used one training seed. [July input manifest](../benchmark/manifest/local-replication-2026-07.json) · [July results and counts](../reports/local-rating-transfer-replication.json)

**Decision.** Implement the all-rating data path and keep one high-only and one 80/20 short arm in the proposed compact-model pilot. Promote one checkpoint using the owner's primary selection rule. The repeated evidence favors mixed training for assigning probabilities below 2000; it supplies no evidence of a top-choice win in the primary population. Neither result calls for a separate full model per rating.

## Next local tests

**Local board-change pilot, registered before scoring.** On the August development prefix, select up to 32 games per speed/rating cell by game-ID hash and up to 12 nonforced decisions per game from ply eight onward. Fit on the earlier 80% of selected games by start time, keeping tied starts together. Both scorers see the same local regions before and after every legal candidate. The candidate adds a score for the change in region surprise, estimated from smoothed pattern frequencies on training boards. Fit both move scorers with the same schedule. Report games, decisions, top-choice corrections and regressions, and game-resampled uncertainty. Repeat independently on July only if the candidate reduces primary 2000–3000 move-weighted log loss with the paired 95% interval wholly favoring it and its primary top-choice accuracy does not decline. This pilot precedes the compact neural model and the frozen benchmark.

**Outcome: retain direct before/after features as a local reference; defer the surprise score.** Among 334 primary decisions from 32 games (observed ratings 2010–2674), the added score fixed six guesses and spoiled eight. Accuracy went from 22.16% to 21.56%. Human-move log loss improved by 0.0111 nats on average, but the paired 95% interval ranged from a 0.0043 worsening to a 0.0257 improvement. The July replication gate stayed closed. The direct features themselves improved log loss over the simpler 22-weight scorer by 0.0125 nats (95% interval 0.0079–0.0168). This secondary comparison does not establish that a trained MIRA board encoder needs those features.

On 739 lower-rated decisions, the added score improved log loss by 0.0122 nats (95% interval 0.0030–0.0214). Its top-choice change was inconclusive. Warm median CPU latency per decision rose from 1.74 to 1.82 ms; the stored parameter count rose from 21,974 to 32,954 including the learned region frequencies. This small pilot supplies a lower-rating hypothesis, with no promotion into paid training. [Code](local_surprise_probe.py) · [Results and costs](../reports/local-surprise-pilot.json)

The surprise score is a weighted sum of region patterns already available to the direct scorer. This experiment tested whether learning those weights from board frequencies gives the small model a better starting bias. A richer learned description of a position remains a separate hypothesis.

- **One predicted reply.** Train a cheap move scorer on July games. On separate July games, learn when an expected opponent reply should change the score of either of its first two choices. Compare the resulting forecasts on the same August decisions against a correction that only sees the candidate move. Include a control that sees the available replies with uniform weights, to distinguish knowing what replies exist from predicting which one a person would choose. Evaluate the high-rated group first. Count decisions fixed and spoiled, human-move log loss, game-level uncertainty and added cost. This is a screen for the mechanism ahead of the planned compact-model comparison.
- **Do the clocks support the question?** Count the distinct games and movers that actually reach under 15 seconds, using every eligible decision in the local prefixes. For the half-hour-think hypothesis, count opportunities with at least 30 minutes available and then count verified thinks of that length. Split counts by rating population and speed. This measures whether another local clock experiment would be informative.

**Reply decision.** On 506 August primary decisions after July fitting, weighting replies by predicted probability improved log loss relative to uniform reply weights (difference −0.0472 nats, 95% interval −0.0695 to −0.0242, rounded). Against candidate-only correction the difference was −0.0042 (−0.0238 to +0.0164); top-choice accuracy improved by three decisions. This linear proxy missed its registered primary criterion. Retain the cheaper candidate-only comparison when evaluating the real compact encoder. The pure-swap ceiling was 43 second-ranked human moves. The corrections tested could also expose moves below the initial pair. [Results](../reports/local-reply-screen.json)
