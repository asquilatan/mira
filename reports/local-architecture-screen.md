# Local architecture screen, 1 December 2026

This is an exploratory screen on earlier human games. It asks which ideas warrant a stronger test before a full training run. MIRA's benchmark protocol and final month are still awaiting owner confirmation. No October games or competitor predictions enter these experiments.

## Sample

We fetched bytes 0–4,194,303 of the official August 2026 compressed Lichess archive and retained the complete games from that prefix. All 12,710 games replayed and have the UTC date 1 August. Before the probe-specific filters, 760 blitz, 139 rapid and nine classical games had at least one player rated 2000–3000. This early part of one day gives very little coverage of classical play or the highest ratings. The probes use separate sampling rules, so their absolute accuracy scores cannot be compared to each other. [Source manifest and hashes](../benchmark/manifest/local-pilot-2026-08.json)

## Reading the experiments

The GPU experiment asks whether describing moves as a mixture of chess habits is better than adding scores for the very same habits. Both models can identify the same recapture, check or developing move. A gain measures something about *how the votes are combined*, because both models already have those facts.

The CPU experiment asks whether the order of a mover's older choices adds information once the model already knows the latest choice and a summary of the preceding choices. Both models have access to the same moves. It tests a cheap approximation to memory. A model that learns a persistent plan across several turns is a separate experiment.

## Results and decisions

| Comparison | Held-out games and decisions | What changed | Decision |
|---|---|---|---|
| Habit mixture against a flat scorer with identical facts | 83 games, 4,356 decisions. Fit on 317 earlier-starting games and 18,647 decisions. | Both got 18.25% correct. Each fixed exactly 83 choices the other missed. The mixture increased human-move log loss by 0.0270 nats, with a paired game-bootstrap 95% interval of +0.0199 to +0.0343. Higher loss is worse. | Retain the flat scorer as the cheap reference. This six-predicate mixture has no case for paid training. Other grammars remain untested. |
| Recent choices weighted in chronological versus reverse order | 284 games, 2,699 decisions. Fit on 566 earlier-starting games and 5,326 decisions. | Chronological weighting gained 0.11 percentage points in accuracy. Its 95% interval ran from −0.15 to +0.41 points. On the 2,639 decisions with comparable histories from other games, substituting another game's history also produced no clear change. | Defer this hand-built memory feature. Keep the learned-plan proposal open until board-aware histories and a comparable ordinary memory model are available. |

The habit heads used 28 weights each and four stages of the game. Both saw captures, captures on the opponent's previous landing square, checks, minor-piece moves off their home rank, noncapturing pawn moves onto the two central files, and checking captures, plus a fallback. The previous-square feature includes captures after a quiet opponent move. Their evaluation games started between 00:03:17 and 00:04:19 UTC. Of the held-out decisions, 3,576 came from blitz and 780 from rapid. The history heads used 51 weights each and described earlier choices by piece type and destination region. Their matched-history comparison included 2,360 blitz and 279 rapid decisions. Neither comparison covered classical or the 2800–3000 band on its main matched sample. Whole games stayed together across splits. Nearby start times and recurring players limit extrapolation. The intervals resample games and omit training-seed and player-to-player variability.

**Checks.** When synthetic choices came from a known habit mixture, the GPU test detected its advantage. When choices came from a flat scorer, the advantage reversed. Uniform labels gave no clear difference in log loss. GPU losses and gradients also passed numerical reference checks. These controls establish that the experiment can detect a difference under known conditions. [Human GPU results](local-habit-pilot.json) · [Synthetic controls](local-habit-synthetic.json) · [History results](local-history-pilot.json)

**Cost.** The definitive human habit run took 26.72 seconds on a GTX 1660 SUPER system, including 25.05 seconds for CPU preparation. Fitting each GPU head took about 0.1 seconds. The definitive history run took 30.20 seconds on CPU, including 29.42 seconds of preparation. These times apply to the small probes; a full board model has a different cost. Paid Colab usage was 0 CU. The ledger includes the earlier GPU checks and two CPU attempts that reached fitting but failed at JSON serialization. [Compute ledger](compute-ledger.csv)

**Next experiment.** Train one compact board model on the agreed training split. Cache its predictions and board features on earlier development games. Use the same cache to estimate how often anticipating a reply could repair a missed move. If pursuing plan memory, compare remembered plans to ordinary memory on the same genuine game prefixes. Test a selected mechanism on a fresh game block before spending on a long run. The present comparisons give no ranking against Allie.

### Reproduce

Use the repository environment and the verified PGN from the sample manifest. These commands print JSON to standard output. The habit probe uses the Windows OpenCL GPU driver. The history probe uses CPU NumPy.

```powershell
python experiments/habit_probe.py --pgn data/pilot-2026-08.pgn --before 2026-10-01 --games 400 --steps 100
python experiments/habit_probe.py --games 400 --steps 100
python experiments/persistent_history_probe.py data/pilot-2026-08.pgn
```
