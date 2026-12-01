# MIRA Phase 1 Handoff

Updated 2026-12-01. The October 2026 inventory and **TASK-104** owner protocol sign-off are complete. Resume benchmark work at **TASK-105** (fetch/verify `2026-08` train and `2026-09` validation archives via `scripts/fetch-training-archives.ps1`, then build the chronological game-disjoint manifest and run `TASK-106`–`108`). The local July and August architecture screens and their build decisions are recorded in the [experiment registry](experiments/registry.md). [Phase 1 plan](plan/feature-human-chess-benchmark-1.md) · [Frozen protocol](benchmark/protocol.md)

## Resume implementation here

The owner wants implementation to proceed. The order is **reply comparison → compact reference → test whether one think covers two moves**. **TASK-104** protocol decisions are now frozen in [`benchmark/protocol.md`](benchmark/protocol.md). Development fixtures and the separate July/August pilot prefixes can continue exercising code locally while `2026-08` and `2026-09` are ingested. October stays sealed.

**First ticket after compaction: implement the trainable legal-move scorer.** The input adapter is merged in `e58ee81`. Call `encode_compact_input(record)` on either a replayed `DecisionInput` or an inputs-manifest row. It returns 64 absolute square rows, a context vector, and ordered (source, destination, promotion) triples aligned with `legal_uci`. Read the named column constants in the module. Fit any numeric scaling on training rows only and save those statistics with the model. Add the shared square encoder and endpoint projections from the reference design, mask padding before normalization, and verify that the scorer accepts one probability per legal UCI. The current repository environment supports the NumPy adapter; PyTorch is not installed there. Run `.\.venv\Scripts\python.exe -m pytest -q tests/test_compact_inputs.py` for the input contract. [Implemented adapter](src/mira/compact_inputs.py) · [Fixture tests](tests/test_compact_inputs.py)

1. **Reply screen completed.** The frozen July predictor scored the same two leading legal candidates on 506 August primary decisions. The human chose the second-ranked move in 43 cases, the recoverable ceiling for a pure swap on this sample. The implemented correction could also demote both candidates. Candidate-only correction got 103 moves right, equal weighting of legal replies got 95, and weighting replies by predicted probability got 106. Predicted replies improved human-move log loss over uniform replies. Against candidate-only scoring the difference was −0.0042 nats (95% interval −0.0238 to +0.0164), missing the registered criterion. Median one-position CPU time was 2.25 ms versus 0.64 ms for candidate-only scoring. **Move on to the compact reference.** Keep all three comparison arms for its later reply experiment. Defer training a compressed reply predictor until explicit replies improve on the candidate-only head with the actual encoder. Reproduce the local screen with `.\.venv\Scripts\python.exe -B experiments/reply_screen.py`. [Code](experiments/reply_screen.py) · [Results](reports/local-reply-screen.json)
2. **Build one compact reference.** Start with the absolute 64-square input and the ordered legal UCI list. The next trainable pieces are a shared board encoder, one score per legal move including each promotion choice, and the move-conditioned duration head. Plug the model into the existing scorer using a replayed fixture. Verify finite training gradients, normalized legal probabilities, invariance to batch padding, empty terminal actions, missing timing labels and reproducible checkpoint reload before a paid run. The proposed four-block, width-96 model is the smaller development candidate. Final encoder size, timing settings and training mix remain open. [Reference architecture](ARCHITECTURE.md#reference-design-for-sol) · [Implementation tasks](plan/feature-compact-model-4.md)
3. **Test whether a prior think pays for the next move.** Once the compact model is frozen, replay real game prefixes. For the mover's previous turn, derive verified think time from that player's clock readings. For the intervening opponent turn, save the probability the model assigned to the observed reply **before** it occurred. Both are available by the new decision. Fit a small interaction between prior think time and reply surprise on training games. Compare against a same-capacity head with the same two inputs acting separately, and shuffle prior think times within comparable clock, speed and game-stage groups as a check. Keep current-turn duration and future moves out of all inputs. On identical later games, report pre-move timing error and human-move probability separately, with coverage for valid prior clocks. Advance only the output that actually improves; include cold-prefix reconstruction in cost. [Earlier proposal](plan/design-moonshot-architectures-8.md#what-happened-to-the-first-twelve-pitches)

## Architecture research history

Two GPT-6.2 SOL agents proposed six architectures. The first local experiment scored how a move changes the familiarity of piece arrangements. The higher-risk alternative asks which candidate best explains a visible part of the board. The lower-cost alternative learns to recognize the same local chess pattern on different files. These are reserve ideas for later research. The separate clock-support script and its output remain unreviewed working-tree artifacts. [Ranked architecture brief](plan/design-moonshot-architectures-8.md#second-sol-review-for-the-implementing-model)

**Update after the first implementation.** One SOL agent ran the local-surprise pilot. Direct before/after region features helped a small scorer assign probability to high-rated human moves. Adding an explicit surprise score missed the primary selection rule. Retain the direct scorer as a local reference, defer the added score, and preserve July for other work. The inverse board-explanation and learned-alignment proposals remain untested. [Decision and evidence](experiments/registry.md#next-local-tests)

## Archive and inventory

- October 2026 is the owner-confirmed first archive. Its SHA-256 matches Lichess's published digest. The 30,982,323,881-byte compressed file is retained at `D:\mira_data\raw\lichess_db_standard_rated_2026-10.pgn.zst`. The source manifest was committed in `05a3484`. [Source manifest](benchmark/manifest/sources.json)
- Rust scanned all **95,395,628** published records, found **60,237,245** header-eligible games, and replay-verified **59,967,168** unique games across blitz, rapid, and classical at all ratings. The full report is committed, and its machine-readable output is at `D:\mira_data\inventory_2026-10.json`. [Coverage report](reports/data-inventory.md)
- Full inventory took **54 min 58 s** wall time and **8,276.55 s** sampled CPU time, with **6.04 GB** peak RAM. SHA-256 verification took another **30 min 6 s** wall time. Lifetime Colab usage is **0 CU**.
- All 14 tests passed after rebuilding Rust in release mode. Rust also matched the Python reference for counts, exclusions, and coverage cells on the first 3,000 archive records. The inventory fixes are `5f41a26` for progress logging and CPU timing, `ff89807` for clock counts, and `348a373` for decompressed byte accounting. [Rust parity test](tests/test_rust_parity.py)

## Coverage to review

These are replay-verified game counts by mover rating. A game appears in two bands when its players fall in different bands. The coverage report includes lower ratings, distinct movers, and usable durations.

| Mover rating | Blitz | Rapid | Classical |
|---|---:|---:|---:|
| 2000–2199 | 5,328,481 | 1,035,575 | 34,603 |
| 2200–2399 | 2,001,544 | 240,596 | 7,821 |
| 2400–2599 | 566,602 | 38,680 | 1,526 |
| 2600–2799 | 99,119 | 2,694 | 29 |
| 2800–3000 | 8,718 | 176 | 3 |

Under the proposed screen of 500 games and 50 distinct movers, 12 of 15 primary cells qualify. Rapid 2800–3000 has 16 distinct movers, classical 2600–2799 has seven, and classical 2800–3000 has one. Classical 2400–2599 qualifies with 196 movers, but only 70.6% of its eligible decisions have a usable duration under the current clock rule.

## TASK-104 owner decisions (Confirmed 2026-12-01)

All Phase 1 benchmark settings are confirmed and frozen in the [protocol](benchmark/protocol.md). [Research design](plan/design-human-chess-1.md)

| Decision | Confirmed setting |
|---|---|
| Chronological windows | `2026-10` reserved final `test`, `2026-09` `validation`, `2026-08` and earlier `train`. Source manifest records baseline cutoffs of `2025-07` (Maia-3), `2025-12` (MARVIN), and `2026-08` (Allie 2.1). |
| Rating bands and sparse cells | Confirmed boundaries; screen of `>= 500` games and `>= 50` distinct movers per `(speed, rating_band)` cell for headline inclusion (`Option A`). Sparse cells (`Rapid 2800-3000`, `Classical 2600-2799`, `Classical 2800-3000` in Oct 2026) published descriptively with counts. |
| Evaluation sample | Up to `5,000` games per `(speed, rating_band)` cell (`1` decision/game), scaled down uniformly only if Phase 2 baseline scoring exceeds its `5 CU` budget (`Option A`). |
| Opening and forced moves | Exclude forced 1-move positions (`num_legal_moves == 1`) from headline scoring (report separately); retain `ply 0+` in headline alongside opening-ply and `train_position_freq` slices (`Option A`). |
| Clock eligibility | Keep all eligible `ply 0+` moves for move prediction (with explicit pre-move/missing flags and a common complete-clock subset comparison); score timing prediction strictly on verified clock durations (`ply >= 2`, valid clock, verified increment start; `Option A`). |
| Headline weighting | Equal-weight mean of eligible primary bands within each speed pool, then equal `1/3` weight across `blitz`, `rapid`, and `classical` for the overall headline, with the move-weighted mean published alongside (`Option A`). |
| Allie 2.1 comparison | Paired 10,000-draw game-clustered bootstrap 95% CI for `(MIRA - Allie 2.1)` Top-1 (`Option A`): Win `> 0`, Close `> -1.0 pp` (with NLL difference and CI reported beside either claim). |

## After protocol confirmation

1. Record the confirmed choices in the protocol and plan. Confirm which additional months the benchmark needs before downloading another archive. Use the confirmed storage root and retention policy.
2. Profile the split and scoring path on a representative slice before processing full archives. The current Python manifest builder accumulates replayed games and decisions in memory, and the control CLI loads training JSONLs into memory. The builder accepts explicit source entries, while the CLI currently falls back to `url="local"` and `month="unknown"`. Carry verified archive provenance forward from the source manifest. [Manifest builder](src/mira/manifest.py) · [CLI](src/mira/cli.py)
3. Produce the chronological game-disjoint manifest with confirmed dates, filters, and seed. Verify the split boundaries and file hashes. Keep bulk inputs and isolated labels in `D:\mira_data\manifest\` and commit the manifest metadata under `benchmark/manifest/`.
4. Score the uniform and train-only opening and timing controls on validation. Publish `reports/benchmark.md` with coverage, score denominators, and paired uncertainty. Reserve final test labels for Phase 6. Mark TASK-105–108 complete once the artifacts are verified, then proceed to Phase 2. [Phase 1 plan](plan/feature-human-chess-benchmark-1.md) · [Phase 2 plan](plan/feature-competitor-baselines-2.md)

## Workspace and operating constraints

- Work in `D:\VS\mira` with `.\.venv\Scripts\python.exe`. Run tests with `-m pytest -q`. The repo configures the gitignored `.pytest_tmp` directory for Windows. The release binary is at `rust/mira_fast/target/release/mira_fast.exe`. Rebuild with `cargo build --release --locked --manifest-path rust/mira_fast/Cargo.toml`. [Python configuration](pyproject.toml) · [Rust inventory source](rust/mira_fast/src/main.rs)
- Keep archives, shards, and bulk temporary files on `D:` outside Git. The confirmed bulk root is `D:\mira_data\` and retention is `retain`. Use small, atomic Git commits with the existing hooks enabled.
- Use at most 5,000,000 deployed learned parameters. The lifetime Colab ceiling is 50 CU on one L4, with up to 40 CU for planned work and 10 CU for recovery or frozen evaluation. Track CU, elapsed time, and estimated FLOPs separately. [Project instructions](AGENTS.md)
- Local study notes remain in the gitignored `notes/` directory. Fixture outputs are available for the inventory and scorer. [Fixture inventory](reports/fixture-data-inventory.md) · [Fixture scorecard](reports/fixture-benchmark.md) · [Roadmap](ROADMAP.md)
