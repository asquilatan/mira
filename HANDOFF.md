# MIRA Phase 1 Handoff

Updated 2026-12-01. The October 2026 inventory is complete. Resume benchmark work at **TASK-104**, the owner review of coverage and benchmark settings. The local July and August architecture screens and their build decisions are recorded in the [experiment registry](experiments/registry.md). [Phase 1 plan](plan/feature-human-chess-benchmark-1.md) · [Draft protocol](benchmark/protocol.md)

## Architecture handoff for the next implementer

Two GPT-6.2 SOL agents proposed six architectures in the latest ideas-only round. **My first pick is to score how a move changes the familiarity of local piece arrangements.** The crucial control gets the same before-and-after regions, so both designs see the rook vacate its old square and arrive near the king. The comparison asks whether learning the probability of those arrangements helps predict the human move. The high-risk alternative asks which candidate best explains a visible part of the current board. The lower-cost alternative learns to recognize the same local chess pattern on different files. The brief specifies the computation, comparison and failure mode for each. None of the six has a measured gain or a compute allocation. [Ranked architecture brief](plan/design-moonshot-architectures-8.md#second-sol-review-for-the-implementing-model)

Local work on the previously registered reply and clock-support screens was interrupted before review. The working tree contains exploratory scripts and a clock-support output. Treat them as unfinished artifacts. The new architecture pitches are ready for another model to implement.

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

## TASK-104 owner decisions

The archive, storage root, and retention are confirmed. The owner still needs to confirm the following benchmark settings. [Draft protocol](benchmark/protocol.md) · [Research design](plan/design-human-chess-1.md)

| Decision | Proposal or question |
|---|---|
| Chronological windows | Reserve October 2026 for the final test, use September for validation and August or earlier for training, or run an interim chronological pilot within October. The source manifest records reported baseline cutoffs of 2025-07 for Maia-3, 2025-12 for MARVIN, and 2026-08 for Allie 2.1. |
| Rating bands and sparse cells | Confirm the current boundaries and the proposed screen of at least 500 games and 50 distinct movers per speed and rating band. Keep descriptive counts for sparse cells. |
| Evaluation sample | Up to 5,000 games per cell, with one decision per game. |
| Opening and forced moves | Exclude positions with one legal move from headline scoring. Confirm retaining ply 0 onward with opening and familiarity slices or using a fixed early-ply cutoff. |
| Clock eligibility | Confirm the current verified-duration rule and the separate timing denominator in the protocol. |
| Headline weighting | Confirm equal weight for eligible primary bands within each speed and choose equal-speed or move-weighted aggregation across speeds. |
| Allie 2.1 comparison | Use the lower bound of the paired 95% CI for MIRA minus Allie top-1. Proposed win is above zero and proposed close is above −1.0 percentage points. |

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
