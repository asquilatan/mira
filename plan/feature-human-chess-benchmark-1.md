---
goal: Build a reproducible CPU benchmark for human chess decisions
version: 1
date_created: 2026-12-01
owner: SOL
status: Planned
tags: [benchmark, data, evaluation]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

Phase 1 ends when SOL can turn a real archive into auditable decision records and score reference predictions on them. The first useful output is an inventory of how many different people and games represent each rating band in each speed pool. Phase 2 plugs the named competitors into the same scorer.

## 1. Requirements & Constraints

- **REQ-101**: Cover rated standard Lichess blitz, rapid and classical. Assign each decision by the mover’s pregame rating in that speed pool. Count both players separately when appropriate. Report primary coverage from 2000 through 3000 and secondary coverage below 2000.
- **REQ-102**: Preserve full move prefixes and historical clock annotations for selected games. Store the human move, its duration and subsequent play outside the model-input record.
- **CON-101**: Use local CPU for ingestion, validation and scoring inexpensive controls. Keep raw data and bulk generated shards outside source control. Ask the owner about uncertain scientific specifications before freezing them.

## 2. Implementation Steps

### Inventory one archive

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-101 | Select one official standard-rated monthly archive with the owner. Record its URL, month, compressed size, checksum and storage location in the source manifest. For a prospective final month, first check the reference models’ training cutoffs. An older archive can exercise the pipeline. | [Complete](../benchmark/manifest/sources.json) | 2026-12-01 |
| TASK-102 | Read the compressed PGN sequentially. Parse headers for speed, date, identity, rating and bot indicators before doing expensive board replay. Scan the whole month for coverage, including sparse cells. Count reasons for malformed or excluded records. For retained games preserve both sides’ moves, clocks and metadata even if only one side is in range. | [Complete](../reports/data-inventory.md) | 2026-12-01 |
| TASK-103 | In the inventory report, distinguish header counts from replay-verified counts and sample estimates. Tabulate games, decisions, unique movers, top-five mover share, missing clocks and usable duration labels by month, speed and mover-rating band. Record input bytes, retained bytes, peak disk use and elapsed CPU processing time before selecting another month. | [Complete](../reports/data-inventory.md) | 2026-12-01 |

**Storage choice.** Prefer one resumable download of the compressed archive if there is room for that file plus filtered outputs. Read it through a streaming decompressor directly into the parser. The compressed file makes retries cheap. If disk is tighter, stream the remote archive directly and persist deduplicated, checksummed filtered shards. Both methods still transfer the full compressed month for a full inventory. On failure, discard incomplete output shards or resume from a verified boundary. Treat a partial scan as a pipeline test. Retain raw archives according to the owner’s storage choice. Lichess publishes compressed PGNs and documents clock precision. [Lichess open database](https://database.lichess.org/)

### Freeze decision records and the evaluation protocol

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-104 | After the inventory, present speed-by-rating coverage to the owner. Agree on time windows, rating sub-bands, sample sizes, opening and forced-move treatment, clock eligibility, score weighting and the margin for a “close” result. Preserve sparse cells with counts. Add months only where the split or coverage requires them. | [Complete](../benchmark/protocol.md) | 2026-12-01 |
| TASK-105 | Deduplicate whole games by source ID and duplicate record before chronological splitting. Reserve disjoint training, validation and final game IDs. Sample decisions deterministically according to the frozen protocol and save source, split, seed, filters and manifest hashes. Record baseline exposure as unknown where training dates cannot be verified. | Open | — |
| TASK-106 | Export decision ID, game ID, ply, game prefix, legal UCI moves, speed, ratings, time control and available pre-move clocks. Link labels by decision ID. For conventional increment games derive move time from the mover’s prior reading plus earned increment minus its post-move reading, only where the convention is verified. Preserve missingness and flag inconsistent readings. Compute opening familiarity using earlier training data only. | Open | — |

### Demonstrate scoring before loading competitors

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-107 | Accept predictions keyed by manifest ID and model revision, with one normalized probability per legal UCI move and optional timing output. Verify IDs, legal support and normalization. Score a uniform legal policy and a train-only opening-frequency control with uniform fallback. Compare time estimates with a train-only median by speed and clock band. | Open | — |
| TASK-108 | Generate a validation scorecard per speed and rating band with denominators, top-1, top-3, human-move NLL, calibration bins and paired intervals clustered by game. Give timing its own denominator and report absolute error in seconds. Missing timing output stays unavailable. Report exclusions and sparse cells. Reserve final labels for phase 6. | Open | — |

## 3. Alternatives

- **ALT-101**: Start development on a small PGN fixture when a monthly archive is unavailable. A complete month supplies the first actual coverage report.

## 4. Dependencies

- **DEP-101**: An owner-selected archive or existing local copy, a streaming decompressor, a PGN reader and a standard-chess rules library. Additional complete time windows are needed for a chronological validation and final panel.

## 5. Files

- **FILE-101**: Planned outputs are `reports/data-inventory.md`, `benchmark/protocol.md`, `benchmark/manifest/` and `reports/benchmark.md`. The manifest identifies the external location and hashes of bulk records and label files.

## 6. Testing

- **TEST-101**: A second pass on identical input reproduces IDs and counts. Splits share zero games and an interrupted ingest followed by a retry produces each retained game once.
- **TEST-102**: Change the target move, its clock and the future continuation. Inputs at that decision must stay identical. Test increment handling, missing readings, castling, en passant and all promotion types for both colors.
- **TEST-103**: With K legal moves the uniform policy has NLL equal to ln(K). Identical prediction files have zero paired difference. Deliberately missing a prediction raises an error before comparison. Report infinite NLL for zero probability on the human move.

## 7. Risks & Assumptions

- **RISK-101**: Rare classical or high-rated players may dominate a slice by playing repeatedly. Report distinct movers and concentration before drawing conclusions. One pilot month may be insufficient for clean splits or a competitive claim.
- **ASSUMPTION-101**: The initial archive, local storage path and raw-file retention policy are open. The numerical proposals in the research design become protocol settings only after owner confirmation.

## 8. Related Specifications / Further Reading

The roadmap defines the phase handoff. The research design lists candidate filters, metrics and baseline configurations. [Roadmap](../ROADMAP.md) · [Research design](design-human-chess-1.md) · [Model architecture](../ARCHITECTURE.md)
