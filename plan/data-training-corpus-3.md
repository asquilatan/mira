---
goal: Prepare a replayable training corpus
version: 1
date_created: 2026-12-01
owner: SOL
status: Planned
tags: [data, provenance]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

**Phase 3 — Prepare a replayable training corpus.** Build training shards from earlier games using the benchmark parser. The output must support both rating-mixture arms, prediction of human think time and later profile fitting without exposing validation or final decisions.

## 1. Requirements & Constraints

- **REQ-301**: Apply phase 1 definitions of time control, mover rating, missing values and legality. Preserve the prefix of both sides when only one mover qualifies. Keep training labels separate from pre-move features.
- **CON-301**: Use local CPU for collection and cleaning. Limit retained data to volumes justified by the inventory and training budget. Keep per-shard storage and scan costs.

## 2. Implementation Steps

Complete the tasks in order.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-301 | **Choose source windows.** Use the CPU inventory and phase 1 cutoffs to identify earlier eligible months. Record the owner’s source and retention choices. Estimate retained bytes and unique high- and lower-rated decisions before expanding collection. | Open | — |
| TASK-302 | **Reserve evaluation players.** Create `benchmark/style-roster.md` from verified mappings or attributed game records. Record source, dates, time control and rating scale. Reserve whole games involving either side of a profile evaluation roster, including games between two roster members. With no verified roster, record professional evaluation as pending and document the resulting limits on future roster selection. | Open | — |
| TASK-303 | **Filter and deduplicate.** Stream each archive with the phase 1 reader. Deduplicate game IDs and exact game records across all months and reject collisions with reserved validation and test games. Record counts by reason including corrupt records, unknown speed, missing ratings and known bots. Keep sparse cells visible. | Open | — |
| TASK-304 | **Replay and label.** Store a game prefix once with indexed decision plies. Derive legal moves and pre-move context with the benchmark rules. Save the observed UCI move, valid think duration and optional next-ply label separately. Mark terminal replies and missing clock labels explicitly. Partition professional support and query games by global chronological boundaries. | Open | — |
| TASK-305 | **Publish reusable shards.** Write bounded shards and a manifest of source hashes, parser revision, date range, game IDs, eligible ply counts and output hashes. Build high- and lower-rating indices by speed using the same feature schema. Expose distinct mover counts, repetitions, byte cost and end-to-end read throughput. An interrupted shard becomes visible only after validation. | Open | — |

**Completion check.** SOL can recover a sampled decision from its original PGN and reproduce its phase 1 inputs, locate both proposed mixture populations and prove split and player exclusions.

## 3. Alternatives

- **ALT-301**: Use one archive at a time when disk is tight. A sparse cell may require additional earlier months. Record the gap before collecting more.

## 4. Dependencies

- **DEP-301**: Phase 1 inventory, split definitions and parser. Phase 2 validation coverage identifies where additional training data could matter.

## 5. Files

- **FILE-301**: `data/training-manifest.json`, `benchmark/style-roster.md` and `reports/training-corpus.md` index external compressed shards and record source provenance.

## 6. Testing

- **TEST-301**: Intersect game IDs and duplicate fingerprints across all partitions. Intersect both players in every population training game with the reserved professional roster. All intersections must be empty.
- **TEST-302**: Re-ingest a shard after an interrupted write. Require the same IDs and hashes. Check that the benchmark reader and training reader agree on board, clocks, legal moves and label for sampled plies.

## 7. Risks & Assumptions

- **RISK-301**: Repeated games from a small number of high-rated accounts can inflate apparent coverage. Publish distinct games and movers alongside the number of training positions.

## 8. Related Specifications / Further Reading

[Roadmap](../ROADMAP.md) · [Research protocol](design-human-chess-1.md) · [Architecture](../ARCHITECTURE.md)
