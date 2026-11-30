---
goal: Measure Maia, Allie and MARVIN on validation games
version: 1
date_created: 2026-12-01
owner: SOL
status: Planned
tags: [benchmark, inference]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

**Phase 2 — Measure Maia, Allie and MARVIN on validation games.** Establish the scores MIRA must match on the project’s positions. Deliver a validation scorecard for every speed pool, with a reproducible route from a game prefix to each competitor’s probability distribution.

## 1. Requirements & Constraints

- **REQ-201**: Use the phase 1 protocol and native pre-move inputs on identical decision IDs. Cover blitz, rapid and classical, including the registered lower-rating diagnostics. Preserve the frozen final panel for phase 6.
- **CON-201**: Allow at most 5 CU for external baseline inference and caching. Start on local CPU where feasible. Include startup, prefix replay and incomplete attempts in the cost ledger.

## 2. Implementation Steps

Complete the tasks in order.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-201 | **Pin the releases.** Record Maia-3 5M, Allie 2.1 and MARVIN’s research checkpoint marvin_23m_cond_1700k in `benchmark/baselines.md`. Pin code and weight revisions, hashes, training windows, supported rating ranges, input features, precision and inference settings. Include Maia-3 79M only if the three required baselines fit the allocation. | Open | — |
| TASK-202 | **Adapt one position.** For Maia, pass its native board and rating inputs. For Allie, replay the prefix with both ratings, time control and prior clocks. For MARVIN, reconstruct its temporal features from that same prefix. Map official policy outputs to the phase 1 legal UCI distribution. Record any rating clipping and use the registered search and temperature settings. Preserve timing outputs only where supported. | Open | — |
| TASK-203 | **Check cost and parity.** Compare each adapter with its pinned official path on the same small validation fixture. Record per-backend numerical tolerance and cold/warm throughput. Forecast full-panel CU from measured cost. If it cannot fit, apply only a score-independent sampling rule already registered in phase 1 or bring the feasibility issue to the owner before looking at scores. | Open | — |
| TASK-204 | **Run once and cache.** Write one prediction per model and decision. Key caches by manifest, checkpoint, backend, precision and configuration hash. Validate each completed shard before publishing it. Resume missing shards and reuse verified ones. Record coverage gaps explicitly. | Open | — |
| TASK-205 | **Publish the target.** Run the phase 1 scorer on validation. Report top-1, top-3, NLL, calibration, paired differences, game and mover counts by speed and rating, and separate timing denominators. Flag extrapolated ratings and possible training overlap. Publish per-model latency, memory and measured or estimated compute alongside quality. | Open | — |

**Completion check.** All three named policies have a reproducible validation row on the same panel, or the report names the missing baseline and the precise limitation. A partial comparison remains partial.

## 3. Alternatives

- **ALT-201**: A smaller predeclared common panel may preserve all three competitors within budget. Timing support can vary by model.

## 4. Dependencies

- **DEP-201**: Phase 1 validation manifest, prefix records, scorer, frozen protocol and access to the pinned weights.

## 5. Files

- **FILE-201**: `benchmark/baselines.md`, `reports/baseline-validation.md` and `reports/compute-ledger.csv`. Store prediction shards externally and index their hashes in the baseline report.

## 6. Testing

- **TEST-201**: Check castling, promotion, en passant, missing clocks and side-to-move mapping against the official paths. Changing the future continuation must preserve the prediction.
- **TEST-202**: Require unique matching IDs and normalized legal probabilities. Re-scoring the same cache must reproduce every denominator and score.

## 7. Risks & Assumptions

- **RISK-201**: A large model may fit only with a different backend or precision. Annotate that setting and measure its parity before interpreting small differences.

## 8. Related Specifications / Further Reading

[Roadmap](../ROADMAP.md) · [Research protocol](design-human-chess-1.md) · [Architecture](../ARCHITECTURE.md)
