---
goal: Score the frozen model and report the comparison
version: 1
date_created: 2026-12-01
owner: SOL
status: Planned
tags: [benchmark, release]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

**Phase 6 — Score the frozen model and report the comparison.** Answer the primary question on later, reserved human games using the same protocol for MIRA and the released competitors. The report must identify which rating bands and speeds the evidence covers.

## 1. Requirements & Constraints

- **REQ-601**: Verify the checkpoint, competitors, manifest, scoring rules and sampling settings before reading final labels. Preserve the registered panel and use identical decision IDs for every paired move comparison.
- **CON-601**: Budget 3 CU for final scoring. The shared 10-CU contingency is available only for recovery or completion of the frozen evaluation. Log its purpose and reconcile actual project spend against the 50-CU lifetime ceiling.

## 2. Implementation Steps

Complete the tasks in order.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-601 | **Verify the freeze.** Resolve phase 5 assets from their hashes and verify phase 1 protocol and final manifest. Match each baseline to its phase 2 checkpoint, adapter and settings. Verify chronological and player exclusions. Record the per-speed eligibility and comparison rules before scoring. | Open | — |
| TASK-602 | **Produce final predictions.** Replay the reserved prefixes through each frozen policy, reading input records only. Reuse cached predictions only on exact manifest, revision and settings matches. Validate legal distributions, unique IDs and timing coverage. Resume interrupted work only on missing or invalid shards with the same settings. | Open | — |
| TASK-603 | **Score human move prediction.** Join completed predictions to labels by decision ID. Produce per-speed and per-rating counts, top-1, top-3, NLL, calibration and paired game-bootstrap intervals. Check mover concentration and the registered mover-resampling sensitivity. Apply the owner-confirmed win and closeness rules and report inconclusive intervals or unavailable comparisons explicitly. | Open | — |
| TASK-604 | **Score behavior and cost.** Evaluate duration forecasts against observed timing and the train-only median, with separate conditional and pre-move denominators. Report lower-band move frequencies, professional correct/neutral/peer comparisons, unfamiliar openings, time pressure and selective-reconsideration costs where eligible. Quantify deployed parameters, full-model latency, mean GFLOPs per decision, aggregate training and inference FLOPs and cumulative CU. | Open | — |
| TASK-605 | **Publish the evidence.** Write the final scorecard with a result for each named comparator, data coverage, baseline training-overlap caveats, sparse cells and reproducibility details. Record any run failure, repair and exact affected IDs. Changes to learned weights, thresholds or metrics after unsealing would form a new experiment requiring a fresh holdout. | Open | — |

**Completion check.** The final tables can be regenerated from archived predictions and frozen manifests. Each claim names its speed, rating range, denominator and uncertainty.

## 3. Alternatives

- **ALT-601**: Where timing or professional data are missing, report the supported move predictions and label the unavailable endpoint. For incomplete paired coverage, withhold the affected competitive claim.

## 4. Dependencies

- **DEP-601**: Phase 1 reserved panel and protocol, phase 2 pinned adapters, phase 3 provenance and phase 5 freeze manifest.

## 5. Files

- **FILE-601**: `reports/final-benchmark.md`, `reports/final-run-manifest.json` and `reports/compute-ledger.csv`. Link external predictions, weights and source data by immutable identity.

## 6. Testing

- **TEST-601**: Recompute scorecards from cached predictions without inference. Verify denominator equality on every paired endpoint and zero paired difference when a model is compared with itself.
- **TEST-602**: Check every aggregate against its frozen weights, disclose excluded cells, and reconcile phase subtotals with the lifetime ledger including retries and contingency.

## 7. Risks & Assumptions

- **RISK-601**: A narrow top-rating cohort or an imprecise interval can leave the primary question unresolved. Report that outcome at the registered budget.

## 8. Related Specifications / Further Reading

[Roadmap](../ROADMAP.md) · [Research protocol](design-human-chess-1.md) · [Architecture](../ARCHITECTURE.md)
