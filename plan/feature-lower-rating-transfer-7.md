---
goal: Measure lower-rating imitation and its transfer to the primary population
version: 1.0
date_created: 2026-12-01
last_updated: 2026-12-01
owner: Astra (design), SOL (implementation)
status: Planned
tags: [evaluation, training, ratings]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

One experiment answers two questions. How well does MIRA predict players below 2000? At fixed training cost, does replacing a fifth of the high-rated training examples with lower-rated examples help predict the 2000–3000 population? October has sufficient raw coverage to propose all twelve lower-rating cells. Split dates, mixture, weighting and promotion rule await owner confirmation. This plan expands tasks 502 and 505 within their existing allocations.

## 1. Requirements & Constraints

- **REQ-701**: Use the mover's pregame rating in the game's Lichess speed pool. Publish the four existing bands below 1000, 1000–1399, 1400–1699 and 1700–1999 separately for blitz, rapid and classical.
- **CON-701**: One L4, at most 5M deployed learned parameters including profiles. Both pilot arms together draw at most 6 CU from the 24-CU population allocation. Lower-rating diagnostics share the existing 2 CU with profiles. Account for input processing, evaluation, retries and cold starts within the project ledger.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-701: Freeze a reproducible all-rating panel before fitting or comparing models.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-701 | After TASK-104 owner review, record dates, primary weighting, opening and forced-move treatment, sample caps, seed, allowable primary accuracy loss and tie rule in `benchmark/protocol.md`. Use the same game-level chronological split for all bands. Exclude held-out professional identities from population training as specified in phase 3. | Open | — |
| TASK-702 | Use `src/mira/schema.py` rating boundaries and the phase 1 manifest path. Stream samples, propagate verified archive hashes and record per-cell counts of decisions, games, distinct movers and valid clocks. Keep the final move labels isolated. Verify no game crosses splits even when opponents fall on different sides of 2000. | Open | — |
| TASK-703 | Run the uniform, train-only opening and timing controls on validation. Cache Maia-3, Allie 2.1 and MARVIN predictions through phase 2 on identical eligible decision IDs. Record native rating coverage, explicit extrapolations, unavailable rows and paired comparison denominators. | Open | — |

### Implementation Phase 2

- GOAL-702: Estimate the value of the mixture under the actual compute constraint. Depends on phase 1 and the phase 4 throughput pilot.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-704 | Propose cycling evenly through the four lower bands within each speed for replacement slots. Draw only from earlier training games. Register the cycle and fallback for exhausted cells before building hashed sample schedules. Proposal for exhaustion is to shorten both arms to their common feasible length. | Open | — |
| TASK-705 | Run the phase 5 matched arms. Share initial weights, rating inputs, training schedule, updates, batch size and four of every five examples. At every fifth slot the high-only arm draws another primary example and the mixed arm draws a lower-rated example of the same speed. Use the slower measured arm to set a common horizon under 3 CU each including validation. Log actual FLOPs, CU, elapsed time, unique exposures and repeated examples by band. | Open | — |
| TASK-706 | Score both arms on the same validation moves. For each cell publish top-1, human-move negative log probability, calibration, counts, paired uncertainty and think-time error on verified durations. Plot observed versus predicted capture, check and quiet-move frequencies by clock pressure, defining quiet as neither capture nor check and allowing checking captures in both named marginals. | Open | — |
| TASK-707 | Proposed selection rule for owner review: retain mixed training if the lower bound of the paired 95% interval for primary top-1 change exceeds zero. Also allow a lower-rating win if its equal-cell top-1 lower bound exceeds zero and the primary lower bound exceeds an owner-approved loss tolerance. Otherwise continue the high-only arm and report the uncertainty. Freeze one model, score final labels once in phase 6, and publish cell-level competitor comparisons at their supported settings. | Open | — |

## 3. Alternatives

### Does mixed training help a strong player in time trouble?

The owner raised a specific transfer hypothesis. A move commonly played below 2000 might also be the move a stronger player reaches for with seconds left. The same lower-rated move could be entirely appropriate in its own position. Use the observed human choice as the target throughout.

```mermaid
flowchart TD
    H["Earlier games: decisions at 2000 to 3000"] --> C["Four shared high-rated decisions per five slots"]
    H --> A["Fifth slot: high-rated decision"]
    L["Earlier games: decisions below 2000"] --> B["Fifth slot: lower-rated decision of the same speed"]
    C --> M1["High-only model"]
    A --> M1
    C --> M2["Mixed-rating model"]
    B --> M2
    M1 --> V["Score identical validation decisions with observed human moves"]
    M2 --> V
    V --> P["Primary: 2000 to 3000 by speed and clock pressure"]
    V --> S["Secondary: four lower-rating bands by speed"]
```

Register this slice before inspecting the pilot results. On the same high-rated decisions for both models, compare the paired change in top-1 and human-move log loss at under 15 seconds, 15–59 seconds, 60–299 seconds and 300 seconds or more. Report missing clocks separately. Show speed, increment, rating-band counts and distinct movers. Estimate the difference between the mixed model's gain under 15 seconds and its gain at 300 seconds or more within comparable speed, rating and increment groups with support in both. Use game-level resampling and disclose sparse groups. This is evidence about predictive transfer under pressure. It cannot establish what a person consciously considered or the quality of their move. Log the rank and probability of the actual move so a move that climbs from twentieth to third is visible even when top-1 stays the same.

Reuse the regular mixture pilot's two checkpoints and cached predictions for this analysis. Test specialist heads separately on one frozen checkpoint so a change in training data cannot be mistaken for a change in architecture.

### Other training approaches

- **ALT-701**: Separate models per rating band increase training and deployment costs. A single rating-conditioned control permits a matched test using the existing budget.
- **ALT-702**: A fixed-high-exposure experiment would ask whether adding extra low-rated examples helps when more work is available. The proposed replacement test estimates the return on our fixed budget.

## 4. Dependencies

- **DEP-701**: Phase 1 frozen protocol and split, phase 2 competitor configurations, phase 3 checksummed train shards and phase 4 compact control with measured end-to-end throughput.

## 5. Files

- **FILE-701**: `benchmark/protocol.md` holds confirmed mixture selection and score aggregation rules. `benchmark/manifest/` holds split metadata. Bulk sample schedules and labels use the existing external data root.
- **FILE-702**: `reports/benchmark.md` carries validation control scores. Phase 5 and 6 scorecards carry matched model comparisons and the compute ledger.

## 6. Testing

- **TEST-701**: Verify band assignment at 999/1000, 1399/1400, 1699/1700 and 1999/2000, including a game with one primary and one secondary mover. Inputs contain only information available at the decision.
- **TEST-702**: Compare hashes of shared rows, step counts, speed sequence and untouched validation IDs across arms. Verify distributions normalize over legal moves. Compare timing metrics only on common valid-clock rows and report their count.

## 7. Risks & Assumptions

- **RISK-701**: A pooled score can rise because a common speed dominates. Freeze weights and show each cell. Report player concentration alongside game-level uncertainty.
- **ASSUMPTION-701**: October counts establish feasibility for a proposed final panel. Recheck coverage after filters and in each earlier month. A single paired training seed measures performance of those checkpoints and leaves seed-to-seed variability unresolved.

## 8. Related Specifications / Further Reading

[Inventory](../reports/data-inventory.md) · [Research protocol](design-human-chess-1.md) · [Training and selection](process-training-selection-5.md) · [Maia-2 unified skill-conditioned model](https://proceedings.neurips.cc/paper_files/paper/2024/hash/250190819ff1dda47cd23cecc0c5a69b-Abstract-Conference.html)
