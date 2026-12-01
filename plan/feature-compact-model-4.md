---
goal: Build and profile the compact policy and timing model
version: 2
date_created: 2026-12-01
owner: SOL
status: In progress
tags: [architecture, profiling]
---

# Introduction

![Status In progress](https://img.shields.io/badge/status-In_progress-yellow)

**Phase 4 — Build and profile the compact policy and timing model.** Deliver a working single-pass reference model on replayed games. Phase 5 uses this control to measure the value of training mixtures and additional computation.

## 1. Requirements & Constraints

- **REQ-401**: Use only pre-move information at inference. Emit one probability per legal UCI move and a human duration forecast. Keep the full deployed parameter count, including frozen weights, heads and all profile vectors, at or below 5,000,000.
- **CON-401**: Use at most 2 CU for L4 throughput, memory and save/resume profiling. Complete functional and data-path checks on CPU first.

## 2. Implementation Steps

Complete the tasks in order. The [reference design](../ARCHITECTURE.md#reference-design-for-sol) defines the tensors and masking contract. Exercise the [training recipe](process-training-selection-5.md#training-recipe-for-the-first-run) on the phase 4 fixture before measuring a paid step.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-401 | **Register the control.** Record the owner-selected encoder size and timing design in `experiments/control.md`. The four-block width-96 and six-block width-128 models are candidates. Specify optimizer, loss weighting, duration representation, inference precision and missing-value behavior before profiling. | Open | — |
| TASK-402 | **Implement the policy.** The [input adapter](../src/mira/compact_inputs.py) covers board state, rights, mover/opponent ratings, speed, clocks with validity flags and legal endpoints including promotions. Terminal boards return an empty action set. Next fit normalization on training data, implement the shared learned square encoder and legal-move scores, and mask padding before normalization. | In progress · input encoding verified | 2026-12-01 |
| TASK-403 | **Implement timing and sampling.** Train the timing head only on usable duration labels. Support neutral population predictions and the confirmed profile interface. If timing is conditional on a candidate move, combine conditional forecasts with policy probabilities for a pre-move forecast. Live inference can sample a legal move and then its duration. Benchmark inference returns the full distribution without sleeping. | Open | — |
| TASK-404 | **Exercise normal entry points.** Run a small train step and perform inference on a replayed game via the same adapter used by the scorer. Check that a short repeated batch can be fitted, finite gradients reach both supervised heads, and missing timing labels still allow move learning. Count unique learned weights and reserve capacity for any profiles planned for deployment. | Open | — |
| TASK-405 | **Measure and restore.** On one L4 profile a representative batch, including transfers, padding and a complete optimizer step. Test restart with saved weights, optimizer, scheduler, data cursor and RNG. Record positions per CU, usable memory, full-model cost coverage, batch-one latency and the affordable phase 5 step count. Disconnect after profiling. | Open | — |

**Completion check.** The scorer accepts MIRA predictions, restored checkpoints reproduce the control, and SOL can state how many matched training updates fit the agreed budget.

## 3. Alternatives

- **ALT-401**: A slower data loader can be optimized with compiled chess processing if an end-to-end profile justifies the work. Keep the control architecture fixed while measuring that improvement.

## 4. Dependencies

- **DEP-401**: Phase 3 training manifest, phase 1 adapter contract and validation fixture, confirmed size and timing choices, one L4 for the measured pilot.

## 5. Files

- **FILE-401**: `experiments/control.md`, `reports/model-pilot.md` and `reports/compute-ledger.csv`. The pilot report identifies the checkpoint format and inference configuration.

## 6. Testing

- **TEST-401**: Check both colors, all promotions, castling, en passant, terminal states and missing clocks. Batching a position with longer move lists must preserve its legal distribution within the registered precision tolerance.
- **TEST-402**: Changing future moves or actual think duration cannot change the input at the decision. A restored model must reproduce predictions and the next training batch before the L4 pilot is complete.

## 7. Risks & Assumptions

- **RISK-401**: A backbone FLOP estimate omits heads and extra calls. Report theoretical matrix work separately from measured runtime and full-step estimates.

## 8. Related Specifications / Further Reading

[Roadmap](../ROADMAP.md) · [Research protocol](design-human-chess-1.md) · [Architecture](../ARCHITECTURE.md)
