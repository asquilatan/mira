---
goal: Train, compare and freeze MIRA
version: 2.1
date_created: 2026-12-01
last_updated: 2026-12-01
owner: SOL
status: Planned
tags: [training, validation, personalization]
---

# Introduction

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

**Phase 5 — Train, compare and freeze MIRA.** Use the phase 4 pilot to turn CU into affordable updates. Compare decisions on validation while the final panel remains sealed. End this phase with one executable configuration for the final comparison.

## 1. Requirements & Constraints

- **REQ-501**: Register each comparison before training with its cohort, validation metric, seed, checkpoint rule and predicted compute. Keep actual per-speed and per-band scores available when reporting an aggregate.
- **CON-501**: Up to 24 CU for population training, 4 CU for shared-encoder or reconsideration experiments and 2 CU for professional profiles and lower-rating diagnostics. The proposed 6-CU mixture pilot is part of the 24 CU.

## 2. Implementation Steps

Complete the tasks in order.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-501 | **Lock decisions before spending.** Use measured positions per CU to size equal training arms. Confirm mixture ratios, how to decide an inconclusive pilot, validation weights, early stopping, and timing-loss design. Reserve the 4 CU for the cheap reply predictor comparison. Register candidate count, rollout depth and trigger for the reconsideration comparison. | Open | — |
| TASK-502 | **Run the matched mixture pilot.** For the proposed high-only versus 80/20 pilot, start from identical weights, predeclare the same update count and use identical examples for four out of five positions. Replace the fifth in the mixed arm with a lower-rated decision in the same time control. Match data windows, seed, schedule and batch size. Cap each arm at 3 CU including validation. Compare paired validation differences and record unique positions, players, repetitions and actual compute. | Open | — |
| TASK-503 | **Continue one population model.** Resume the selected arm within the remaining population allocation. Learn population timing from observed human durations. If profiles use a shared projection, learn it on training identities with a neutral-profile mode. Track high-band scores, NLL, timing, lower-band behavior, cumulative CU and repeated games at each validation checkpoint. Apply the registered stop and tie rules. | Open | — |
| TASK-504 | **Test reconsideration.** Train candidate corrections on training-only moves using legal predicted opponent replies. On identical validation IDs compare initial policy alone, always reconsidering and the proposed trigger. Reuse cached initial and revised distributions. Replay prefixes for line reuse. Report revised top-1 and NLL, trigger frequency, extra encoder calls, latency and live-equivalent mean GFLOPs. Keep zero additional reply calls on the initial-policy path. Charge any competing attack-feature experiment to the same 4 CU. | Open | — |
| TASK-505 | **Evaluate style and lower ratings.** Freeze the population encoder. Fit the proposed profile vectors on earlier support games only. Compare correct, neutral and rating-matched peer profiles on the same later validation games, including unfamiliar positions after the opening. Record roster provenance, support count and per-player uncertainty. For each lower band, compare predicted capture, check and quiet-move mass to observed frequencies by clock pressure. | Open | — |
| TASK-506 | **Freeze one release.** Choose weights, trigger, timing and sampling settings using only registered validation rules. Save hashes for inference code, configuration, complete roster and checkpoint. Recount all deployed parameters. Disclose unresolved comparisons, measured training FLOPs, discarded runs and CU left for final scoring. | Open | — |

**Completion check.** A clean reload reproduces the selected validation predictions. The freeze manifest identifies every asset phase 6 needs, including the neutral policy if style data are unavailable.

### Training recipe for the first run

**Confirmed experiment priority.** The owner chose the cheap reply predictor for the existing 4-CU architecture allocation. Compare it with intuition and explicit opponent replies. Use the endpoint-only head to control for adding trainable capacity. The following numbers are Astra’s proposed starting recipe for registration. Scientific choices still open include the mixture, primary metric weighting, allowed top-1 tradeoff, practical closeness margin and profile roster. Record the owner’s choices before comparing scores. Keep one configuration per comparison. A grid over the numbers below would consume the training budget before testing the hypothesis.

#### Assemble one optimizer batch

1. Construct an ordered stream of game ID and target ply pairs from training shards. With the proposed sampler, draw the speed and rating cell using registered weights, rotate through shuffled games within that cell, then select a valid ply from the eligible mover. Sample without replacement until the cell is exhausted. Reshuffle on each subsequent pass, record repeats, and avoid two positions from the same game in an effective batch where the supply permits. Record realized cell weights and the most frequent movers’ share. Compute early-opening frequencies and normalization constants on training games only.
2. For the mixture experiment use identical initial weights, phase 4 control, common seed (proposed 17), effective batch size, update count, optimizer and learning-rate trajectory. Build a five-position replacement schedule across batch boundaries. Four rows are identical between arms. For the fifth row keep the speed and replace the high-rated example with a lower-rated one in the mixed arm. Compare exposure counts and measured FLOPs, since legal-move counts can change padded work even at equal updates.
3. Form the board and numeric context immediately before the human move. Require the recorded label to map to exactly one legal candidate. Keep the actual elapsed time, next opponent move, result, future clock readings and postgame annotations out of the prediction inputs. Train move imitation on all eligible moves. Skip the timing loss on ambiguous or missing clocks. Retain the row for move learning. Track forced moves separately under the confirmed cohort rule because their move NLL is always zero.
4. Target an effective batch of 256 positions. Test physical batches of 64 then 128 on CPU-prepared shards during the bounded L4 pilot. Pick the faster feasible configuration by end-to-end positions/CU; use gradient accumulation to reach 256. If memory is insufficient, halve the physical batch and increase accumulation. Keep the total effective batch and sampler stream fixed across the paired arms. A partial final batch uses its actual valid-label counts.

#### Compute the supervised objectives

| Objective | Proposed definition | Check before scaling |
|---|---|---|
| Human move | For each nonterminal board take the negative log probability of the exact recorded UCI move after legal-only log-softmax. Average per decision. Use temperature one and no label smoothing for the control. | Uniform logits yield ln(number of legal moves). All four promotions remain distinguishable. |
| Duration conditional on the move | For whole-second clock labels use inclusive bins 0, 1, 2–3, 4–7, 8–15, 16–31, 32–63, 64–127 and 128+ seconds. Fit cross-entropy over valid observed durations only. Store each bin’s train-only median seconds for decoding; for an empty bin use its lower edge. When reporting pre-move timing, sum conditional bin probabilities weighted by each legal move probability and report the median of the resulting distribution. | Report conditional and pre-move MAE separately plus predicted and observed long-pause rates by speed and clock. Invalid negative or uncertain durations stay missing. Timing remains measurable at the source clock resolution. |
| Joint population update | Start with move NLL + 0.10 × timing cross-entropy. Sum each loss over its valid rows across the entire effective batch and divide by that task’s total count. An effective batch with zero timing labels contributes only move loss. | Log both unweighted objectives, count of timed rows, gradient norm and each speed’s result. Check parity of accumulated and full-batch gradients on a fixed fixture. |
| Personalization | Use an additive profile logit with an exact zero-vector neutral mode. Proposed fit for the shared descriptor: on eligible non-evaluation training identities use a learned vector and replace it by zero for half of their training examples, using the recorded RNG. Use zero on remaining identities. Include the profile-adjusted logits in the ordinary move NLL. | Reserve professional identities before fitting. Neutral-mode predictions are the primary population predictions. Count training-only identity tables in training memory and report precisely which vectors are shipped. |

At play time sample a legal move first, then a duration conditional on that move. Any safety margin to avoid flagging and any within-bin jitter belong to the recorded live policy. A 10–15 second target must never be injected into the inputs as if the player's eventual think time were already known. Use one deterministic argmax and tie rule per position for top-1 evaluation. A sampled bot move is a different statistic.

#### Update weights and handle interruptions

| Setting | Proposed starting value and operating rule |
|---|---|
| Initialization | Initialize linear weights with Xavier uniform, biases zero, embedding weights with normal standard deviation 0.02 and layer-norm scales to one. Zero-initialize the final correction projection so enabling a fresh reconsideration head reproduces intuition exactly. |
| Optimizer | AdamW, peak learning rate 3e-4, betas 0.9 and 0.98, epsilon 1e-8, decoupled weight decay 0.01 on linear matrices only. Clip global gradient norm to 1.0 after accumulation. Start with dropout zero. Record the software revision and effective settings. |
| Schedule | Before either arm runs, forecast a common total horizon H in optimizer updates for a pilot arm plus its possible continuation. Warm from 0 to the peak over the first max(1, floor(0.05H)) updates, then cosine decay to 10% of peak by H. Both arms stop at the same affordable pilot update. Resume the selected arm with its optimizer and scheduler intact. A budget stop can end training early. |
| Numeric precision | Profile BF16 matrix operations on the L4 against an FP32 reference fixture. Use FP32 for log-softmax reductions, losses, optimizer state and metrics. Record precision by operation. Keep exact integer and Boolean rules-engine data. Reject nonfinite loss or gradients before an update. |
| Budget and evaluation | Reserve validation, save and disconnect time using measured rates. Set a common pilot horizon from the slower arm. Within the 24 CU, cap the proposed two-arm pilot at 3 CU each including validation. Allocate at most the remaining 18 CU if both arms consume their caps. Predeclare checkpoints at the pilot boundary and at thirds of the affordable continuation horizon. Check the same validation IDs at each boundary. Log the primary metric and speed-specific NLL. Use the frozen checkpoint-selection and early-stop rule for every run. |
| Resume | Save model, optimizer moments, scheduler and optimizer step, RNGs, shuffled shard order, sampler cursor, normalization stats, duration-bin representatives and cumulative spend every 15 minutes and at phase boundaries. Save at an effective-batch boundary or capture the entire partial update. Publish a checkpoint only after its checksum verifies. On restart reproduce the next batch IDs and learning rate. Account for any repeated work. |

**First-hour failure checks** apply from the CPU fixture onward. Overfit 32 distinct training positions with non-conflicting labels and confirm that move loss falls and legal target ranks improve. Test that one optimizer step changes the expected tensors, and run evaluation twice on identical inputs. For nonfinite loss, inspect mask, legal target index, clock scales and mixed-precision reductions on the offending batch in FP32. For an idle GPU, time reading, decompression, legal feature assembly, transfer and the training step separately. Repair or shorten the run within its phase cap. Increasing model size or requesting more CU does not diagnose either fault.

#### Spend the 4 CU on one question

Proposed maximum split: **1 CU** to create explicit-reply targets and verify the reference, **2 CU** to fit the reply approximation and the matched correction heads, **1 CU** for paired validation, trigger tests and measurement. These are parts of the existing 4 CU. Use CPU or cached features where cheaper and keep unused CU. Size each train and validation sample by game hash from measured costs before comparing outcomes. Cache parent features, candidate IDs, legal child lists, teacher logits, source identity and settings. A changed root checkpoint invalidates its feature and teacher caches.

Use the selected population checkpoint for all arms; freeze the trunk. Fit small heads on separate training-only partitions by game for fitting and trigger tuning. For each newly initialized head start with AdamW at 1e-3, batch 256 effective, no trunk updates, up to three passes over the cached fitting rows. Select by the corresponding loss on the training-only tuning partition. With a fixed candidate and reply set, verify that the zero-initialized residual gives identical initial move probabilities. Train the endpoint-only and explicit-reply corrections first. If explicit replies cannot beat the endpoint-only control on the registered tuning check, preserve a small held-out validation comparison and stop. Otherwise fit the cheap reply predictor and its correction. The exact tensors, teacher loss, missing counterfactual labels and rejection criteria are specified in the architecture. [Moonshot experiment](../ARCHITECTURE.md#predicting-replies-from-the-encoded-board)

Define mean live forward cost for a trigger as root policy cost plus the routed fraction times the measured extra candidate cost conditional on routing. Include rule generation and transfers in wall time. The FLOP break-even for the experiment itself is the added teacher and fitting cost divided by the per-decision FLOPs saved over explicit replies, when savings are positive. Report that many future decisions as a forecast. Use project-only totals when comparing this run’s expenditure.

For a cheap initial trigger, propose evaluating the top-two probability gap at the training-only 10th, 25th and 50th percentiles. An eligible position with a smaller gap gets reconsidered. Use at least two legal moves and deterministic tie handling. Choose the lowest-cost threshold that meets the registered quality rule on the tuning partition. Compare that fixed threshold against always and never reconsidering on the untouched validation panel. Store executed board count per live move, percent routed and distribution of latency, including the 95th percentile. Charge cache creation as training/experiment cost. Report full uncached live inference cost separately.

#### Fit professional style without buying another training run

Freeze the population model and style descriptor. Cache each support position’s neutral logits and descriptors once. On each confirmed support size, propose fitting only a fresh zero-initialized 32-dimensional vector for the named player, using Adam at 0.01 for up to 100 steps on the support-set mean move NLL plus 0.001 times the squared vector norm. Choose the fitting rule on development identities first and apply it unchanged to the roster. Fit different support sizes independently using chronological prefixes. Query games are later than all supports. Compare the same query moves with the correct, neutral and matched-peer profiles. Budget profiles and lower-band checks together within 2 CU. Record absent peers and unverifiable identities as insufficient evidence.

#### Boundaries SOL should enforce

| Do | Avoid | How to detect a failure |
|---|---|---|
| Keep validation and final predictions outside every training cache, including teacher labels. | Distilling Allie’s benchmark outputs, selecting a checkpoint on final games, or showing the network the actual future reply. | Join cache IDs and source game fingerprints against reserved manifests. Perturb future moves and confirm unchanged model inputs. |
| Compare under the same cohort, offered inputs, model settings within each ablation and matched examples. Document native input differences between released competitors. | Claiming an architectural gain from extra data, more optimizer updates, a larger profile roster or unseen extra teacher compute. | Publish parameters, active calls, train positions, training FLOPs and CU per arm. |
| Stream or precompute deterministic chess features on CPU, batch transfers and cache frozen outputs. | Re-encoding every position per profile or head, generating a full reply tree, or paying for an idle L4 during PGN preparation. | Time the full path, count encoder calls and compare total project work before adopting an optimization. |
| Evaluate openings, obvious choices, scarce high-rating cells and clock pressure individually. | Treating repeated opening moves as independent evidence of deeper reasoning or a few elite accounts as a population result. | Publish unique games, movers, seen-board rates, paired intervals and newly corrected versus spoiled moves. |
| Reproduce speed-specific strength and cost outcomes from sealed artifacts. | Adding more experts, auxiliary heads, external engine labels or a wider trunk to rescue a failed pilot without isolating the cause. | Freeze one experimental variable per comparison, retain the failed result and record what evidence would justify the next run. |

**What “100×” would mean.** Report the competitor’s total deployed parameters divided by MIRA’s complete deployed count at a stated quality threshold. Report active parameters and GFLOPs per decision separately. For example, matching a 500M model with 5M weights would establish a 100× size reduction on that benchmark. A 100× reduction versus a 5M peer would require at most 50,000 weights at matched quality. Publish paired top-1/NLL differences and confidence intervals first. A parameter ratio alone cannot establish matched quality or an equivalent reduction in total computation.

## 3. Alternatives

After reporting the approved cheap reply comparison, use its measured gain, cost and cache coverage to decide whether a follow-up is worth proposing. The architecture document specifies three alternatives, their controls and their failure criteria. They have no separate training allocation. Keep the original comparison intact for attribution. [Follow-up hypotheses for SOL](../ARCHITECTURE.md#follow-up-hypotheses-for-sol)

- **ALT-501**: If the owner selects the cheaper control after an inconclusive architecture experiment, preserve that result and its interval. Continue only work covered by the remaining allocation.

### Optional moonshot prototypes

**Local screening before the main run.** The owner authorized short tests on the local GPU. A fixed-habit scorer can run as soon as earlier games are available. A test of recent move patterns can screen whether game history carries a signal. Testing persistent plan states against compact MIRA needs a trained reference and complete game prefixes. For each local comparison fix the input sample, chronological game split, control, diagnostic, primary measure and run limit before examining outcomes. Keep every result, including failures. Record input hashes, architecture and run settings, preparation time, compute estimates and hardware. Verify that any cached data remaining for later training follow the eventual frozen split. If an exploratory sample overlaps an intended evaluation set, exclude its games from that evaluation.

**Promotion into training.** Treat screening games as development data. Replicate a promising comparison on independent earlier games and compare to the trained compact reference at matched work. Use the registered validation panel to select the release. A frozen-feature screen can miss gains that require training the entire model together; record such results as unresolved when the proxy lacks that capability. Estimate full cost including data preparation and reconstructing an uncached game. Record the selected comparison, decision rule and cost ceiling in `experiments/registry.md` before fitting the paid comparison. TASK-504 retains the existing architecture allocation. A paid change to that priority needs an agreed reallocation inside the 40 planned CU. Phase 6 can proceed directly from TASK-506.

| Candidate | Smallest useful build for SOL | Comparison and decision |
|---|---|---|
| Chess habits | On local CPU, replay a bounded training sample. Cache one legal-move mask per fixed program, starting with recaptures and moves that create a king escape square. Fit context-dependent votes with a positive fallback for every legal move. | Compare against a flat scorer given the same context and composed masks. Stop if the programs seldom distinguish the played move or the flat scorer matches them. |
| Plan memory | From contiguous training games, cache square features in move order. Fit an eight-state filter per side sharing model weights across players. Score each target before updating its player's state. | Compare persistent states with freshly drawn states and a similar-sized ordinary memory. Reset the state partway through later validation games. Advance only if persistence improves predictions, especially on unfamiliar middlegames, at affordable prefix-replay cost. |
| Imagine consequences | Label changes to the mover king's escape-square count immediately after the played move and after the observed reply. Fit a small transition table on supported training examples. Use a shared fallback for unsupported candidates and record their frequency. | Compare immediate effects alone with predicted later effects on the same legal moves. Shuffle later labels within comparable states. Stop if coverage is thin or the real sequence predicts no better than the controls. |
| Selective scout | Build a lightweight scorer over all legal moves. Give its correction head local piece features and a fixed number of piece relationships selected by the scout. Keep full-board embeddings out of that head. | Compare learned, fixed and shuffled relationships, then a dense scorer at comparable total computation. Stop if shuffling preserves the gain or the dense scorer ties. Report decisions under clock pressure separately. |
| Chess questions | Cache which legal moves break a pin or contest an open file. For each question use only its matching facts to score the legal moves, then mix the distributions. | Compare with an equally sized flat scorer using every fact. Swap the question answers and check for a corresponding change on relevant moves. Retain only if the real questions improve whole-panel prediction. |
| Opponent-plan editing | First test whether an opponent's actual move history adds information over shuffled histories matched on rating, speed and game stage. Only if it does, fit motif probabilities and compare candidate scores before and after removing one relevant motif. | Compare with an ordinary scorer that reads identical motif probabilities and with removal of an unrelated, similarly probable motif. Stop if either control explains the gain. |

Fit on training games and use only pre-move information at prediction time. Compare models on identical validation decisions. Record net correct guesses per 1,000, probability assigned to the played move, paired uncertainty, full deployed parameters, training and inference FLOPs, single-move latency, elapsed time and actual CU in the existing selection report and ledger. Keep an inconclusive result visible. Only a selected, frozen model reaches final scoring. [Architecture summary](../ARCHITECTURE.md#six-moonshot-architectures) · [Moonshot research review](design-moonshot-architectures-8.md)

## 4. Dependencies

- **DEP-501**: Phase 2 competitor targets, phase 3 restricted splits and profile provenance, phase 4 working control and measured throughput.

## 5. Files

- **FILE-501**: `experiments/registry.md`, `reports/model-selection.md`, `experiments/freeze-manifest.json` and the shared compute ledger. Store weights externally by checksum.

## 6. Testing

- **TEST-501**: Verify the mixture arms have identical update counts and matched speed counts. Compare the cached and live selective policy on a fixed prefix including a deviation from a previously considered line.
- **TEST-502**: Every support game precedes its query games. A zero profile reproduces the neutral policy. After reload, legal probabilities, timing forecasts and trigger decisions reproduce the freeze fixture.

## 7. Risks & Assumptions

- **RISK-501**: PGNs label replies to actual moves only. Counterfactual opponent replies are predictions. Assess their effect through held-out human-move prediction and uncertainty, including failures.

## 8. Related Specifications / Further Reading

[Roadmap](../ROADMAP.md) · [Research protocol](design-human-chess-1.md) · [Architecture](../ARCHITECTURE.md)
