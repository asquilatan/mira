---
goal: Benchmark and design a compact human chess policy
version: 1.8
last_updated: 2026-12-01
date_created: 2026-11-30
owner: Astra (design), SOL (implementation)
status: Planned
tags: [chess, evaluation, architecture]
---

# Introduction

For project sequencing, follow the [roadmap](../ROADMAP.md). The [architecture](../ARCHITECTURE.md) describes the proposed model and the [phase 1 implementation plan](feature-human-chess-benchmark-1.md) defines the first SOL deliverable. The phases below group the original research proposals by topic.

![Status Planned](https://img.shields.io/badge/status-Planned-blue)

The first deliverable for SOL is a reproducible scorecard for predicting a human's next move. The principal comparison is rated Lichess blitz, rapid and classical from 2000 through 3000. Professional style asks a second question about the very same position. Does knowing *which player* is to move improve the probabilities after accounting for rating, clock and opening? The secondary population task extends the scorecard below 2000.

The owner confirmed all three time controls and that MIRA chooses a think duration for its own move based on the position and clock. Ten to fifteen seconds illustrates a difficult decision. Live release timing, the depth and frequency of reply calculation, numerical protocol choices, model size below the ceiling, training mixtures and cross-control weighting remain open. The first CPU inventory can report raw coverage for every control before applying proposed analysis filters.

## 1. Requirements & Constraints

- **REQ-001**: Define a prediction as a probability for every legal move at the decision point. Score the recorded human move, including promotion choice. The proposed fixed-compute reference is the native single-pass policy at temperature one. Live play should reflect the human time available and the time spent deciding. A proposed implementation chooses a think duration, conditions the move on that duration and schedules its release against the live clock. In ordinary held-out move prediction, use only pre-move information and average over possible durations if needed. Use observed target-move duration as a training label or evaluation slice. Offline scoring can evaluate timings without waiting in real time.
- **REQ-002**: Use pregame ratings for both players. The mover alone determines eligibility. Start with standard rated human blitz, rapid and classical games from the normal starting position. Exclude known bots, missing ratings, malformed games and variants. Record exclusion counts, unverified bot status and provisional ratings where identifiable.
- **REQ-003**: Use five primary rating bands starting at 2000, 2200, 2400, 2600 and 2800. Each ends just before the next and the last includes 3000. Secondary bands are below 1000, 1000–1399, 1400–1699 and 1700–1999. Report each band's actual lower and upper observed rating, games, positions and unique movers. Report each rating band separately within blitz, rapid and classical, using each pool’s own ratings. Identify any over-the-board data separately.
- **CON-001**: The deployed system, including frozen weights, heads and the complete roster of learned player vectors, must fit 5,000,000 distinct parameters. Use a single L4, with 40 CU for planned work and at most 10 further CU for recovery or completing the frozen evaluation. Lifetime project cap is 50 CU, including baseline scoring, pilot runs, failed attempts and runtime overhead. Any unused allocation stays available for other projects.

## 2. Implementation Steps

### Phase 1 — Build and freeze the benchmark on CPU

For the timing task, inventory consecutive clock annotations and increment coverage. Where the clock convention is known, derive observed move durations from the mover’s own consecutive readings, accounting for increment and clock resolution. Mark unavailable or ambiguous durations as missing. A low-cost timing baseline is the median duration within each training time control and pre-move clock band. Compare a learned timing predictor to this baseline on held-out moves, including its error and the frequency of long pauses. The measured duration is available only after the decision.

The owner confirmed that anticipating a reply may change the move probabilities and that live play should sample from the final legal distribution. A cheap proposed implementation uses one shared rating- and clock-conditioned policy. It first scores all legal moves. On selected positions, apply each of two candidate moves to a copy of the board and reuse the policy to predict a likely reply from the opponent’s perspective. For each candidate, encode the predicted reply or a terminal flag and learn a small correction to its initial logit using the human’s actual move as target. Renormalize across all legal moves. Unexamined moves keep their original logits. Hypothetical branches receive only clock information available or estimated at the root. Use held-out predicted replies during evaluation. Actual continuations are labels only, and games supply no observed counterfactual replies for unplayed candidates.

Compare the initial and revised distributions on identical validation positions with top-1, NLL, calibration and mean GFLOPs per decision, including positions where the initial policy suffices. Measure results by speed, pre-move clock and opening familiarity. A policy for sampling moves, a head for predicting duration and an optional outcome head can share an encoder. Learned routing among alternative parameter sets would be a separate mixture-of-experts experiment. Rollout depth, candidate count, selection rule and architecture remain proposals. Fit this comparison within the existing pilot allocation by prioritizing it against other proposed head comparisons before training.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-001 | Inventory the supplied PGNs in `reports/data-inventory.md`. Record dates, checksums, speed classification, clock and title coverage, games per rating band and availability of verified professional identities. First deliverable, on local CPU: one row per month, time control and mover-rating band with games, eligible decisions, distinct movers, top-five mover share and pre-move clock coverage. Count lower-rated decisions available for a training control separately. Use this table to choose validation and test windows before GPU work. | Open | — |
| TASK-002 | In `benchmark/manifest`, assign whole games chronologically. Use the latest complete eligible month for test, the preceding month for validation and earlier months for training. For a clean external comparison, choose a test month after every pinned baseline's last known training month. Audit known evaluation months too. If dates or coverage prevent a clean test, label the comparison provisional. Deduplicate by site game ID and exact duplicate game records before splitting. Record seen-position and unseen-mover slices. | Open | — |
| TASK-003 | After TASK-002, retain opening positions and enumerate decisions with at least two legal moves. Choose one per evaluation game by lowest SHA-256 of game ID, ply and fixed seed 17. Within each time-control and rating cell retain up to 5,000 games by hashed ID. Freeze IDs before inference. Include clock completeness in the manifest and use a common complete-clock subset for the headline native-input comparison. Report its coverage. Preserve ply and training-corpus board frequency so opening familiarity can be evaluated within each speed. Confirm the opening cutoff in plies and headline inclusion before freezing the panel. Report forced choices separately. | Open | — |
| TASK-004 | In `benchmark/protocol.md`, freeze a pilot-sized common panel if projected baseline cost exceeds its allocation. Subsample each time-control and rating cell in manifest hash order by the same fraction. Keep sample sizes independent of model scores. Within each time control, predeclare the eligible primary bands using at least 500 games and 50 movers per band as a coverage screen. Publish sparse bands descriptively. A headline must explicitly name the covered range. Reserve any claim spanning the full range for a given time control until all five of its bands qualify. | Open | — |

### Phase 2 — Score the released policies before training

The owner approved selective reconsideration. Examples for the initial policy include a familiar opening sequence, a clear move and continuing a mating line MIRA already considered on a previous turn. Opening familiarity depends on the position and line. The example does not establish a fixed number of opening moves or authorize premoving. For a previously considered continuation, check that actual play followed the expected line and that the next move is legal in the current state. A likely reply supplies evidence about human play; establishing forced mate requires accounting for every legal defense.

On a shared validation sample, compare always using intuition, always reconsidering and selectively reconsidering. Reuse the same initial and revised predictions across all three. Report the fraction of moves reconsidered, human move probability, top-1 agreement, timing error and estimated compute per live decision. For prior-line reuse, replay game prefixes chronologically so the test sees only lines MIRA actually considered earlier. Select the trigger on validation. Confidence, opening familiarity and clock pressure are candidate signals.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-005 | Pin revisions and hashes in `benchmark/baselines.md` for Maia-3 5M and 79M, Allie 2.1 and MARVIN's published strongest checkpoint, `marvin_23m_cond_1700k`. Use each release's native inputs and legal policy interface. Preserve Allie's game prefix and pre-decision clocks, MARVIN's prior tempo and Maia's rating interface. Record any rating clipping or extrapolation and preprocessing defaults. The MARVIN paper checkpoint makes this comparison reproducible across engine releases. | Open | — |
| TASK-006 | Verify each adapter on common hand-reviewed positions and against its official inference path. Cache legal UCI probabilities per manifest ID with checkpoint and settings. Use full routing for Allie. Profile its official CPU int8 backend where memory permits, otherwise batch conservatively on L4. Record precision. Add a uniform legal policy and a training-only opening-frequency lookup with uniform fallback as inexpensive controls. | Open | — |
| TASK-007 | Publish `reports/benchmark.md` with top-1, top-3, mean negative natural log probability of the played move (NLL), and calibration by confidence decile. Normalize across legal moves. Resolve exact ties lexicographically by UCI. Report zero-probability human targets explicitly as infinite loss. Treat missing or invalid predictions as adapter failures and resolve them before comparative claims. Break out time pressure (mover below 30 seconds), legal-move count, ply and positions unseen in training. | Open | — |

Propose the equal-weight mean of eligible high-rating band top-1 scores within each time control. Confirm any cross-control headline and its weighting with the owner before model selection. Publish the move-weighted mean alongside it. Report paired differences on identical positions, with 10,000 bootstrap draws resampling games within time-control and rating cells and recomputing the full statistic. Also resample by mover as a sensitivity analysis because strong players recur. The preregistered Allie comparison is the primary claim. A win requires the lower 95% bound for MIRA minus Allie top-1 to exceed zero. “Close” means that bound exceeds −1 percentage point. Report the NLL difference with its interval beside either claim. Wide intervals are inconclusive. Report Maia and MARVIN differences individually. A claim of beating all named baselines requires a positive lower bound against each on the same panel. Compare rating trends again within ply, time-pressure and legal-move-count strata before interpreting predictability.

### Phase 3 — Test one architectural hypothesis at a time

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-008 | In `experiments/registry.md`, start with 6 global attention blocks, width 128, 4 heads and feed-forward width 256. Use 64 square tokens, learned relative offsets and a source–destination dot-product head with promotion offsets. Project each square once and gather legal pairs for scoring. Encode piece, side, castling, en passant, both ratings, time control and both prior clocks, with explicit missing values. Optimize human-move NLL over legal moves. Count the full model including player profiles. | Open | — |
| TASK-009 | Test a shared candidate-move scorer on the same encoder. For each legal move gather the source and destination embeddings plus the embeddings of pieces whose attacks on the destination would appear or disappear after the move. Sum newly attacking and newly defending pieces separately, and do the same for removed attackers and defenders. Use mover-relative colors. Concatenate those four summaries with both endpoints and promotion type. One shared MLP gives a residual logit for each move. Compute attack sets deterministically on CPU, using captures, castling and en passant occupancy changes. This requires no opponent reply generation. | Open | — |
| TASK-010 | Use the checkpoint selected in the training-mixture pilot below. Keep its encoder fixed for the head comparison. On a small fixed training shard cache its frozen encoder outputs. Compare an endpoint-only head with the changed-attack head using identical positions, seed and updates. Time feature preparation, estimate per-move FLOPs and measure validation NLL and macro top-1 for each. Retain the cheaper head unless the alternative improves NLL with a paired 95% validation interval below zero and matches or improves macro top-1. Resume the winning checkpoint for joint training only while validation improves within the main allocation. Label frozen-trunk evidence separately from end-to-end evidence. | Open | — |

For the six-block control, the attention projections and feed-forward matrices use 786,432 weights. With 64 tokens, those matrices plus attention score and value products cost about 0.113 GFLOP per forward position (two FLOPs per multiply-add). This architectural estimate excludes embeddings, policy heads, player profiles and non-matrix operations. SOL should profile a representative full forward and training step, identify uncounted operations, and report estimated GFLOPs per decision and cumulative training FLOPs across all trials, including discarded heads. Record batch-one latency, peak memory, CPU feature-preparation time, positions per CU and the profiler's counting convention. Reuse feature caches keyed by data and frozen-checkpoint hashes.

**First training experiment.** Use at most the first 6 CU of the existing 24-CU population training allocation, capped at 3 CU per arm including validation. Use pilot throughput to predeclare the same affordable number of decisions and updates for both arms. Start identical copies of the rating-conditioned control from the same random initialization. Arm A samples only movers rated 2000–3000. Arm B replaces every fifth high-rated training example with one from below 2000. Keep the other four examples identical. Balance high-rated examples across populated target bands in both arms and use the secondary bands equally for replacements. Match dates, the number of examples from each time control in both arms, clocks, optimizer, batch size and learning-rate schedule. Log unique games, movers, repeated decisions and actual FLOPs. This tests the value of replacing 20% of target examples under a fixed training budget.

Select on the same chronological high-rating validation panel using the owner-confirmed selection metric and publish equal-band top-1 for each time control. Report paired game-bootstrap intervals for the difference, high-band NLL and the result in every band. Advance an arm as the pilot winner only if its top-1 difference interval excludes zero in its favor. If inconclusive, continue the 80/20 checkpoint as a predeclared default for secondary-rating coverage and label the mixture question unresolved. If no primary band meets the coverage screen, report the feasibility issue before paid training. Resume one checkpoint from this experiment for architecture work. Later validation checks can show whether its early gains persist, but the pilot supports conclusions only at its measured scale.

Use a single rating-conditioned population policy and a zero style vector by default. Keep clocks identical across architecture pilots. Reuse the frozen backbone outputs to fit and evaluate professional profiles when only the head depends on the player vector.

### Phase 4 — Measure individual style and lower-rating behavior

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-011 | Create `benchmark/style-roster.md` from verified public account-to-player mappings, or attributed tournament PGNs with event, date and rating source. Titles alone establish neither identity nor professional status. Distinguish source and speed for all three controls, including online and over-the-board classical. Choose players by data coverage before seeing scores. Hold their games out of population training, including appearances as opponents. Assign whole games globally by time so shared games cannot cross support and test. | Open | — |
| TASK-012 | For each qualifying professional, fit only a 32-dimensional player vector on their earlier moves with the trunk frozen. Train its shared projection into the policy head beforehand on other train-only identities, including a zero-vector mode. Compare 10, 50 and 200 earlier games where available on the same later test games. Use one decision per game, per-player NLL and top-1, and an equal-player average. Require at least 50 later games for an individual headline. Publish counts and uncertainty. | Open | — |
| TASK-013 | On each held-out decision compare the correct profile, zero profile and profiles of other players within 100 rating points from the same pool. Hold board, rating and clock fixed. Repeat after ply 20 on board positions absent from support games and base training. A style claim requires lower NLL for the correct profile against both controls on this slice, with paired intervals below zero. Report cases lacking a matched peer as insufficient evidence. If verified professional games are absent, exercise the protocol on labeled pseudonymous accounts and label professional evaluation pending. | Open | — |
| TASK-014 | For each lower band, compare the released baselines and MIRA on identical games. In addition to top-1, test whether predicted probabilities match observed choices. For captures, checks and quiet moves (neither capture nor check), compare mean assigned probability mass to observed frequency, stratified by clock pressure. Captures and checks may overlap. This detects a model that looks accurate by always choosing the popular move yet samples unlike the players. | Open | — |

### Phase 5 — Enforce the Colab budget and release the scorecard

**Implementation choices for SOL.** Use Python for experiment orchestration where convenient. For the CPU pipeline, time PGN decoding, board replay, legal move generation, attack-set extraction and shard reads separately. If chess processing limits throughput, benchmark an existing compiled Rust or C++ chess library on the same PGN shard. Pass batches across the language boundary and store legal move IDs and changed attack sets once for reuse. Run this preprocessing with the L4 detached. Start the tensor path with library-provided matrix multiplication and attention kernels. Consider custom GPU code only for a measured hotspot, such as a legal-move head that spends most of its time processing padding.

**Measure the payback.** Use the pilot allocation for paired measurements on identical examples. Record cold setup or compilation time, warmed end-to-end time, peak memory, estimated FLOPs and CU. Multiply time or FLOPs saved per batch by the number of batches remaining and subtract the corresponding setup and trial cost, allowing for fresh Colab runtimes. Choose the cheaper path that passes output checks. For ragged legal-move batches, try grouping positions by legal-move count within shuffled training batches and measure the padded rows actually executed. For dense 64-square attention, budget all executed square pairs even when a mask hides some scores.

**Session accounting.** In `reports/compute-ledger.csv`, give each session and model separate rows for training, validation, benchmark inference and profiling. Multiply representative per-step FLOPs by the actual step count for each shape and execution path. Include forward, backward and optimizer work where applicable, prefix processing for history-based baselines, repeated steps after restarts and partial runs. Sum per-session estimates into a project total. Record the estimation method, precision, coverage gaps, CPU seconds, elapsed time and billed CU beside each subtotal. Track integer-only kernels separately and label unknown work explicitly. Compare configurations by cumulative FLOPs to reach the same validation quality. For a throughput-only improvement, retain the original example limit and disconnect sooner.

| Task | Description | Completed | Date |
|---|---|---|---|
| TASK-015 | Prepare and verify shards on local CPU before attaching the L4. Record the account balance, MIRA's cumulative spend and the runtime's displayed CU/hour before starting. During the pilot measure sustained positions/second, actual CU/hour and time to save, resume and disconnect. Forecast a phase's maximum positions from its remaining CU divided by the higher of observed and displayed CU/hour, times 3600 times sustained positions/second. Include staging and shutdown in the time estimate. Recompute at each session and rate change. | Open | — |
| TASK-016 | Track MIRA sessions separately from other projects. Checkpoint model, optimizer, scheduler, RNG and data cursor at least every 15 minutes and at phase ends. Allow for unposted charges and saving and disconnecting before starting each interval. Stop when its conservative forecast would cross a phase or project cap. Divide main training into four equal-CU intervals at most. Keep the best validation NLL checkpoint and stop after two consecutive intervals without a new best or once the prespecified Allie top-1 closeness criterion is met on validation. Freeze the checkpoint before test scoring. | Open | — |

| Purpose | Maximum CU |
|---|---:|
| L4 throughput and resume pilot | 2 |
| External baseline inference and caching | 5 |
| Shared-encoder head comparisons | 4 |
| Main population training, including initial control | 24 |
| Profile fitting and lower-rating diagnostics | 2 |
| Final scoring | 3 |
| Contingency for interruption recovery or completing frozen evaluation | 10 |
| **Lifetime ceiling** | **50** |

The six planned allocations total 40 CU. Hold the remaining 10 CU for an actual recovery or evaluation shortfall and log the reason before use. Start with the CPU inventory, split and protocol, then profile the L4 and freeze the affordable panel using throughput alone. Cache the Maia‑3 5M, Allie and MARVIN predictions first. Include the larger Maia checkpoint if it fits the baseline allocation. Score secondary diagnostics from the same cache. Charge both training-mixture arms together to the first main-training interval, compare heads using the selected checkpoint, and continue from those weights within the remaining allocation. Keep the final labels sealed until selection is complete. If the panel is too small to resolve a one-point difference, report the interval and leave the comparison inconclusive.

## 3. Alternatives

- **ALT-001**: Global square attention lets a piece use information from distant squares it cannot currently reach. Masking the output to legal moves solves legality. Restricting encoder attention to reachable destinations would be a separate architecture experiment.
- **ALT-002**: A convolutional residual trunk with the same legal head is a future alternative if feature preparation dominates runtime. Defer full-game sequence modeling, Allie distillation and tree search until single-pass validation establishes a gap worth their cost.

## 4. Dependencies

- **DEP-001**: User-supplied Lichess games, a deterministic standard-chess rules library, pinned baseline artifacts, persistent checkpoint storage and an L4 session for profiling. The professional track also needs attributed game histories.

## 5. Files

- **FILE-001**: `AGENTS.md` sets ownership and standing constraints. This document is SOL's implementation handoff. Paths named in the tasks are future outputs.

## 6. Testing

- **TEST-001**: Verify all four promotions including capture promotions, both castlings, en passant, pins and check evasion against the legal move generator for both colors. Require one unique probability per legal move, finite nonnegative values and a sum within 0.00001 of one.
- **TEST-002**: Change the target move, its elapsed time and the rest of the game while preserving the prefix. Every model input must remain identical. Reproduce all split IDs from raw checksums and seed, and check zero overlap of game IDs across splits.
- **TEST-003**: Score identical cached policies twice. The paired delta must be zero. On a uniform legal policy with K moves the human-move NLL must equal ln(K). Re-run the manifest and confirm identical per-band denominators for every model.
- **TEST-004**: For the attack-set head, manually verify a discovered rook attack and a defended capture. For profiles, reproduce neutral predictions with the zero vector and verify every support game precedes its query games. Check parameter totals with the full deployed roster.

## 7. Risks & Assumptions

- **RISK-001**: The upper tail may contain many moves from very few people. Allie's card reports only 43 games above 2700 in its test month. Report mover concentration, including the top five movers' share, and the sensitivity of the result to dropping the most frequent mover. [Allie release](https://huggingface.co/yimingzhang/allie-2.1)
- **RISK-002**: Equal deployment size allows different training histories. A victory over a released model supports a performance claim on the specified cohort. Only the matched internal pilots isolate the effect of the new head.
- **ASSUMPTION-001**: The exact rating boundaries, lower bands and one-point closeness margin are proposals for the owner. Dataset coverage, player identities, L4 burn rate and attainable accuracy are unverified.

## 8. Related Specifications / Further Reading

Maia-3 uses global square representations, board-dependent geometric attention bias and a source–destination policy head. The proposal in TASK-009 tests whether explicit changes to attacks and defenses add predictive value at small scale. Originality beyond this comparison would require a broader prior-art review. [Chessformer paper, sections 3 and A.3](https://openreview.net/pdf?id=2ltBRzEHyd) · [Maia-3 5M release](https://huggingface.co/UofTCSSLab/Maia3-5M)

Chessformer §4.1 says its training kept opening moves and its main Allie test set dropped the first ten moves. A separate personalized-chess research notebook explicitly reports the first twelve full moves and distinguishes previously seen and unseen opening boards. These are alternative evaluation conventions. [Chessformer](https://openreview.net/pdf?id=2ltBRzEHyd) · [DoppelMaia opening analysis](https://psyyke.github.io/A.C.A.S/doppelmaia/research.html)

Allie 2.1 reports 9.19B total and 1.23B active parameters. Its July 2026 mixed-rating blitz comparison puts Maia-3 5M at 56.95% and Allie at 60.12%. MARVIN's public research set spans ratings 1200–2500 and its release includes time-conditioned and time-blind models. Rerun both on the project manifest. [Allie 2.1](https://huggingface.co/yimingzhang/allie-2.1) · [MARVIN checkpoints](https://huggingface.co/holymolyyy/temporal-chess-model) · [MARVIN temporal inputs](https://github.com/Prof-it/temporal-chess-model)

Maia-2 supports testing shared training across skill levels. Its comparison with specialized Maia models also changes the architecture, and its rapid evaluation differs from this project's high-rated three-control benchmark. A fixed-model, fixed-budget mixture comparison is the first training experiment here. [Maia-2 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/250190819ff1dda47cd23cecc0c5a69b-Paper-Conference.pdf)

Personalized Maia found an average move-matching gain exceeding four percentage points for individual players with substantial histories. This motivates measuring gain as a function of support-game count. [Learning Models of Individual Behavior in Chess](https://www.cs.utoronto.ca/~ashton/pubs/maia-individual-kdd2022.pdf)

The L4 has 24 GB of GPU memory. Colab capacity and runtime availability vary, so run lengths depend on the measured session. [NVIDIA L4 specifications](https://www.nvidia.com/en-au/data-center/l4/) · [Colab FAQ](https://research.google.com/colaboratory/faq.html)
