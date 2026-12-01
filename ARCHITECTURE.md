# MIRA architecture

MIRA takes a game immediately before a human decision and returns a distribution over legal moves. In live play it samples a move and estimates a human think duration. A quick reply can reflect a familiar opening, an obvious choice or a tactical line the model already anticipated. A difficult choice can lead MIRA to reconsider. Ten to fifteen seconds is an example of human timing. GPU execution time is measured independently.

## A clock-aware MIRA

Consider a classical player choosing between a familiar recapture and a quiet defensive move. With 40 minutes left they might spend half an hour investigating the defense. With eight seconds left and zero increment they might recapture immediately. The board, rating and speed label can be identical. The remaining clock is observable when MIRA has to choose. The time the player will actually spend is an outcome MIRA has to predict.

### The move and timing paths

Blue blocks share weights across ratings and speeds. Amber marks the proposed clock specialists. Green marks the outputs used in live play. The proposed compact control already reads clock context. The specialist experiment adds only the amber path.

```mermaid
flowchart TD
    P["Game prefix before the move"] --> B["64 square embeddings"]
    P --> L["Enumerate all legal moves"]
    C["Ratings, speed, base time, increment, pre-move clocks and validity flags"] --> X["Project game context"]
    B --> E["Shared board encoder"]
    X --> E
    E --> H["Score legal source, destination and promotion"]
    L --> H
    C --> G["Clock gate estimates time pressure"]
    E --> S["Two small heads score each legal move under hurried and ample time"]
    L --> S
    S --> A["Blend the two score adjustments"]
    G --> A
    A --> I["Initial legal move distribution"]
    H --> I
    I --> R{"Reconsider this position?"}
    R -->|Yes| U["Predict likely replies and revise candidate scores"]
    R -->|No| F["Final legal move distribution"]
    U --> F
    F --> M["Sample a legal move"]
    M --> T["Timing head for the chosen move"]
    E --> T
    T --> D["Sample a feasible human think duration"]
    classDef shared fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef specialist fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef output fill:#dcfce7,stroke:#15803d,color:#052e16
    class E,H,T shared
    class G,S,A specialist
    class F,M,D output
```

For the specialist comparison, turn off reply correction in both arms. The full deployment diagram shows where it can run if selected later. The move head combines the ordinary legal scores and the blended adjustments before normalization. During offline timing evaluation, weight the timing distribution for each legal move by its final move probability to obtain the pre-move forecast.

### Inside the shared encoder

Read this diagram from top to bottom. The two bypass arrows carry the input around each transformation so the block learns a correction. The stack dimensions are the smaller proposed control.

```mermaid
flowchart TD
    B["Piece, square coordinates and last-move flags"] --> X["64 square vectors, width 96"]
    C["Projected game context"] --> X
    subgraph block["Encoder block repeated 4 times with distinct weights"]
        direction TB
        V["Block input"] --> N["Layer normalization"]
        N --> A["3 attention heads over all 64 squares with relative square geometry"]
        A --> R["Add"]
        V --> R
        R --> Q["Layer normalization"]
        Q --> J["Feed-forward network: 96 to 192 to 96, with GELU"]
        J --> K["Add"]
        R --> K
    end
    X --> V
    K --> Z["After block 4: final layer normalization"]
    Z --> H["64 contextual square vectors for move and timing heads"]
```

### A controlled test of clock specialists

**First candidate.** Share the entire board encoder. Fit two small residual move heads from its cached endpoint vectors on training games. Blend their scores with a continuous weight on each position. A proposed interpretable gate uses a logistic function of log remaining seconds, log increment and a speed-specific intercept, constrained so that more time on the mover's clock cannot increase the hurried weight with other inputs fixed. Let both heads learn from every speed. A missing mover clock uses the shared policy alone. This models pressure as a continuum and lets two classical positions route differently. A familiar opening can still receive a quick timing prediction with an hour on the clock.

**What earns a specialist.** Freeze one population checkpoint. Compare the two heads against the frozen base and against a single trainable residual head with the same parameter allowance, training rows, board features and clock inputs. Score on identical validation decisions within speed, mover rating and pre-move clock bands. Count net correct moves per 1,000, human-move log loss, uncertainty, games, distinct movers and missing clocks. Check the primary aggregate and single-move cost. If the clock-aware single head ties the specialists, prefer the single head. Count both specialist heads, the gate and every other shipped weight toward the 5M ceiling. This proposal has no additional CU allocation.

**Thirty-minute thinks.** The current timing proposal groups every move of 128 seconds or more into a single category and decodes it using one training median. It cannot separately learn the frequency of a two-minute think and a thirty-minute think from that category. On earlier training games, first count verified long durations and distinct movers by speed and available clock. If supported, split that final category at 5, 15 and 30 minutes. Calibrate the predicted rate of reaching each threshold on held-out eligible decisions, with sample counts and uncertainty. A live duration draw must fit inside the mover's remaining time before the next increment. Timing resolution, sample sufficiency and live release margin remain open.

## From game prefix to move

| Component | Inputs and outputs | Design status |
|---|---|---|
| Position and context | Replay the prefix to recover piece placement, side to move, castling, en passant and legal moves. Include both players’ pregame ratings in this speed pool, time control, increment and available pre-move clocks. Represent missing clocks explicitly. | Required for benchmark compatibility. Baseline adapters translate the same prefix into each model’s native format. |
| Intuition | Encode the 64 squares once. A shared head scores legal source–destination pairs and promotion choices. Normalizing the scores gives the initial probability of each move. | Proposed inexpensive control. A four-block, width-96 encoder and a six-block, width-128 encoder are candidates. Width, depth and training order are open. |
| Reconsideration | When invoked, apply candidate moves to copies of the board. Use the shared policy from the opponent’s perspective to estimate likely replies. Adjust candidate scores, keep other legal moves available and normalize again. | Selective reconsideration is confirmed. Two candidates and one reply per candidate are a proposed first experiment. Handling terminal positions requires no reply prediction. |
| Move and duration | Sample from the final policy. A small timing head could predict a distribution of durations given that move, the board and clocks. Draw a duration for live release within the remaining clock. Score offline forecasts without real-time delays. | Human-paced decisions and probabilistic play are confirmed. Timing-head design and the live release rule are open. |
| Professional profile | Use a neutral profile for population predictions. Fit a compact player vector on earlier attributed games and compare its predictions against neutral and rating-matched peer profiles on later games. | Professional imitation is a target. Vector size and qualifying roster depend on coverage. |

Only information available before the decision enters move prediction. The actual think time, actual opponent reply and eventual game result can supply training labels. For hypothetical continuations, use a predicted reply and pre-decision information. A previously calculated line can be reused only while the played sequence matches it. A plausible continuation alone does not establish forced mate.

## What to measure before adding capacity

### Reference design for SOL

The following dimensions are my recommended starting configuration for phase 4. Select one size before the paired training experiment. The contracts for legality, information available at decision time, probability outputs and total parameter count apply to both sizes.

| Stage | Recommended representation and computation |
|---|---|
| Board input | Use 64 tokens in fixed absolute square order, a1 through h8, and an unchanged absolute UCI move map. Add embeddings for the 13 occupancy states (empty plus 12 colored pieces), file, rank and the previous move's source and destination flags. An absent previous move sets both flags to zero. Use this orientation for Black as well as White. |
| Game context | Build one vector per position from side to move, four castling rights, en passant file or absent, speed pool, base seconds, increment, both ratings and both last known pre-decision clocks. Order player features by mover and opponent. Use log1p for nonnegative time values, training-only means and scales for continuous inputs, and explicit validity bits. Broadcast a two-layer context projection to the 64 tokens. Exact game history stays available to the rules engine for repetition and terminal-state handling. |
| Encoder | Start with four pre-layer-normalized residual blocks, width 96, three heads of width 32, feed-forward width 192, GELU and a final layer norm. Use full square-to-square attention with learned per-head relative file/rank offsets. The alternative is six blocks, width 128, four heads and feed-forward width 256. Profile the actual relative-bias implementation on the L4. |
| Legal policy | The encoder outputs a batch of 64 × D vectors per board. Project each square into a 32-dimensional source and destination vector once. For each legal move, gather the two vectors and take their dot product divided by √32. Add a learned endpoint-dependent bias for promotion choice. Normalize once across all legal moves belonging to the same board. Castling and en passant use the actual legal UCI endpoints. |
| Time head | Concatenate pooled board state, source and destination states, and promotion embedding for the observed move. Use a 64-unit hidden layer to predict duration-bin logits. During training compute this only for the played move. Live sampling needs only the sampled move’s timing head. Pre-move timing evaluation marginalizes over the legal move distribution. |
| Profile | Keep player names out of the board encoder. Proposed style adjustment adds an inner product between a 32-dimensional player vector and a learned 32-dimensional descriptor of each legal move. A zero vector gives exactly the neutral policy. Train the descriptor on earlier, non-evaluation identities. The parameter report must include the shared descriptor, all deployed player vectors and every enabled reply module. |

Use a policy row per board, even when boards have different numbers of legal moves. Pad within small buckets or use segmented reductions. Mask every padded logit before log-softmax. Preserve every legal candidate in the denominator, including underpromotions. Rotations and flips require a verified transformation of pawns, castling, en passant and the full move map. The proposed first run uses the observed board orientation throughout.

### Predicting replies from the encoded board

The owner selected this experiment as the priority for the 4-CU architecture allocation. Candidate count, routing threshold and model dimensions below are proposed settings. The [training recipe](plan/process-training-selection-5.md#training-recipe-for-the-first-run) covers batching, optimizer, teacher cost and the run sequence.

**Hypothesis.** Much of the information needed to anticipate an opponent's reply is already in the initial 64 square vectors. A small move-conditioned update might recover enough of the reply distribution to improve human-move prediction at a fraction of the cost of running the encoder again. Chessformer established square-based move prediction and Allie explored adaptive search. The experiment here is whether a cheap approximation of a second pass retains its *human-prediction gain*. This is a research proposal. [Chessformer](https://openreview.net/pdf?id=2ltBRzEHyd) · [Human-aligned Chess with a Bit of Search](https://arxiv.org/abs/2410.03893)

1. **Build the reference.** Freeze the trained intuition checkpoint. Select its two highest-probability legal candidates per training position, or fewer if necessary. Play each candidate on an independent board copy, switch mover and opponent context, update rights and en passant, and enumerate actual legal replies. For a terminal child record the terminal status. For other children, use the same frozen encoder on the resulting board to produce a reference reply distribution. Keep the child's clock convention identical in every arm. Proposed convention: use the parent clocks, flagged as estimated for the hypothetical child, without using the recorded think time. Apply that convention consistently at training and inference.
2. **Teach one cheap update.** For each candidate, describe its source, destination, captured piece, promotion and rook or en passant displacement. Form a 32-dimensional candidate representation from its endpoint states and these features. For each square, concatenate its fixed parent state, post-move occupancy embedding, changed-square flag, displacement from the candidate destination and the candidate representation. Condition the update on the known child context including switched player roles, child castling and en passant rights, and the registered clock convention. Apply the same small 32-unit MLP at each square to produce residual updates to the existing source and destination projections. Score only rule-legal opponent replies with these updated projections and a promotion term. This replaces an entire candidate-specific encoder pass with a per-square update and a legal reply head. Measure the real cost, including exact child legality. Pinned or distant pieces may change relevance even when their own squares are untouched.
3. **Define the supervision.** Cache teacher logits or probabilities with child legal move IDs, teacher hash and feature revision on a bounded train-only subset. Fit the update to the teacher's full legal reply distribution using mean KL divergence at temperature one. Only a played candidate with a subsequent recorded move supplies a human reply label. Measure the teacher's and student's human-reply NLL on that subset. Teacher responses for unplayed candidates are surrogate labels. Cached phase 2 validation predictions serve evaluation only.
4. **Train the decision correction.** For each candidate, pool the reply descriptors (reply endpoints, promotion and capture indicators) weighted by predicted reply probability. Feed that summary, candidate state and pooled parent state to a shared 32-unit MLP returning one residual candidate logit. Give terminal children a terminal descriptor. Initialize the last projection to zero. Add corrections only to examined initial logits, then normalize across **all** legal initial moves. Train with the human initial move as target, including examples where it fell outside the top two. Fix the root policy and reply predictor for this comparison. If the candidate was the human move, supply only the predicted reply summary to this head.
5. **Find out what actually helped.** On identical validation IDs compare intuition alone, endpoint correction with reply features zeroed, the same correction design with full child-encoder reply features, and with cheap estimated reply features. Train each correction on the same rows and root checkpoint. On a train-only fitting split for the selection rule, try routing only uncertain positions using the gap between the two leading policy probabilities. Evaluate the locked trigger against always revising and never revising. Track the fraction of human moves covered by the top two, teacher/student reply KL, sign of the change in human-move NLL, corrected versus spoiled top-1 decisions, per-speed timing error, batch-one latency and mean FLOPs across all positions. Size the subset from the measured cost **before** generating teacher targets.

**Decision rule proposed for registration.** First establish that explicit replies improve validation human-move NLL over endpoint-only correction. If that comparison fails, stop the compression experiment and keep the inexpensive control. If the signal exists, advance the cheap update only when its paired NLL gain over the endpoint control is supported on the registered panel, its primary top-1 result meets the registered tolerance, and measured live cost improves over explicit replies. Publish the intervals if the 4-CU experiment is underpowered. Budget teacher generation, fitting and evaluation together. Shared weights save parameters while repeated calls still consume FLOPs.

An earlier calculated continuation is a separate optional live optimization. Cache the game and expected prefix with the proposed continuation. After deviation or an incompatible state, invalidate that entry. Neither an opening lookup nor a likely opponent response is a certificate of forced mate. Include any persistent lookup data in the deployment-size and latency report.

Use the same held-out positions to compare the initial policy alone, reconsideration on every decision and selective reconsideration. Report top-1 move agreement, human-move negative log probability, calibration, timing error, fraction reconsidered and mean GFLOPs per decision. Break results down by speed, remaining clock and opening familiarity. Report timing error conditional on the observed move separately from timing forecasts made before the move is known.

At 64 square tokens, the two candidate backbones have estimated forward matrix costs of roughly 0.044 and 0.113 GFLOP respectively, using feed-forward widths 192 and 256 and two FLOPs per multiply-add. Profile the full system including heads, legal-move handling and extra passes. All deployed weights and learned profiles together must fit 5,000,000 parameters.

An outcome head could estimate position favorability. A mixture of experts would introduce routing among distinct parameter sets. Both are optional experiments. The first architecture decision is whether a compact shared policy gains enough human-move accuracy from considering likely replies to justify its extra work. [Research design and experiment budget](plan/design-human-chess-1.md)

## Follow-up hypotheses for SOL

The approved first experiment is [predicting replies from the encoded board](#predicting-replies-from-the-encoded-board). The ideas below are proposals for what to try **after its result**. Each answers a different question and has a cheaper control. They carry no additional CU allocation.

### 1. Teach intuition when a reply should change its mind

**The bet.** Predicting every opponent reply is a harder task than predicting how much those replies should change the human mover's preferences. Imagine two candidate rook moves. One leaves the rook vulnerable to a checking fork. If the explicit-reply model discounts that move, a student could learn the *size and direction of the discount* from the parent board alone. At deployment, that student would require one root encoder pass and a small head, with zero child boards.

**Proposed build.** Freeze the initial policy and the best explicit-reply correction. For a game-disjoint training-only shard, cache the teacher's corrected root probabilities on the complete legal list. The existing cheap endpoint head consumes the parent board and candidate features and emits a residual logit, initialized to zero. Fit it on equal parts human-move NLL and KL from the teacher's final root distribution to the student's final root distribution, with temperature one as a starting proposal. Normalize over every legal root move. Compare with an endpoint head of identical size fitted on the same decisions using human labels alone. This distinguishes learning from the teacher from simply adding a head.

**Cheapest decision.** Reuse the registered candidate sets and teacher cache wherever their split and hashes match. First check on held-out development games whether the explicit teacher improves human-move NLL and changes preferences often enough to study. Then report how much of the teacher's NLL gain the student retains, alongside the raw paired differences, top-1, conditional results on changed positions and actual live encoder calls. Only quote a retained fraction when the teacher gain is clearly positive. A strong student may justify using it as the default policy and reserving explicit reconsideration for cases it still misses. A student that copies the teacher’s errors has failed the human-move test even if its teacher KL is excellent.

### 2. Predict the benefit of thinking again

**The bet.** In an opening, a strong player may choose either of two familiar developing moves. MIRA can have low confidence in its top move even if looking ahead adds nothing. In a different position, MIRA may be confident about a natural recapture until it sees a tactical reply. A small gate can learn which of these situations benefits from a second look. The estimated human think time stays a separate output. Prior work gives useful controls for both confidence-based routing and human-time-adaptive chess search. [When Does Confidence-Based Cascade Deferral Suffice?](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) · [Human-aligned Chess with a Bit of Search](https://arxiv.org/abs/2410.03893)

**Proposed build.** On training games unseen by both correction heads during fitting, collect the cached initial and revised probabilities of the human move. The gate's regression target is log P(revised policy assigns to the human move) minus log P(initial policy assigns to it). Positive values reward useful revisions and negative values teach the gate when reconsideration spoils a prediction. Start with a regularized linear regressor on the initial policy's top-two probability gap, entropy, legal count, mover rating, speed, pre-move clock and increment. Fit on CPU. Every inference feature must be available before paying for a reply pass. Use a separate training-only partition to select the threshold.

**Cheapest decision.** First compute the best retrospective routing gain on cached development predictions at the proposed call rate, using the realized gains only for this diagnostic. It gives an optimistic upper bound on the sample. If even that gain is small, skip fitting. Otherwise compare the learned gate against the probability-gap rule at the same average routed fraction and also report actual FLOPs, latency and per-speed results. Carry it forward only if a locked gate improves the human-move result at comparable measured cost. A label computed from the observed human move is supervision, never an inference feature.

### 3. Remember the player's choices that revealed a plan

**The bet.** A forced recapture tells us little about the player’s intentions. Choosing a rook lift when several natural moves were available might tell us a great deal. Keep a small running vector of how this player's *actual choices differed from MIRA’s expectations* in this game. Later moves could reflect that signal even for a player with no named profile.

**Proposed build.** For each side separately, after a real move is played, subtract the probability-weighted average legal-move descriptor from the descriptor of the observed move. Use the frozen, neutral, board-and-clock policy to supply the probabilities. A forced move then yields exactly zero. As a starting candidate, keep a 32-dimensional exponentially decayed sum, multiplying the prior state by 0.8 per move by that side. Before its next decision, use a small projection of that side's state to add a residual score to each legal move. Initialize both states at zero for every game. Update the state only *after* scoring its corresponding human move. Generated continuations never update the real game's history. This state models within-game intent; the professional profile is learned from earlier games.

**Cheapest decision.** Freeze the base and compare zero memory, a decayed sum of raw played-move descriptors, and the surprise-adjusted memory with matched head capacity. On a training-only subset with chronological prefixes, cache the required base features once. Equalize prefix access in all arms and include cold-prefix reconstruction in the timing and FLOP ledger. Evaluate later, unfamiliar positions and report overall numbers too. Shuffle histories between matched players of similar rating and speed as a diagnostic. If raw history performs equally well, prefer its simpler update. If the correct history performs like shuffled history, the evidence for modeling player intent is weak.

**Suggested order.** If explicit replies help but their live cost is high, try transferring their final decision correction into intuition first. If revised predictions help only on a small subset, use those cached predictions to assess the gate. The within-game memory experiment has a different dependency, since it needs prefix-by-prefix features. Forecast that work before collecting it. Compare one change at a time against the same frozen root policy. None of these proposals establishes novelty or an accuracy gain without measurement.

## Six moonshot architectures

These six proposals change how MIRA chooses a move. The owner supports screening ideas locally before expensive training. An early test can isolate a premise, such as whether a player's recent moves carry predictive information. A comparison against the trained compact model establishes whether the proposed architecture adds value to MIRA. The cheap reply predictor has priority for the existing 4-CU Colab comparison. [Local screening and promotion](plan/process-training-selection-5.md#optional-moonshot-prototypes)

| Idea | How it would choose a move | Where it might help |
|---|---|---|
| **Remember a plan** | Maintain a few possible plans for each player. Update their probabilities after each observed move and mix the moves suggested by those plans on the player's next turn. | A rook lift starts an attack. After a quiet move, MIRA still sees why the player might swing the rook across. |
| **Execute chess habits** | Short programs each select legal moves matching a habit. Weight their votes by the game context. A fallback gives every legal move a chance. | With seconds left, a familiar recapture might be the first move a human would reach for. |
| **Imagine consequences** | Predict whether a change caused by each move will last through the opponent's turn. Score the possible consequences using preferences learned from human games. | A pawn push gains appeal if the king's new escape square is likely to stay open. |
| **Limit what MIRA notices** | A small scout chooses a handful of relationships between pieces. A move scorer sees those clues and local piece information. | A hurried player might spot a loose rook while overlooking a distant defender. |
| **Ask a chess question** | Choose how much weight to give questions like “Can I break the pin?” Each question scores all legal moves using the facts that answer it. | A quiet bishop move looks natural once breaking the pin becomes the focus. |
| **Edit the opponent's plan** | Infer plausible plans from the opponent's earlier moves. For each candidate, compare its score with a relevant plan present and suppressed in the model. | A flank move may make sense if the opponent has spent several turns preparing a pawn break. |

**Chess habits** offer the cheapest first check. **Plan memory** is the strongest research bet if earlier moves help predict later choices beyond the opening. **Imagining consequences** is the biggest gamble because games only show the reply to the move actually played. The [research review](plan/design-moonshot-architectures-8.md) includes the plan-memory diagram, all 18 original pitches and their tradeoffs. The [prototype plans](plan/process-training-selection-5.md#optional-moonshot-prototypes) describe what SOL could build first for each finalist.

## Additional experiments worth earning compute for

The owner-selected reply experiment keeps its 4 CU. These candidates have no assigned training runs. Choose among them after scoring the compact control. Rank by the size of the error each idea could repair, the evidence for its mechanism and the cost of testing it.

| Candidate | What the model would learn | Cheapest informative comparison | When to drop it |
|---|---|---|---|
| Changed lines of attack | A quiet bishop move can uncover a rook's attack on the far side of the board. For each candidate, compute the attacks and defenses that appear or disappear when the move is made. Pool the affected piece types and their cached board vectors into one small score adjustment. This is SOL's strongest new suggestion for a cheap tactical correction. | Freeze the board encoder. Fit equal-sized heads on the same training candidates with before-move relations alone versus before-and-after differences. Score the full validation panel and its quiet discovered-attack slice. Profile branch construction and legal handling on CPU. | The static head ties it, or board updates cost as much as the explicit replies they might replace. Define geometric attacks separately from legal captures and verify castling and en passant by full board recomputation. |
| Predict where a piece is going | A rook lift can start a plan whose purpose becomes apparent two moves later. Give the current encoder a training-only task of forecasting the future location of a tracked friendly piece. At deployment its ordinary move head reads the features that learned to anticipate that plan. | Generate labels by replaying training prefixes forward through the mover's next two turns. Use the piece moved on the target turn as the supervised row, track its identity through promotion or capture, and mask truncated futures. Predict from each source square before the move. Compare against an equally sized training head predicting only the immediate destination, on identical rows. | The auxiliary predicts future squares but fails to improve current human-move prediction. Check quiet middlegame moves, openings and the full panel. Record label-generation and training cost. |
| Let similar moves compete as a family | Two rook recaptures share a destination and a purpose. First assign probability to *recapturing on that square*, then split it between the rooks. For quiet alternatives, grouping by the moving piece may work better. A small context gate blends two exact legal distributions, one grouped by destination and one by source. | Reuse the endpoint representations. Learn each group's score by pooling its members, then normalize within each group. Compare with an equal-sized flat scorer on the same legal lists. Include promotions as distinct members. Count errors where the base chose the right source or destination but the wrong move. | Little recoverable error lies within either grouping, or the grouped head gains only on the easiest moves and fails the aggregate selection rule. |
| Learn which clues players at different ratings notice | In a position reached by both rating groups, one group might often play an immediate recapture and the other an in-between check. Learn a small rating-conditioned adjustment to shared move scores from the difference in observed choices at comparable positions. | On training games only, count recurring positions with matching rights, turn, legal lists, speed and comparable clocks across rating bands. Split counts by game and player to check whether the direction of the difference repeats. Only then fit a low-rank adjustment against the ordinary rating-conditioned head. Evaluate unseen positions and post-opening decisions separately. | Too few independent cross-band positions survive beyond openings, or the gain disappears on new positions. Differences are predictive associations and may also reflect who reached each position. |
| Predict the opponent's threat if the mover wastes a turn | A quiet move like giving the king an escape square makes sense if MIRA can see the back-rank threat it prevents. Add a small head that marks threatened squares on the current board. Let each candidate read the threat features its move changes. | On training positions outside check, use a hypothetical pass with en passant rights cleared, then enumerate immediate legal opponent checks and captures as auxiliary targets. Compare with ordinary attack-map supervision and an equal-sized head. At inference predict the map from the parent board. Test especially quiet moves preventing checks as well as the whole panel. | The predicted map merely restates attacks already encoded, or its apparent benefit requires feeding the historical next reply. A pass is an analytical probe and never enters the played move list. |

**How large could a win be?** Use validation predictions to count the available mistakes before fitting a head. For a ranker allowed only to swap the top two, the absolute top-1 ceiling on improvement is the weighted fraction of positions where the human move ranks second and the ranker is allowed to act. If it acts on 20% of decisions and the human move ranks second on 15% of those, the ceiling is 3 percentage points. Those numbers illustrate the calculation. Real gain subtracts correct first choices that the new head spoils. For full-distribution changes also measure paired human-move log loss. Compare net extra correct moves per 1,000 decisions with the measured gap to Allie on the same IDs. Report intervals, training and inference FLOPs, single-move latency and cumulative CU before allocating further work.
