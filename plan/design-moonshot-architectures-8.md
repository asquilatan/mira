# MIRA moonshot architecture review

Research brief and decision notes for the owner. GPT-6.2 SOL generated candidates in three independent lanes covering board reasoning, learning from games, and human choice. Astra selected and reviewed the proposals. All rankings concern experiments worth doing. The table contains no measured MIRA gains.

## The bar for a moonshot

The goal is to beat Allie 2.1 on the same human decisions with at most 5,000,000 deployed learned parameters. A proposal earns attention if it changes what MIRA has to learn, gives an example where the compact control could fail, and predicts a measurable pattern of successes *and failures*. A small first test can probe an ambitious mechanism. An experiment that needs exhaustive search just to discover whether the idea works is a poor fit for this project.

Use three questions to judge a pitch. How many actual errors could it repair? Can we distinguish its mechanism from adding ordinary capacity? Could the resulting predictor run cheaply for a person making one move? Reuse training-only caches where available. Size experiments from measured costs, including the cost of creating those caches. The owner-selected reply experiment has priority within its existing 4 CU. None of the candidates here has a CU award.

## Six bets after the second round

Three agents each submitted four initial pitches and two more after a challenge to rethink the architecture. The six below are ranked by my willingness to pursue their next informative test. That ranking can change once we can count the control's errors.

| Rank | What MIRA would compute | My verdict |
|---|---|---|
| 1 | A persistent vocabulary of plans | Strongest research bet. The same board can warrant different predictions given the path into it. It also offers the clearest chance to show that *remembering something specific* helped. |
| 2 | An executable mixture of chess habits | Best cheap falsifier and largest departure from the current Transformer. Deterministic rules handle composition while a tiny learned policy decides which habit fits this human context. |
| 3 | A world model that forgets the board | Highest upside and highest risk. Replacing whole opponent moves with consequences could make anticipation inexpensive. Consequences of moves people rarely choose are hard to learn reliably. |
| 4 | A scout that can transmit only a handful of relations | Strong fit for rating and clock hypotheses. Its credibility depends on making the information restriction real. |
| 5 | A policy that has to pick a chess question | Easy to inspect. A win over a flat model using the same chess facts would be much more interesting than a win over a model deprived of those facts. |
| 6 | Edit an imagined opponent plan | Most speculative. I would shelve it until a simpler opponent-history model shows there is something worth editing. |

### 1. Learn a tiny language of plans

A rook lift, a quiet king move, then a switch to the h-file can belong to one attack. Let a hidden token persist across the mover's turns. Each token gives a different distribution over legal moves. After each observed move, update the token probabilities. Before the next move, mix those distributions. Start with eight tokens. Later moves in *training* games can teach the token model which choices tend to go together. At evaluation the filter sees the actual prefix only.

The existing history proposal remembers how surprising a player's moves were. The stronger claim here is that a few reusable, persistent states carry that information across an intervening quiet move. Fit three heads to identical cached chronological prefixes: persistent tokens, tokens redrawn each turn, and an ordinary recurrent memory of similar size. Reset the tokens midway through a held-out prefix. If resets leave predictions just as good, or ordinary memory ties, shelve the language. Use unfamiliar middlegames and report the whole primary panel. Eight token probabilities per player are cheap to retain live. Rebuilding an uncached prefix may require many encoder calls. Charge them. Token labels are interchangeable, so a predictive token earns no automatic name like “kingside attack.”

```mermaid
flowchart TD
    P["Earlier observed moves"] --> F["Update plan probabilities for each player"]
    B["Current board, rating and clocks"] --> E["Encode the current board once"]
    E --> H["Score every legal move under each plan"]
    F --> W["Current mover's plan weights"]
    W --> M["Mix the legal move distributions"]
    H --> M
    M --> O["Forecast this move"]
    O --> A["After the move is observed, update the plan filter for next time"]
```

### 2. Execute a chess habit

Imagine two short programs that both find a move after a queen invasion. One says “recapture if a legal recapture is available.” Another says “find a legal move that gives my king an escape square.” Programs combine simple predicates to return *sets* of legal moves. A context model chooses how much probability to give each program. Spread its mass over matching moves, send empty matches to a shared fallback, and give the fallback a positive weight so every legal move stays playable. Different programs can vote for the same move.

This can operate with bitboards and a small context model. Unlike the existing attack-feature head, the composition itself selects moves. First cache masks from a small fixed grammar on training games. Compare the program mixture with a flat scorer given the same primitive predicates and a scorer allowed to use the exact same composed masks. Match context, parameters and game IDs. If the richer flat control ties, we have evidence for the predicates and little reason to invest in a learned interpreter. Record the fraction of decisions where the programs even distinguish the human move, CPU time for child legality, grammar size, number of active predicates and batch-one latency. I would run this diagnostic before attempting any program discovery.

### 3. Imagine consequences in a world with no square coordinates

A player may care that a pawn move gives their king an escape square *and that the square will stay open*. Compress a position into events such as an escape route opening, pawn tension resolving, or a defender becoming overloaded. For each legal move, predict a short distribution over event sequences. A small policy scores their expected human appeal and normalizes over legal moves. Geographically different positions can share one transition table. The current reply experiment predicts which legal move the opponent might play. This model deliberately throws that move's identity away.

Start with one verifiable event, such as king escape-square count changing, and one opponent turn. Train a table on recorded continuations. Compare predicted future events to an equally informed scorer given the immediate, deterministic effect of each candidate and the same root features. Shuffle subsequent event labels within comparable states as a negative control. Evaluate the human move on the full legal list. Report how often each candidate's event transition has training support. The unplayed alternatives have no observed human replies. If support is narrow, or the observed ordering adds nothing on unfamiliar positions, kill the project before learning a latent world. A table that grows per position would consume deployment storage and defeat the abstraction. Count its entries and lookups.

### 4. Give MIRA a bottleneck on what it can notice

A hurried player spots a loose rook but overlooks a distant back-rank weakness. A cheap scout selects a fixed handful of relations, such as a rook attacking a defender, and transmits them to a small move scorer. Preserve every legal move with a cheap base policy. The scorer gets local piece identities and the selected messages. Feeding it ordinary Transformer endpoint vectors would let the whole board pass around the bottleneck.

Unlike clock specialists that reweight a fully encoded board, this design changes which information reaches the decision at all. Compare selected, fixed and shuffled relations against a narrower dense model at matched total FLOPs. Try shuffling the selected relations while retaining their count. If the ranking survives that intervention, or the dense control ties at the same cost, drop the scout. Count the scout's own all-board work and the cost of choosing the top relations. Look at distant defensive moves by rating, speed and remaining clock. The route identifies information used by the model. PGNs do not record human gaze.

### 5. Pick a question before picking a move

“Can I break the pin?” and “Can I contest the open file?” expose different properties of the same legal choices. Give a tiny router a small vocabulary of such questions. Each question exposes only its own candidate predicates to a shared scorer. Mix the per-question legal distributions. Compared with executable programs, a question changes the evidence the scorer sees while leaving every move available in each component.

Test an equal-capacity flat scorer with all the same predicates, and swap question-specific answers while holding the router fixed. Look for a selective change on moves that actually break pins or contest files, followed by a gain on the primary panel. If the flat model ties, keep the simpler computation. Cache predicate bits for the pilot. Live work grows with questions times legal moves and may require applying candidates to determine their effects.

### 6. Edit the opponent's imagined plan

The opponent has stacked rooks on an open file. A quiet interposition might appeal because it interferes with doubling pressure. Infer motif probabilities from the opponent's earlier moves. For each candidate, suppress the relevant motif in the internal representation, compare the two scores, and add the difference to the legal move score. Only the model's representation changes. Give every candidate the same scoring rule.

First compare a head that reads the opponent's chronological prefix with one that receives matched, shuffled history on unfamiliar positions. If the real prefix carries signal, compare the edit against a single readout of the identical motif probabilities and candidate descriptors, plus a sham deletion of a similarly probable unrelated motif. Two evaluations of a small head per candidate can be affordable. Deriving motifs and reconstructing a prefix still cost time. A plain readout can already learn many of the same differences. This is the pitch I would cut first.

## What happened to the first twelve pitches?

| Initial SOL pitch | Astra's disposition |
|---|---|
| Bias attention by how many pieces block a ray | Keep as a cheap geometry control. Closely related to the existing changed-lines proposal. |
| Let all legal moves attend to one another | Keep as a control for a policy that explicitly compares candidates. Quadratic candidate work must buy something. |
| Read a small patch of squares around each landing square | Useful fixed-geometry control for the selective scout. |
| Mix adjacent pawn-file summaries | Defer until pawn-break errors beyond familiar openings appear often enough to matter. |
| Learn consistent predictions under color swap and rank reflection | Training ablation. Legal-state transformations and real color asymmetries complicate the test. |
| Soften labels using independent human votes in recurring positions | Worth a CPU coverage count. Most interesting if independent votes survive beyond openings and within comparable clocks. |
| Draw two candidates and learn which wins their comparison | Strong reserve idea. Its exact marginal over pairs can be compared with a flat scorer without observing anyone's shortlist. |
| Train on nearly identical real boards with reversed human preferences | Useful data diagnostic for the scout. Sufficient independent choices in both positions may be rare. |
| Mix king, center and last-move spatial spotlights | Control for the learned scout. Fixed spotlights make the benefit of choosing edges measurable. |
| Let legal moves race to become the first committed choice | Strong reserve idea for timing. Train a joint move/time distribution and sum over all feasible times for pre-move predictions. Compare with the existing move-conditioned timing head. |
| Carry an earlier think into an expected continuation | Good cached history diagnostic. Requires the prior think and the surprise of the intervening reply, each available before the target decision. |
| Let plausible alternatives veto one another | Merge with legal-move interactions for testing. Compare signed pairwise scores with equally expensive pooled context. |

## How to put a number on the upside

On identical validation decisions, count how often Allie alone is right, how often the compact control alone is right, and how often both miss. For each proposed diagnostic slice, record its weighted share and the fraction the compact control misses. Their product is the largest possible aggregate top-1 lift for a change restricted to that slice. For example, a mechanism active on 10% of decisions where the base misses 40% has a ceiling of 4 percentage points even with perfect repairs. Count new errors as well as repairs and compare the net per 1,000 against the actual Allie gap. For changes applied everywhere, report slice *and* whole-panel results. Report paired uncertainty by game and the change in probability assigned to the actual move.

My first move once cached control outputs exist would be to count recoverable errors on later quiet moves with usable prefixes, and to measure how often a fixed program distinguishes a plausible alternative. The first number prices the opportunity for persistent plans. The second can reject the program idea without training a new board encoder. Register any surviving comparison before running it. Numerical tolerances and any reallocation remain open for the owner.

## Reusable prompt for another SOL round

Copy this prompt into a GPT-6.2 SOL session with the MIRA repository open.

```text
Read AGENTS.md, plan/design-human-chess-1.md, ARCHITECTURE.md,
plan/feature-lower-rating-transfer-7.md, and this entire research brief.
Act as an empirical inventor. Give the owner six new moonshot architectures
for predicting the exact legal move a human will actually play. Aim to
beat Allie 2.1 on identical rated Lichess decisions from 2000–3000 in
blitz, rapid and classical. Lower-rated imitation is a secondary goal.

Start from a different object a chess player might compute: a question,
a plan, a counterfactual, a procedure, a memory, or an object of your
own invention. Pick at least three genuinely different mechanisms.
For each, name the nearest existing MIRA proposal and identify the
prediction that would distinguish them on the same position. Skip
variants whose only change is width, attention bias, or extra features.

For each pitch, give a chess example in ordinary language, the tiny
model's computations at training and live play, its source of supervision,
and how it assigns probability to every legal move. Separate observable
behavior from any proposed mental explanation. Give the cheapest
diagnostic that could kill it, an equally informed compact control,
the error slice it could fix, and a slice where you expect trouble.
Estimate or bound added weights, training and inference work, CPU prep,
external storage and cold-start cost. State what must be measured.
If proposing a frozen teacher, codebook, search, or database, count it.

Only pre-move information may enter predictions. Train and select on
the registered splits. Keep final test labels sealed. Deployment totals
at most 5M learned parameters including the full player roster. One L4,
40 CU for planned work and 10 additional CU only for recovery or
finishing frozen evaluation, 50 CU lifetime. Assume no new allocation.
The owner already prioritized the cheap reply predictor.

Rank the six. Defend the riskiest one and reject one of your own.
Give a calculation that could bound or measure improvements after we
have control predictions. Mark hypothetical numbers as examples.
Return ideas and reasoning in prose. Leave files, training and spending
to the owner and implementation team.
```

## Project references

[Architecture and existing bets](../ARCHITECTURE.md) · [Primary design](design-human-chess-1.md) · [Lower-rating transfer](feature-lower-rating-transfer-7.md) · [Budget and selection](process-training-selection-5.md)
