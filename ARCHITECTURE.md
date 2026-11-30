# MIRA architecture

MIRA takes a game immediately before a human decision and returns a distribution over legal moves. In live play it samples a move and estimates a human think duration. A quick reply can reflect a familiar opening, an obvious choice or a tactical line the model already anticipated. A difficult choice can lead MIRA to reconsider. Ten to fifteen seconds is an example of human timing. GPU execution time is measured independently.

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

Use the same held-out positions to compare the initial policy alone, reconsideration on every decision and selective reconsideration. Report top-1 move agreement, human-move negative log probability, calibration, timing error, fraction reconsidered and mean GFLOPs per decision. Break results down by speed, remaining clock and opening familiarity. Report timing error conditional on the observed move separately from timing forecasts made before the move is known.

At 64 square tokens, the two candidate backbones have estimated forward matrix costs of roughly 0.044 and 0.113 GFLOP respectively, using feed-forward widths 192 and 256 and two FLOPs per multiply-add. Profile the full system including heads, legal-move handling and extra passes. All deployed weights and learned profiles together must fit 5,000,000 parameters.

An outcome head could estimate position favorability. A mixture of experts would introduce routing among distinct parameter sets. Both are optional experiments. The first architecture decision is whether a compact shared policy gains enough human-move accuracy from considering likely replies to justify its extra work. [Research design and experiment budget](plan/design-human-chess-1.md)
