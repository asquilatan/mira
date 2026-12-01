# MIRA experiment registry

Use this page to find out which results change what SOL should build. The primary target is the mover rated 2000–3000 in the game's Lichess speed pool. Local screens can include the four lower-rating bands and report their results separately. All decisions below use development games. Confirm production choices against a compact MIRA checkpoint and a fresh set of games.

## Implementation decisions

| Idea | What the evidence supports | Implementation decision |
|---|---|---|
| Compact board model and legal move scorer | A working reference is needed to measure the gain from every proposed change. | **Build as the reference** after the cohort and splits are frozen. Include pre-move clock context and a think-time output. [Model plan](../plan/feature-compact-model-4.md) |
| Anticipate an opponent reply | Owner selected this as the first funded architecture comparison. Its benefit is still open. | **Implement for comparison** against the initial model and an equally informed candidate scorer; select for live play only if the registered gain and cost criteria are met. [Training plan](../plan/process-training-selection-5.md) |
| Six chess habits voting on moves | On 4,356 high-rated decisions, the mixture fixed 83 choices and spoiled 83. The flat scorer assigned higher probabilities to human moves. | **Retain the flat scorer as a local control. Skip this mixture** for the paid run. Other chess programs would need their own evidence. [Results](../reports/local-habit-pilot.json) |
| Hand-built memory of piece and destination choices | Real chronological ordering and the controls produced similar predictions on 2,699 decisions. | **Defer this feature.** A learned model of persistent plans remains open. Test it against ordinary memory once reusable board features and complete prefixes exist. [Results](../reports/local-history-pilot.json) |
| Predict consequences, restrict the model's attention, choose a chess question, edit an opponent's plan | Each has a proposed experiment. Human predictive gains remain unknown. | **Keep as research candidates.** The inexpensive first tests and reasons to stop are documented separately. [Moonshot review](../plan/design-moonshot-architectures-8.md) |

## All-rating local round

**1 December 2026.** Source is the August 1 development prefix. Compare the models within each experiment on the same decisions. Several experiments reuse this source; agreement between them does not count as replication on a fresh population. October remains sealed. No Colab budget is assigned to this round. [Sample and fingerprint](../benchmark/manifest/local-pilot-2026-08.json)

| Experiment | Question fixed before scoring | What would justify another test? |
|---|---|---|
| Lower-rating transfer | At fixed training exposure, does replacing every fifth high-rated example with a same-speed lower-rated example improve prediction? Both arms get the same rating information. | Examine paired high-rated results first, then low-rated scores and speed/rating coverage. A lower-band gain only can support a secondary product objective. |
| Destination families | Does choosing a destination and then choosing among legal moves to that square improve human-move probability over scoring every move directly? | Require an advantage over the parameter-matched flat head with the same facts. Check that any overall gain holds up in the primary population; record fixes and regressions. |
| Clock specialists | Do separate hurried and ample-time move scores add anything beyond one small scorer that already knows the clock? | Look for a paired gain within comparable speeds and clock conditions. Check support under time pressure, the primary panel and measured cost before advancing. |

The experiment scripts and result records specify sampling, clocks, tie handling, controls and uncertainty for each comparison. A local win can earn an independent replication. Uncertain results keep their status even when an individual rating band looks promising.
