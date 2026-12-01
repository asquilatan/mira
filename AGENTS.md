# MIRA

MIRA predicts the next move a human will play in a rated Lichess game. The primary benchmark covers blitz, rapid and classical players rated 2000 through 3000. Compare against Maia-3, Allie 2.1 and MARVIN on the same human decisions. Aim to match or beat Allie 2.1 with at most 5,000,000 deployed learned parameters. Test new architectures against a compact control and measure the prediction gain and compute cost of each change.

Professional-player imitation is a second research target. Evaluate each named player's future games with a profile learned from earlier games. Lower-rating imitation is a secondary population benchmark. Keep the rating scale, speed pool and player identity provenance explicit.

Use one Colab Pro NVIDIA L4. Budget at most 40 compute units for planned work and keep up to 10 additional units for recovery or completion of the frozen evaluation. The lifetime ceiling for MIRA is 50 CU across all sessions and attempts. Leave unused units available to other projects. Prefer the lowest training and inference FLOPs that meet the validation objective, and record both alongside actual CU.

Ask the project owner whenever a specification is uncertain. Record proposed decisions as open until the owner confirms them.

## Roles

MIRA chooses a move and estimates how long a comparable human would spend on that decision given the position, time control and remaining clock. Ten to fifteen seconds illustrates a possible deliberation time in a difficult position. MIRA may trust its initial move distribution in familiar openings, on an anticipated tactical continuation or when one choice is obvious. Elsewhere, anticipating an opponent’s reply may revise the probabilities. Live play samples the final legal distribution. The specific decision rule and rollout depth remain open.

- Astra owns research, benchmark design, architecture proposals and planning documents. Keep Astra's contributions to prose.
- SOL owns code, data preparation, training, evaluation and implementation tests when implementation is requested.
- Commit each verified experiment atomically with its reproduction code and result. Stage explicit paths. When several agents share the checkout, commit only the paths owned by that agent. Keep shared decision notes and the compute ledger in a separate synthesis commit.

## Research discipline

- SOL may use Rust or C++ for CPU-intensive chess processing and optimized GPU kernels for tensor operations. Profile the full path on representative data, including cold starts. Adopt an optimization when it preserves correctness and pays back its measurement and setup cost within the remaining workload.
- Track estimated floating-point work per session and over the lifetime of MIRA, including baseline inference and failed experiments. Record CU and elapsed time separately. Spend any speedup on finishing earlier by default.

- Start with the protocol in `plan/design-human-chess-1.md`. Freeze the cohort, splits, metrics and baseline configurations before comparing architectures.
- Use the rating of the player making the decision in the relevant Lichess speed pool. Give every model only information available before that move.
- Compare predictions on identical held-out human decisions. Report results by rating band, together with sample counts, uncertainty, parameter count and inference cost.
- Record the dataset fingerprint, split manifest, checkpoint revision, evaluation settings and exclusions for each result. Identify unavailable baselines and unsupported rating ranges explicitly.
- Select architectures on validation games. Keep final test labels out of training, tuning and checkpoint selection.
