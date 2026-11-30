# MIRA Benchmark Protocol

Status: **Draft / Pipeline Verified on Fixture (Open Decisions Marked Below)**

This protocol specifies the deterministic data rules, pre-move isolation contracts, and scoring definitions implemented by the Phase 1 benchmark pipeline. Candidate numerical choices from [the research design](../plan/design-human-chess-1.md) remain **open** until confirmed by the project owner after reviewing the real-data coverage inventory (`TASK-104`, `ASSUMPTION-101`).

## 1. Frozen Pipeline Contracts (Implemented & Verified)

1. **Population Scope (`REQ-101`, `REQ-002`)**
   - Rated standard Lichess games from the normal starting position (`Variant` omitted or `Standard`; no custom `FEN` / `SetUp=1`).
   - Target speed pools classified by Lichess `base + 40 * increment` (seconds) and cross-checked against `Event`:
     - `blitz`: `[180, 480)`
     - `rapid`: `[480, 1500)`
     - `classical`: `>= 1500`
   - Exclusions counted explicitly: `non_standard_variant`, `non_standard_startpos`, `unrated`, `non_target_speed_ultrabullet`, `non_target_speed_bullet`, `non_target_speed_correspondence`, `unknown_speed`, `speed_mismatch`, `known_bot` (`WhiteTitle == "BOT"` or `BlackTitle == "BOT"`), `missing_player`, `missing_rating`, `missing_game_id`, `missing_or_invalid_date`, `duplicate_game_id`, `duplicate_record`, `malformed_or_illegal_movetext`.
   - When a game is retained, both sides' moves, clocks, and metadata are preserved even if only one player lies in the 2000–3000 primary band.

2. **Mover Rating Bands (`REQ-003`)**
   - Each decision is assigned to the **mover's** pregame rating in that speed pool:
   - **Primary bands**: `2000-2199`, `2200-2399`, `2400-2599`, `2600-2799`, `2800-3000` (overflow `>3000` tracked separately).
   - **Secondary bands**: `<1000`, `1000-1399`, `1400-1699`, `1700-1999`.

3. **Pre-Move Information & Clock Convention (`REQ-102`, `TASK-106`)**
   - Model-input records (`inputs_*.jsonl`) contain strictly pre-decision features: `fen`, `epd_key`, `prefix_uci`, `prefix_san`, `prefix_post_clocks` (plies `0 .. ply-1`), `mover_last_clk` (`ply-2`), `opp_last_clk` (`ply-1`), `mover_pre_clk_est`, `legal_uci`, ratings, and time control.
   - Target moves (`human_uci`, `human_san`), `post_clk`, and `target_duration_sec` are stored solely in separated `labels_*.jsonl` files.
   - Observed move duration is derived only for `ply >= 2` when prior (`ply-2`) and post (`ply`) clocks exist, `increment == 0` or the mover's move-1 clock equals `base_seconds` (excluding tournament berserk starts where increment is disabled), and `prior + increment - post >= 0`. All other cases preserve `target_duration_sec = null` with explicit `duration_status`.
   - `train_position_freq` and `mover_seen_in_train` are computed strictly from `train` records.

4. **Deduplication, Chronological Splits & Sampling (`TASK-105`, `TASK-003`)**
   - Whole games are deduplicated by canonical `game_id` and canonical record SHA-256 fingerprint before splitting.
   - Splits (`train`, `validation`, `test`) are strictly disjoint by game ID and ordered chronologically by `(utc_timestamp, game_id)`.
   - Evaluation splits sample at most one eligible decision (`num_legal_moves >= 2`) per game by lowest `SHA-256(seed:game_id:ply)` (default `seed = 17`), and cap cells deterministically by `SHA-256(seed:game_id)`.

5. **Verification & Scoring (`TASK-107`, `TASK-108`)**
   - Predictions must cover 100% of manifest `decision_id`s with exact legal UCI move support, finite nonnegative values summing to `1.0 ± 1e-5`.
   - Ties break lexicographically by UCI string. Zero probability on the human move yields `inf` NLL (`zero_prob_count` reported explicitly).
   - Timing accuracy (`MAE`, `median AE`, `timing_n`) uses its own denominator restricted to verified `duration_status == "ok"` decisions; models without timing outputs remain `unavailable`.
   - Paired comparisons report 95% bootstrap CIs stratified by `(speed, rating_band)` and clustered by `game_id`, with `mover`-clustered sensitivity checks.

## 2. Open Protocol Decisions (Awaiting Owner Confirmation)

| Decision | Proposed Setting (`design-human-chess-1.md`) | Status |
|---|---|---|
| **First archive** | `lichess_db_standard_rated_2026-10.pgn.zst` (October 2026 Lichess standard rated games; ~31 GB, 95,395,628 games; post-cutoff for Maia-3 `2025-07`, MARVIN `2025-12`, Allie 2.1 `2026-08`) | Selected and SHA-256 verified ([source manifest](manifest/sources.json)) |
| **Storage location & retention** | Raw archives in `D:\mira_data\raw\`; extracted shards and manifest bulk outputs in `D:\mira_data\`; retain compressed `.pgn.zst` archive | Confirmed by owner |
| **Chronological month windows** | `2026-10` as reserved final `test`, `2026-09` as `validation`, `2026-08` and earlier as `train` (or adjust after inventory) | Open |
| **Coverage screen threshold** | `>= 500` games and `>= 50` unique movers per `(speed, rating_band)` cell; sparse cells published descriptively | Proposed / Open |
| **Max eval sample size** | Up to `5,000` games per `(speed, rating_band)` cell (1 decision/game), scaled uniformly if Phase 2 baseline cost exceeds 5 CU | Proposed / Open |
| **Opening & forced-move cutoff** | Exclude forced 1-move positions (`num_legal_moves == 1`) from headline scoring; retain ply `0+` with opening-ply / `train_position_freq` slices (or confirm early-ply cutoff) | Proposed / Open |
| **Headline cross-speed weighting** | Equal-weight mean of eligible primary bands within each speed pool; cross-speed headline weighting (equal-speed vs move-weighted) | Proposed / Open |
| **Win / closeness margin vs Allie 2.1** | Win: lower 95% CI bound of `(MIRA - Allie)` Top-1 `> 0`; Close: lower 95% CI bound `> -1.0 pp` | Proposed / Open |
