# MIRA Data Inventory Report

- **Source**: `tests\fixtures\sample_lichess.pgn`
- **SHA-256**: `unverified`
- **Parser backend**: `rust-shakmaty` (`replay_mode=full`)
- **Total PGN records read**: 23
- **Header-eligible games**: 14
- **Replay-verified unique games**: 12

## Processing Telemetry

| Metric | Value |
|---|---:|
| Input bytes (compressed) | 9,161 |
| Decompressed PGN bytes | 9,093 |
| Retained shard bytes | 0 |
| Peak disk bytes | 9,161 |
| Peak RAM bytes | 2,007,040 |
| Elapsed CPU seconds | 0.00 |
| Elapsed wall seconds | 0.07 |

## Coverage by Month, Speed, and Mover Rating Band

> Header games are counted before replay; replay-verified games, decisions (`>= 2` legal moves), forced plies (`1` legal move), distinct movers, top-5 mover share, clock coverage, and usable duration labels reflect verified replay. Coverage screen (`>= 500` games and `>= 50` movers) flags sparse cells (`TASK-004`).

| Month | Speed | Band | Tier | Obs Elo | Header Games | Replay Games | Decisions | Forced | Unique Movers | Top-5 Share | Titled Movers | Prior-Clk % | Usable Dur % | Complete-Clk Games | Screen |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2026-10 | blitz | <1000 | secondary | 890–890 | 1 | 1 | 4 | 0 | 1 | 100.0% | 0 | 75.0% | 75.0% | 1 | SPARSE |
| 2026-10 | blitz | 1400-1699 | secondary | 1450–1450 | 1 | 1 | 5 | 0 | 1 | 100.0% | 0 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | blitz | 1700-1999 | secondary | 1850–1850 | 1 | 1 | 3 | 0 | 1 | 100.0% | 0 | 66.7% | 66.7% | 1 | SPARSE |
| 2026-10 | blitz | 2000-2199 | primary | 2050–2180 | 6 | 4 | 15 | 1 | 3 | 100.0% | 1 | 66.7% | 66.7% | 4 | SPARSE |
| 2026-10 | blitz | 2200-2399 | primary | 2240–2300 | 3 | 2 | 11 | 0 | 3 | 100.0% | 0 | 72.7% | 54.5% | 2 | SPARSE |
| 2026-10 | blitz | 2400-2599 | primary | 2410–2410 | 1 | 1 | 5 | 0 | 1 | 100.0% | 0 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | blitz | 2600-2799 | primary | 2610–2610 | 1 | 1 | 5 | 0 | 1 | 100.0% | 0 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | blitz | 2800-3000 | primary | 2810–2810 | 1 | 1 | 2 | 0 | 1 | 100.0% | 1 | 50.0% | 50.0% | 1 | SPARSE |
| 2026-10 | rapid | 1000-1399 | secondary | 1250–1250 | 1 | 1 | 4 | 0 | 1 | 100.0% | 0 | 75.0% | 75.0% | 1 | SPARSE |
| 2026-10 | rapid | 1400-1699 | secondary | 1550–1550 | 1 | 1 | 5 | 0 | 1 | 100.0% | 0 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | rapid | 1700-1999 | secondary | 1750–1800 | 1 | 1 | 6 | 0 | 2 | 100.0% | 0 | 0.0% | 0.0% | 0 | SPARSE |
| 2026-10 | rapid | 2400-2599 | primary | 2480–2480 | 1 | 1 | 5 | 0 | 1 | 100.0% | 0 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | rapid | 2600-2799 | primary | 2650–2650 | 1 | 1 | 5 | 0 | 1 | 100.0% | 1 | 80.0% | 80.0% | 1 | SPARSE |
| 2026-10 | classical | 2000-2199 | primary | 2010–2020 | 1 | 1 | 6 | 0 | 2 | 100.0% | 0 | 50.0% | 16.7% | 0 | SPARSE |
| 2026-10 | classical | 2400-2599 | primary | 2510–2510 | 1 | 1 | 3 | 0 | 1 | 100.0% | 1 | 66.7% | 66.7% | 1 | SPARSE |
| 2026-10 | classical | 2800-3000 | primary | 2850–2850 | 1 | 1 | 3 | 0 | 1 | 100.0% | 1 | 66.7% | 66.7% | 1 | SPARSE |

## Exclusion Breakdown

| Exclusion Reason | Count |
|---|---:|
| `duplicate_game_id` | 1 |
| `duplicate_record` | 1 |
| `known_bot` | 1 |
| `malformed_or_illegal_movetext` | 1 |
| `missing_rating` | 1 |
| `non_standard_startpos` | 1 |
| `non_standard_variant` | 1 |
| `non_target_speed_bullet` | 1 |
| `non_target_speed_correspondence` | 1 |
| `non_target_speed_ultrabullet` | 1 |
| `unrated` | 1 |
