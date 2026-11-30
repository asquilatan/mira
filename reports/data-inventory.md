# MIRA Data Inventory Report

- **Source**: `D:\mira_data\raw\lichess_db_standard_rated_2026-10.pgn.zst`
- **SHA-256**: `043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86`
- **Parser backend**: `rust-shakmaty` (`replay_mode=full`)
- **Total PGN records read**: 95,395,628
- **Header-eligible games**: 60,237,245
- **Replay-verified unique games**: 59,967,168

The full scan reconciled with all 95,395,628 records published by Lichess. Rust and Python produced identical counts, exclusions, and coverage cells on the first 3,000 records, including 1,856 verified games. The full scan used repository revision `05a348416392fed7abb40b9412118254b2be728f`. [Lichess archive index](https://database.lichess.org/) · [Source manifest](../benchmark/manifest/sources.json)

## Processing Telemetry

| Metric | Value |
|---|---:|
| Input bytes (compressed) | 30,982,323,881 |
| Decompressed PGN bytes | 221,165,687,232 |
| Retained shard bytes | 0 |
| Peak disk bytes | 30,982,323,881 |
| Peak RAM bytes | 6,040,883,200 |
| Elapsed CPU seconds | 8276.55 |
| Elapsed wall seconds | 3298.35 |

The full inventory ran on the local Intel Core i7-7700 and used 0 Colab CU. CPU time is sampled across Rust threads. Peak disk bytes account for the retained compressed source. The checksum pass took 1,806 wall seconds separately.

## Coverage by Month, Speed, and Mover Rating Band

> Each game counts once per represented mover band. Clock coverage uses replayed decisions as its denominator. The coverage screen applies the proposed thresholds of `>= 500` replay games and `>= 50` distinct movers (`TASK-004`).

| Month | Speed | Band | Tier | Obs Elo | Header Games | Replay Games | Decisions | Forced | Unique Movers | Top-5 Share | Titled Movers | Missing Post-Clk | Prior-Clk % | Usable Durations | Usable Dur % | Complete-Clk Games | Screen |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2026-10 | blitz | <1000 | secondary | 400–999 | 3,090,507 | 3,070,168 | 142,208,897 | 1,976,280 | 213,456 | 0.2% | 0 | 40 | 96.4% | 136,888,121 | 96.3% | 3,070,161 | OK |
| 2026-10 | blitz | 1000-1399 | secondary | 1000–1399 | 11,383,995 | 11,333,069 | 620,260,896 | 6,809,217 | 499,086 | 0.1% | 2 | 105 | 96.8% | 599,771,271 | 96.7% | 11,333,057 | OK |
| 2026-10 | blitz | 1400-1699 | secondary | 1400–1699 | 14,419,697 | 14,351,995 | 837,467,048 | 7,827,388 | 528,724 | 0.1% | 27 | 323 | 97.0% | 811,803,108 | 96.9% | 14,351,973 | OK |
| 2026-10 | blitz | 1700-1999 | secondary | 1700–1999 | 13,954,799 | 13,887,758 | 853,832,448 | 7,085,140 | 297,795 | 0.1% | 141 | 234 | 97.2% | 828,746,093 | 97.1% | 13,887,738 | OK |
| 2026-10 | blitz | 2000-2199 | primary | 2000–2199 | 5,352,586 | 5,328,481 | 306,396,453 | 2,273,135 | 102,913 | 0.2% | 562 | 95 | 97.3% | 297,456,123 | 97.1% | 5,328,473 | OK |
| 2026-10 | blitz | 2200-2399 | primary | 2200–2399 | 2,009,209 | 2,001,544 | 112,217,722 | 765,611 | 39,050 | 0.4% | 1,473 | 9 | 97.4% | 108,934,569 | 97.1% | 2,001,542 | OK |
| 2026-10 | blitz | 2400-2599 | primary | 2400–2599 | 568,644 | 566,602 | 31,956,315 | 208,207 | 11,351 | 1.4% | 1,784 | 0 | 97.5% | 31,003,205 | 97.0% | 566,602 | OK |
| 2026-10 | blitz | 2600-2799 | primary | 2600–2799 | 99,568 | 99,119 | 5,284,914 | 33,240 | 2,363 | 2.9% | 767 | 0 | 97.6% | 5,126,407 | 97.0% | 99,119 | OK |
| 2026-10 | blitz | 2800-3000 | primary | 2800–3000 | 8,752 | 8,718 | 421,938 | 2,617 | 294 | 21.1% | 127 | 0 | 97.7% | 410,972 | 97.4% | 8,718 | OK |
| 2026-10 | blitz | >3000 | overflow | 3001–3177 | 36 | 36 | 1,835 | 16 | 8 | 89.8% | 4 | 0 | 98.0% | 1,799 | 98.0% | 36 | SPARSE |
| 2026-10 | rapid | <1000 | secondary | 400–999 | 2,319,016 | 2,297,361 | 102,569,471 | 1,710,666 | 211,406 | 0.2% | 3 | 35 | 96.2% | 98,463,913 | 96.0% | 2,297,353 | OK |
| 2026-10 | rapid | 1000-1399 | secondary | 1000–1399 | 5,723,681 | 5,689,316 | 295,433,974 | 3,821,390 | 450,975 | 0.1% | 13 | 71 | 96.6% | 285,016,640 | 96.5% | 5,689,295 | OK |
| 2026-10 | rapid | 1400-1699 | secondary | 1400–1699 | 5,635,213 | 5,604,676 | 313,410,395 | 3,214,225 | 495,935 | 0.1% | 46 | 137 | 96.9% | 303,251,373 | 96.8% | 5,604,651 | OK |
| 2026-10 | rapid | 1700-1999 | secondary | 1700–1999 | 4,108,256 | 4,086,434 | 243,890,065 | 2,088,732 | 224,264 | 0.2% | 94 | 86 | 97.2% | 236,236,123 | 96.9% | 4,086,416 | OK |
| 2026-10 | rapid | 2000-2199 | primary | 2000–2199 | 1,042,149 | 1,035,575 | 55,683,733 | 420,487 | 61,162 | 0.4% | 177 | 39 | 97.3% | 53,778,072 | 96.6% | 1,035,570 | OK |
| 2026-10 | rapid | 2200-2399 | primary | 2200–2399 | 242,487 | 240,596 | 12,000,762 | 84,955 | 18,250 | 1.5% | 366 | 10 | 97.3% | 11,550,573 | 96.2% | 240,595 | OK |
| 2026-10 | rapid | 2400-2599 | primary | 2400–2599 | 38,987 | 38,680 | 1,793,606 | 11,940 | 3,565 | 4.0% | 292 | 0 | 97.4% | 1,722,071 | 96.0% | 38,680 | OK |
| 2026-10 | rapid | 2600-2799 | primary | 2600–2799 | 2,702 | 2,694 | 116,271 | 687 | 369 | 19.6% | 90 | 0 | 97.5% | 112,098 | 96.4% | 2,694 | OK |
| 2026-10 | rapid | 2800-3000 | primary | 2803–3000 | 179 | 176 | 6,335 | 16 | 16 | 83.4% | 7 | 0 | 97.2% | 6,160 | 97.2% | 176 | SPARSE |
| 2026-10 | rapid | >3000 | overflow | 3063–3068 | 5 | 5 | 87 | 0 | 2 | 100.0% | 0 | 0 | 94.3% | 82 | 94.3% | 5 | SPARSE |
| 2026-10 | classical | <1000 | secondary | 400–999 | 28,126 | 27,835 | 912,703 | 17,413 | 7,792 | 4.3% | 1 | 0 | 95.8% | 871,360 | 95.5% | 27,835 | OK |
| 2026-10 | classical | 1000-1399 | secondary | 1000–1399 | 182,601 | 181,299 | 8,179,836 | 123,475 | 39,882 | 1.1% | 3 | 3 | 96.5% | 7,842,843 | 95.9% | 181,298 | OK |
| 2026-10 | classical | 1400-1699 | secondary | 1400–1699 | 279,211 | 277,332 | 14,403,955 | 164,004 | 76,778 | 0.8% | 16 | 14 | 96.8% | 13,824,121 | 96.0% | 277,330 | OK |
| 2026-10 | classical | 1700-1999 | secondary | 1700–1999 | 179,175 | 178,002 | 9,764,532 | 83,904 | 30,899 | 1.1% | 15 | 0 | 97.1% | 9,304,004 | 95.3% | 178,002 | OK |
| 2026-10 | classical | 2000-2199 | primary | 2000–2199 | 34,884 | 34,603 | 1,634,944 | 11,535 | 6,434 | 2.8% | 43 | 0 | 97.3% | 1,513,415 | 92.6% | 34,603 | OK |
| 2026-10 | classical | 2200-2399 | primary | 2200–2399 | 7,893 | 7,821 | 337,718 | 2,050 | 1,474 | 8.4% | 61 | 0 | 97.3% | 291,578 | 86.3% | 7,821 | OK |
| 2026-10 | classical | 2400-2599 | primary | 2400–2596 | 1,550 | 1,526 | 54,604 | 238 | 196 | 33.9% | 33 | 0 | 97.1% | 38,564 | 70.6% | 1,526 | OK |
| 2026-10 | classical | 2600-2799 | primary | 2601–2799 | 30 | 29 | 894 | 1 | 7 | 98.0% | 1 | 0 | 96.8% | 844 | 94.4% | 29 | SPARSE |
| 2026-10 | classical | 2800-3000 | primary | 2800–2801 | 3 | 3 | 66 | 0 | 1 | 100.0% | 0 | 0 | 95.5% | 63 | 95.5% | 3 | SPARSE |

### Coverage Findings

- Twelve of the 15 primary cells meet the proposed screen. Rapid 2800–3000 has 176 verified games and 16 distinct movers. Classical 2600–2799 has 29 games and seven movers. Classical 2800–3000 has three games from one mover in that band.
- Classical 2400–2599 has clock tags on every verified game and usable durations on 70.6% of eligible decisions under the current clock convention. The five most active movers account for 33.9% of decisions in that cell.
- The classical overflow band above 3000 has zero observed games, movers, and usable durations. The table and JSON list the observed cells.

Split dates, scoring rules, and sampling thresholds remain open for owner confirmation. [Draft benchmark protocol](../benchmark/protocol.md)

## Exclusion Breakdown

| Exclusion Reason | Count |
|---|---:|
| `non_target_speed_bullet` | 33,260,480 |
| `non_target_speed_ultrabullet` | 923,761 |
| `unrated` | 491,670 |
| `known_bot` | 382,783 |
| `malformed_or_illegal_movetext` | 270,077 |
| `non_target_speed_correspondence` | 99,689 |
