# MIRA Session Handoff (Phase 1 — Ready for Real-Data Inventory)

**Last updated:** 2026-12-01  
**Git HEAD:** `a0cd257` (`chore: Gitignore local notes directory`) on `master` (prior commits clean through `4eb2e6f`)  
**Colab Compute Used:** `0.0 CU` (lifetime ceiling: `50 CU` max = `40 CU` planned + `10 CU` recovery/final reserve)  
**Test Suite:** `.\.venv\Scripts\python.exe -m pytest -v` -> `14 passed in 3.98s`

---

## 1. Current State & What Just Happened

1. **All Phase 1 code & fixture verification is built, tested, and atomically committed:**
   - Python package [mira](file:///D:/VS/mira/src/mira/__init__.py) in editable `.venv` (`Python 3.12.13`) covers PGN/ZST/GZ streaming, pre-replay header screening, `game_id` & canonical record SHA-256 deduplication, strictly pre-move `DecisionInput` vs isolated `DecisionLabel`, Lichess clock/berserk/negative-delta duration extraction, coverage reporting, atomic chronological split/manifest building, reference controls (`uniform` and `TrainOnlyOpeningFreqAndTimingControl`), clustered bootstrap CIs, and CLI.
   - Fast parallel Rust inventory binary ([main.rs](file:///D:/VS/mira/rust/mira_fast/src/main.rs)) is compiled in release mode at `rust/mira_fast/target/release/mira_fast.exe` (`zstd` + `shakmaty` + `rayon` + `sha2` + `rustc-hash`). Exact parity with Python is verified in [test_rust_parity.py](file:///D:/VS/mira/tests/test_rust_parity.py); prior release benchmarks measured `134.6x` speedup over Python on a 3k `.pgn.zst` slice and `59,848 replayed/s` at `26.5 MB` peak RAM on a 50k `.pgn.zst` shard.
   - End-to-end fixture reports exist at [reports/fixture-data-inventory.md](file:///D:/VS/mira/reports/fixture-data-inventory.md) and [reports/fixture-benchmark.md](file:///D:/VS/mira/reports/fixture-benchmark.md), with draft open protocol settings documented in [benchmark/protocol.md](file:///D:/VS/mira/benchmark/protocol.md).
2. **The full October 2026 Lichess archive just finished downloading:**
   - File: `D:\Allen\Downloads\lichess_db_standard_rated_2026-10.pgn.zst`
   - Observed size: `30,982,323,881` bytes (~`28.85 GiB`, last modified `2026-12-01 02:07:03`).
   - Verified readable (`READ_BYTES=4`, magic bytes `50 2A 4D 18` — Zstandard skippable frame header used by seekable Lichess `.pgn.zst` archives).
   - Expected official Lichess SHA-256 ([benchmark/manifest/sources.json](file:///D:/VS/mira/benchmark/manifest/sources.json)): `043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86` (`95,395,628` published games; post-cutoff for `Maia-3` `2025-07`, `MARVIN` `2025-12`, and `Allie 2.1` `2026-08`).
3. **Owner-requested gitignored study notes exist in `notes/`:**
   - `41` Markdown files (`agent_notes.md`, `overview.md`, root `questions.md`, and modules `01-ai-chess-fundamentals/` through `06-style-and-evaluation/`). `notes/` is listed in `.gitignore`.

---

## 2. Owner-Confirmed Decisions & Hard Rules

Do **not** re-ask confirmed choices, and do **not** freeze open scientific choices without asking the owner:

- **Confirmed first archive:** `2026-10` (`lichess_db_standard_rated_2026-10.pgn.zst`).
- **Confirmed storage root & retention:** Raw archive goes in `D:\mira_data\raw\`; extracted shards, manifests, and bulk outputs go in `D:\mira_data\` (`raw/`, `shards/`, `manifest/` already exist). Retention policy is **`retain`** (keep the compressed `.pgn.zst`).
- **Disk safety constraint:** `C:\` has very little free space (~`8.68 GB` observed earlier), whereas `D:\` has plenty (~`368 GB` free). Keep **all** bulk data, downloaded archives, shards, and temp outputs on `D:\` and outside git.
- **Git commit discipline:** Owner explicitly asked for **atomic git commits per logical feature, batch, or test change** (`you handle git commits`).
- **Research discipline ([AGENTS.md](file:///D:/VS/mira/AGENTS.md)):**
  - Record open protocol choices as **open** until the owner confirms them (`TASK-104`).
  - Keep `test` labels out of training, tuning, and checkpoint selection (`Phase 6` only).
  - Keep MIRA at `<= 5,000,000` deployed learned parameters and track CU, elapsed time, and estimated FLOPs (local CPU ingestion costs `0 CU`).

---

## 3. Exact Immediate Next Steps (Continue Phase 1)

### Step A — Verify SHA-256 & Move `2026-10` Archive (`TASK-101`)
Check first whether the torrent client still holds a write/exclusive lock (seeding). Because source and target are both on `D:\`, moving is instant once unlocked:

```powershell
# 1. Verify official SHA-256 before updating manifest
.\.venv\Scripts\python.exe -c "from mira.manifest import file_sha256; print(file_sha256(r'D:\Allen\Downloads\lichess_db_standard_rated_2026-10.pgn.zst'))"
# Must equal: 043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86

# 2. Move into D:\mira_data\raw\ (if locked by torrent seeding, tell owner or pause torrent first)
Move-Item -LiteralPath "D:\Allen\Downloads\lichess_db_standard_rated_2026-10.pgn.zst" -Destination "D:\mira_data\raw\lichess_db_standard_rated_2026-10.pgn.zst"
```

Then update [benchmark/manifest/sources.json](file:///D:/VS/mira/benchmark/manifest/sources.json) (`checksum_verified: true`, verified `compressed_bytes: 30982323881`, `sha256`, `status: "verified_ready"`) and make an atomic git commit (e.g., `docs: Verify 2026-10 source archive checksum in D:\mira_data\raw`).

### Step B — Run Full `2026-10` Inventory via Rust Backend (`TASK-102`, `TASK-103`)

```powershell
.\.venv\Scripts\python.exe -m mira inventory `
  D:\mira_data\raw\lichess_db_standard_rated_2026-10.pgn.zst `
  --backend rust `
  --sha256 043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86 `
  --default-month 2026-10 `
  --json-out D:\mira_data\inventory_2026-10.json `
  --md-out reports\data-inventory.md
```

- Record elapsed wall-clock CPU time, peak RAM, compressed vs retained estimates, header vs replay-verified counts, exclusion breakdown, distinct movers, top-5 mover share, and verified `duration_status == "ok"` clock coverage across `blitz`, `rapid`, and `classical` for primary (`2000-2199`, `2200-2399`, `2400-2599`, `2600-2799`, `2800-3000`, `>3000`) and secondary (`<1000`–`1999`) bands.
- Sanity-check whether any edge case or memory issue appears across the full `~95.4M`-game stream (note `mira_fast` tracks distinct movers per cell in memory — watch RSS during the run).
- Inspect and commit `reports/data-inventory.md` atomically (`docs: Publish real-data 2026-10 coverage inventory`).

### Step C — Review Coverage & Confirm Open Protocol Specs with Owner (`TASK-104`)
Present the real coverage table from `reports/data-inventory.md` to the owner and get confirmation on the open items in [benchmark/protocol.md](file:///D:/VS/mira/benchmark/protocol.md):
1. **Chronological split & additional archives:** Whether `2026-10` serves cleanly as final `test` while downloading `2026-09` for `validation` (and `2026-08` or earlier for `train`), vs splitting within `2026-10` for an interim pilot. Note `Maia-3 <= 2025-07`, `MARVIN <= 2025-12`, `Allie 2.1 <= 2026-08`.
2. **Sparse-cell screen threshold:** Proposed `>= 500` games and `>= 50` distinct movers per `(speed, rating_band)`.
3. **Max eval sample cap:** Proposed `<= 5,000` games per `(speed, rating_band)` cell (1 decision/game).
4. **Opening & forced-move cutoff:** Forced 1-move positions excluded from headline scoring; confirm early-ply handling (`ply 0+` with opening/novelty slices vs fixed ply cutoff).
5. **Headline cross-speed weighting** and **Win / closeness margins** (`> 0` win; `> -1.0 pp` close vs Allie 2.1 lower 95% CI).

### Step D — Complete Frozen Manifest, Reference Scorecard & Phase 1 Sign-off (`TASK-105`–`TASK-108`)
- Wait for owner answers on Step C (and download `2026-09` / earlier archives if multi-month splits are confirmed).
- Run `.\.venv\Scripts\python.exe -m mira build-manifest ... --out-dir D:\mira_data\manifest ...` and commit manifest metadata (`benchmark/manifest/` hashes/summary; keep bulk `inputs_*.jsonl` / `labels_*.jsonl` in `D:\mira_data\manifest\`).
- Run `.\.venv\Scripts\python.exe -m mira score-controls --manifest-dir D:\mira_data\manifest --split validation --n-boot 10000 --md-out reports\benchmark.md`.
- Update [benchmark/protocol.md](file:///D:/VS/mira/benchmark/protocol.md) (`Frozen`) and mark tasks complete in [plan/feature-human-chess-benchmark-1.md](file:///D:/VS/mira/plan/feature-human-chess-benchmark-1.md) before starting Phase 2 ([plan/feature-competitor-baselines-2.md](file:///D:/VS/mira/plan/feature-competitor-baselines-2.md)).

---

## 4. Repository & Environment Map

| Path | Purpose |
|---|---|
| [AGENTS.md](file:///D:/VS/mira/AGENTS.md), [ROADMAP.md](file:///D:/VS/mira/ROADMAP.md), [ARCHITECTURE.md](file:///D:/VS/mira/ARCHITECTURE.md) | Research charter, 6-phase roadmap, 5M model architecture & moonshot design |
| [plan/](file:///D:/VS/mira/plan/feature-human-chess-benchmark-1.md) | Implementation plans (`1`..`6`) + core protocol [design-human-chess-1.md](file:///D:/VS/mira/plan/design-human-chess-1.md) |
| [src/mira/schema.py](file:///D:/VS/mira/src/mira/schema.py), [pgn_stream.py](file:///D:/VS/mira/src/mira/pgn_stream.py), [replay.py](file:///D:/VS/mira/src/mira/replay.py) | Speed classification (`base + 40*inc`), header screening, dedup, pre-move isolation, Lichess clock rules |
| [src/mira/inventory.py](file:///D:/VS/mira/src/mira/inventory.py), [manifest.py](file:///D:/VS/mira/src/mira/manifest.py), [cli.py](file:///D:/VS/mira/src/mira/cli.py) | Coverage tables, Rust/Python dispatch, atomic JSONL manifests, CLI entrypoints |
| [src/mira/controls.py](file:///D:/VS/mira/src/mira/controls.py), [scorer.py](file:///D:/VS/mira/src/mira/scorer.py) | Uniform & train-only opening/timing controls, NLL/Top-k/ECE/MAE, game & mover clustered CIs |
| [rust/mira_fast/src/main.rs](file:///D:/VS/mira/rust/mira_fast/src/main.rs) | Parallel Rust `inventory` engine (already compiled at `rust/mira_fast/target/release/mira_fast.exe`) |
| [tests/](file:///D:/VS/mira/tests/test_rust_parity.py) | 14 pytest tests covering replay causality, clocks, promotions, manifests, scorer, Rust parity |
| `notes/` (gitignored) | 6-module readable architectural course (`notes/overview.md`, `notes/agent_notes.md`) |

### Local Environment & Gotchas
- **Virtualenv:** Always run tests/CLI with `.\.venv\Scripts\python.exe` (`Python 3.12.13`; has `chess`, `numpy`, `pyarrow`, `psutil`, `pytest`, `zstandard`). Global `python` is `3.14.6` (used for the stdlib-only `notes-view` server).
- **Pytest temp dir:** `C:\Users\Allen\AppData\Local\Temp\pytest-of-*` hits Windows `PermissionError`; [pyproject.toml](file:///D:/VS/mira/pyproject.toml) already sets `addopts = "--basetemp=.pytest_tmp"` (gitignored).
- **PowerShell 5.1 shell:** Does **not** support `&&`; chain commands with `;` and check `$LASTEXITCODE`. Prefer stdin (`@' ... '@ | .\.venv\Scripts\python.exe -`) for inline Python so PowerShell doesn't strip quotes.
- **Global git hooks:** Configured in `C:\Users\Allen\.githooks\` (blocks `.env*`, key files, `.venv/*`).
- **Notes server (`notes-view`):** Started at `http://localhost:8080` (`http://192.168.1.5:8080` on LAN) serving `D:\VS\mira\notes`. If switching conversations terminates the prior session daemon, restart with:
  `python -u "C:\Users\Allen\.gemini\skills\notes-view\scripts\viewer.py" --directory "D:\VS\mira\notes" --port 8080`
