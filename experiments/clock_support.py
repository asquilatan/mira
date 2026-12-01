"""Measure local clock-cohort support. Run with python experiments/clock_support.py."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import file_digest
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import chess

from mira.pgn_stream import (
    compute_record_fingerprint,
    iter_raw_pgn_games,
    open_pgn_stream,
    screen_headers,
)
from mira.replay import ReplayedGame, replay_pgn_game
from mira.schema import RATING_BANDS, TARGET_SPEEDS, classify_rating_band, derive_move_duration


MANIFESTS = (
    Path("benchmark/manifest/local-replication-2026-07.json"),
    Path("benchmark/manifest/local-pilot-2026-08.json"),
)
REPORT = Path("reports/local-clock-support.json")
TIERS = {band: tier for band, _, _, tier in RATING_BANDS}
COMPLETE_RESULTS = {"1-0", "0-1", "1/2-1/2"}
LONG_SECONDS = 1800
COHORTS = (
    "nonforced",
    "prior_mover_clock_under_15s",
    "prior_mover_clock_at_least_30m",
    "both_prior_clocks_at_least_30m",
    "verified_at_least_30m_with_feasible_mover_clock",
    "verified_at_least_30m_with_both_prior_clocks_at_least_30m",
)


@dataclass
class Counts:
    games: set[str] = field(default_factory=set)
    movers: set[str] = field(default_factory=set)
    decisions: int = 0

    def add(self, game_id, mover):
        self.games.add(game_id)
        self.movers.add(mover)
        self.decisions += 1

    def summary(self):
        return {"games": len(self.games), "movers": len(self.movers), "decisions": self.decisions}


def record_game(game: ReplayedGame, groups):
    header = game.header
    board = chess.Board()
    players = {
        chess.WHITE: (header.white.casefold(), TIERS[classify_rating_band(header.white_elo)]),
        chess.BLACK: (header.black.casefold(), TIERS[classify_rating_band(header.black_elo)]),
    }
    for ply, parsed in enumerate(game.moves):
        mover, tier = players[board.turn]
        legal_moves = iter(board.legal_moves)
        next(legal_moves, None)
        if next(legal_moves, None) is not None:
            cohorts = ["nonforced"]
            # First moves are unclocked. Require a recorded pre-decision snapshot.
            if ply >= 2:
                prior = game.moves[ply - 2].post_clk
                opponent_prior = game.moves[ply - 1].post_clk
                if prior is not None and 0 < prior < 15:
                    cohorts.append("prior_mover_clock_under_15s")
                if prior is not None and prior >= LONG_SECONDS:
                    cohorts.append("prior_mover_clock_at_least_30m")
                    both = opponent_prior is not None and opponent_prior >= LONG_SECONDS
                    if both:
                        cohorts.append("both_prior_clocks_at_least_30m")
                    duration, status = derive_move_duration(
                        ply, header.base_seconds, header.increment_seconds, prior,
                        parsed.post_clk, game.moves[ply % 2].post_clk,
                    )
                    if status == "ok" and LONG_SECONDS <= duration <= prior:
                        cohorts.append("verified_at_least_30m_with_feasible_mover_clock")
                        if both:
                            cohorts.append("verified_at_least_30m_with_both_prior_clocks_at_least_30m")
            for cohort in cohorts:
                for key in (("all", "all"), (tier, "all"), ("all", header.speed), (tier, header.speed)):
                    for group in groups:
                        group[key][cohort].add(header.game_id, mover)
        board.push_uci(parsed.uci)


def read_archive(manifest_path, combined, seen_ids, seen_records):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pgn = Path(manifest["local_pgn"])
    with pgn.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != manifest["pgn_sha256"] or pgn.stat().st_size != manifest["pgn_bytes"]:
        raise ValueError(f"Local PGN does not match {manifest_path}")

    counts = Counter()
    groups = defaultdict(lambda: defaultdict(Counts))
    with open_pgn_stream(pgn) as source:
        for headers, movetext in iter_raw_pgn_games(source):
            counts["records_scanned"] += 1
            header = screen_headers(headers)
            if not header.eligible:
                counts[header.exclusion_reason.value] += 1
                continue
            if header.utc_date not in manifest["utc_dates"]:
                counts["out_of_scope_date"] += 1
                continue
            if header.white_provisional or header.black_provisional:
                counts["provisional_rating"] += 1
                continue
            if header.game_id in seen_ids:
                counts["duplicate_game_id"] += 1
                continue
            game = replay_pgn_game(headers, movetext, header)
            if game is None or game.result not in COMPLETE_RESULTS or game.result != headers.get("Result"):
                counts["invalid_or_incomplete_game"] += 1
                continue
            fingerprint = compute_record_fingerprint(headers, [move.san for move in game.moves])
            if fingerprint in seen_records:
                counts["duplicate_record"] += 1
                continue
            seen_ids.add(header.game_id)
            seen_records.add(fingerprint)
            counts["games_replayed"] += 1
            record_game(game, (groups, combined))
    return {
        "archive_month": manifest["archive_month"],
        "manifest": manifest_path.as_posix(),
        "pgn": pgn.as_posix(),
        "pgn_bytes": manifest["pgn_bytes"],
        "pgn_sha256": digest,
        "source_url": manifest["source_url"],
        "http_content_range": manifest["http_content_range"],
        "compressed_prefix_bytes": manifest["compressed_prefix_bytes"],
        "compressed_prefix_sha256": manifest["compressed_prefix_sha256"],
        "utc_dates": manifest["utc_dates"],
        "screening": dict(sorted(counts.items())),
        "cohorts": summarize(groups),
    }


def summarize(groups):
    return {
        tier: {
            speed: {cohort: groups[tier, speed][cohort].summary() for cohort in COHORTS}
            for speed in ("all", *TARGET_SPEEDS)
        }
        for tier in ("all", "primary", "secondary", "overflow")
    }


def main():
    wall_start = perf_counter()
    cpu_start = process_time()
    combined = defaultdict(lambda: defaultdict(Counts))
    seen_ids, seen_records = set(), set()
    archives = [
        read_archive(path, combined, seen_ids, seen_records)
        for path in MANIFESTS
    ]
    report = {
        "purpose": "Exploratory local support census. The archive prefixes are excluded from final evaluation.",
        "reproduce": "python experiments/clock_support.py",
        "method": {
            "eligibility": "Rated standard completed blitz, rapid and classical games passing the header screen, with neither player provisional. Dedupe across both samples by game ID and record fingerprint.",
            "decisions": "Replay every mainline ply and count positions with at least two legal moves. Tier is the mover's rating in the game's speed pool.",
            "movers": "Distinct case-folded Lichess account handles. An account can appear in multiple tiers or speeds.",
            "prior_clock_cohorts": "Use recorded clocks from ply-2 (mover) and ply-1 (opponent). Unclocked opening decisions contribute to nonforced totals. Under 15 seconds requires a positive clock.",
            "verified_duration_cohorts": "Use the shared duration verifier. Duration must be at least 1800 seconds and at most the mover's prior clock. The both-clocks cohort also requires the opponent's prior clock to be at least 1800 seconds.",
        },
        "archives": archives,
        "combined": summarize(combined),
        "compute": {
            "device": f"local CPU ({platform.machine()}, {platform.system()})",
            "python": platform.python_version(),
            "chess": chess.__version__,
            "cpu_process_seconds": round(process_time() - cpu_start, 3),
            "wall_seconds": round(perf_counter() - wall_start, 3),
            "training_flops": 0,
            "inference_flops": 0,
            "colab_compute_units": 0,
        },
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
