"""Local matched lower-rating replacement pilot. Run with the mira package installed."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import chess
import numpy as np

from mira.pgn_stream import compute_record_fingerprint, iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import replay_pgn_game
from mira.schema import (
    ALL_BAND_NAMES, PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS,
    classify_clock_band, classify_rating_band,
)

SEED = 196
PLIES = (16, 17, 40, 41)
EPOCHS = 12
GROUPS_PER_BATCH = 25
BOOTSTRAPS = 1000
PIECE_CODE = np.eye(7, dtype=np.float32)
PIECE_CODE[0] = 0
POPULATION_BANDS = (*SECONDARY_BAND_NAMES, *PRIMARY_BAND_NAMES)


@dataclass
class Row:
    game_id: str
    ply: int
    speed: str
    band: str
    mover: str
    clock_band: str
    target: int
    features: np.ndarray

    @property
    def identity(self):
        return f"{self.game_id}:{self.ply}"


def candidate_features(board, legal, rating, speed, clock):
    count = len(legal)
    last_destination = board.peek().to_square
    piece_count = chess.popcount(board.occupied)
    rating_value = (rating - 2000) / 1000
    speed_rapid = speed == "rapid"
    speed_classical = speed == "classical"
    clock_value = np.log1p(min(clock, 1800)) / 8 if clock is not None else 0
    pieces, victims, rows = [], [], []
    for move in legal:
        piece = board.piece_type_at(move.from_square)
        victim = board.piece_type_at(move.to_square)
        capture = board.is_capture(move)
        captured_piece = (victim or chess.PAWN) if capture else 0
        file = chess.square_file(move.to_square)
        rank = chess.square_rank(move.to_square)
        advance = rank if board.turn else 7 - rank
        threatened = board.is_attacked_by(not board.turn, move.to_square)
        pieces.append(piece)
        victims.append(captured_piece)
        rows.append((
            capture, board.gives_check(move), board.is_castling(move), bool(move.promotion),
            threatened, capture and move.to_square == last_destination,
            abs(file - 3.5) / 3.5, abs(rank - 3.5) / 3.5, advance / 7,
            chess.square_distance(move.from_square, move.to_square) / 7,
        ))
    basic = np.asarray(rows, dtype=np.float32)
    piece_code = PIECE_CODE[pieces, 1:]
    context = basic[:, [0, 1, 4, 6]]
    return np.column_stack((
        basic, piece_code, PIECE_CODE[victims, 1:],
        piece_code * basic[:, 0:1], piece_code * basic[:, 4:5],
        basic * rating_value, piece_code * rating_value,
        context * (piece_count / 32), context * speed_rapid, context * speed_classical,
        context * clock_value, context * (clock is None),
    )).reshape(count, -1)


def decision_rows(game, counts):
    header = game.header
    board = chess.Board()
    clocks = {chess.WHITE: None, chess.BLACK: None}
    for ply, observed in enumerate(game.moves[: PLIES[-1] + 1]):
        move = chess.Move.from_uci(observed.uci)
        turn = board.turn
        if ply in PLIES:
            legal = sorted(board.legal_moves, key=lambda candidate: candidate.uci())
            rating = header.white_elo if turn else header.black_elo
            if len(legal) < 2:
                counts["forced_decision"] += 1
            else:
                mover = header.white if turn else header.black
                yield Row(
                    header.game_id, ply, header.speed, classify_rating_band(rating), mover.casefold(),
                    classify_clock_band(clocks[turn]), legal.index(move),
                    candidate_features(board, legal, rating, header.speed, clocks[turn]),
                )
        clocks[turn] = observed.post_clk
        board.push(move)


def read_games(path):
    games, counts = [], Counter()
    seen_ids, seen_records = set(), set()
    fingerprint = sha256()
    with open_pgn_stream(path) as source:
        for headers, movetext in iter_raw_pgn_games(source):
            counts["scanned_games"] += 1
            header = screen_headers(headers)
            if not header.eligible:
                counts[header.exclusion_reason.value] += 1
                continue
            if header.utc_date >= "2026.09.01":
                counts["outside_training_window"] += 1
                continue
            if header.white_provisional or header.black_provisional:
                counts["provisional_rating"] += 1
                continue
            if header.game_id in seen_ids:
                counts["duplicate_game_id"] += 1
                continue
            game = replay_pgn_game(headers, movetext, header)
            if game is None or game.result not in ("1-0", "0-1", "1/2-1/2"):
                counts["incomplete_or_invalid_replay"] += 1
                continue
            record = compute_record_fingerprint(headers, [move.san for move in game.moves])
            if record in seen_records:
                counts["duplicate_record"] += 1
                continue
            seen_ids.add(header.game_id)
            seen_records.add(record)
            rows = list(decision_rows(game, counts))
            if not rows:
                counts["no_sampled_decision"] += 1
                continue
            fingerprint.update(f"{header.game_id}:{record}\n".encode())
            games.append((header.utc_timestamp, header.game_id, rows))
    return sorted(games, key=lambda item: item[:2]), counts, fingerprint.hexdigest()


def fit_schedules(rows):
    rng = np.random.default_rng(SEED)
    groups = []
    replacements = Counter()
    for speed in TARGET_SPEEDS:
        high = [row for row in rows if row.speed == speed and row.band in PRIMARY_BAND_NAMES]
        rng.shuffle(high)
        lower = {band: [row for row in rows if row.speed == speed and row.band == band]
                 for band in SECONDARY_BAND_NAMES}
        for pool in lower.values():
            rng.shuffle(pool)
        band_loop = list(SECONDARY_BAND_NAMES)
        next_band = 0
        for start in range(0, len(high) - 4, 5):
            if not any(lower.values()):
                break
            while not lower[band_loop[next_band]]:
                next_band = (next_band + 1) % len(band_loop)
            band = band_loop[next_band]
            low_row = lower[band].pop()
            next_band = (next_band + 1) % len(band_loop)
            high_group = high[start:start + 5]
            groups.append((high_group, [*high_group[:4], low_row]))
            replacements[f"{speed}/{band}"] += 1
    rng.shuffle(groups)
    return groups, replacements


def pack(rows, width=None):
    width = width or max(len(row.features) for row in rows)
    targets = np.array([row.target for row in rows], dtype=np.intp)
    features = np.zeros((len(rows), width, rows[0].features.shape[1]), dtype=np.float32)
    legal = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        size = len(row.features)
        features[i, :size] = row.features
        legal[i, :size] = True
    return features, legal, targets


def logits(features, legal, weights):
    values = np.einsum("blf,f->bl", features, weights)
    values[~legal] = -np.inf
    return values - values.max(axis=1, keepdims=True)


def fit(groups):
    rng = np.random.default_rng(SEED)
    batches = []
    for start in range(0, len(groups), GROUPS_PER_BATCH):
        block = groups[start:start + GROUPS_PER_BATCH]
        arms = [[row for group in block for row in group[i]] for i in range(2)]
        size = max(len(row.features) for rows in arms for row in rows)
        batches.append([pack(rows, size) for rows in arms])
    weights = np.zeros((2, batches[0][0][0].shape[-1]), dtype=np.float32)
    for epoch in range(EPOCHS):
        for i in rng.permutation(len(batches)):
            for arm, (features, legal, target) in enumerate(batches[i]):
                probability = np.exp(logits(features, legal, weights[arm]))
                probability /= probability.sum(axis=1, keepdims=True)
                probability[np.arange(len(target)), target] -= 1
                gradient = np.einsum("blf,bl->f", features, probability) / len(target)
                weights[arm] -= (0.35 / np.sqrt(1 + epoch)) * (gradient + 0.002 * weights[arm])
    padded = sum(features.shape[0] * features.shape[1] for features, _, _ in
                 (batch[0] for batch in batches))
    return weights, len(batches) * EPOCHS, 4 * EPOCHS * padded * weights.shape[1]


def evaluate(rows, weights):
    arms = [[], []]
    padded = 0
    for start in range(0, len(rows), 128):
        features, legal, targets = pack(rows[start:start + 128])
        padded += legal.size
        for parameter, arm in zip(weights, arms, strict=True):
            values = logits(features, legal, parameter)
            nll = np.log(np.exp(values).sum(axis=1)) - values[np.arange(len(targets)), targets]
            arm.append(np.column_stack(((values.argmax(axis=1) == targets) * 100.0, nll)))
    return np.stack([np.concatenate(arm) for arm in arms]), padded * 2 * weights.size


def summarize(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[(row.speed, row.band)].append(row)
    return {
        f"{speed}/{band}": {
            "decisions": len(selected := cells[speed, band]),
            "games": len({row.game_id for row in selected}),
            "movers": len({row.mover for row in selected}),
            "present_pre_move_clocks": sum(row.clock_band != "missing" for row in selected),
        }
        for speed in TARGET_SPEEDS for band in ALL_BAND_NAMES
    }


def effect(points, replicates):
    return {
        "high_only": dict(zip(("top1_percent", "nll"), points[0].tolist(), strict=True)),
        "mixed": dict(zip(("top1_percent", "nll"), points[1].tolist(), strict=True)),
        "mixed_top1_pp_gain": float(points[1, 0] - points[0, 0]),
        "mixed_nll_nats_reduction": float(points[0, 1] - points[1, 1]),
        "top1_game_bayesian_bootstrap_95pct": np.percentile(replicates[:, 1, 0] - replicates[:, 0, 0],
                                                            [2.5, 97.5]).tolist(),
        "nll_game_bayesian_bootstrap_95pct": np.percentile(replicates[:, 0, 1] - replicates[:, 1, 1],
                                                           [2.5, 97.5]).tolist(),
    }


def paired_report(rows, scores):
    _, game_indices = np.unique([row.game_id for row in rows], return_inverse=True)
    n_games = int(game_indices.max() + 1)
    rng = np.random.default_rng(SEED)
    game_weights = rng.exponential(size=(BOOTSTRAPS, n_games))

    def summarize_mask(mask):
        if not mask.any():
            return None
        bins = game_indices[mask]
        counts = np.bincount(bins, minlength=n_games)
        present = counts > 0
        resample_weights = game_weights[:, present]
        denominator = np.einsum("bg,g->b", resample_weights, counts[present])
        totals = np.asarray([
            [np.bincount(bins, metric, minlength=n_games)[present] for metric in arm[mask].T]
            for arm in scores
        ])
        replicates = np.einsum("bg,amg->bam", resample_weights, totals) / denominator[:, None, None]
        return scores[:, mask].mean(axis=1), replicates

    cells = {}
    lower = []
    for speed in TARGET_SPEEDS:
        for band in ALL_BAND_NAMES:
            mask = np.asarray([row.speed == speed and row.band == band for row in rows])
            summary = summarize_mask(mask)
            if summary is None:
                continue
            cells[f"{speed}/{band}"] = effect(*summary)
            if band in SECONDARY_BAND_NAMES:
                lower.append(summary)
    primary = summarize_mask(np.asarray([row.band in PRIMARY_BAND_NAMES for row in rows]))
    equal_low = tuple(np.mean(values, axis=0) for values in zip(*lower, strict=True))
    clocks = {}
    for clock in ("critical_<15s", "low_15-59s", "mid_60-299s", "high_>=300s", "missing"):
        mask = np.asarray([row.band in PRIMARY_BAND_NAMES and row.clock_band == clock for row in rows])
        summary = summarize_mask(mask)
        if summary is not None:
            clocks[clock] = {
                "decisions": int(mask.sum()), "games": len(np.unique(game_indices[mask])),
                "metrics": effect(*summary),
            }
    return {
        "primary_pooled": effect(*primary),
        "lower_equal_observed_cell": effect(*equal_low),
        "lower_observed_cells": len(lower),
        "by_speed_and_band": cells,
        "primary_by_pre_move_clock": clocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    wall_start, cpu_start = perf_counter(), process_time()
    with args.pgn.open("rb") as source:
        file_hash = file_digest(source, "sha256").hexdigest()
    games, exclusions, records = read_games(args.pgn)
    if len(games) < 3:
        raise SystemExit(f"Insufficient earlier games ({len(games)}). {dict(exclusions)}")
    cutoff = games[len(games) * 2 // 3][0]
    fit_games = [game for game in games if game[0] < cutoff]
    eval_games = [game for game in games if game[0] >= cutoff]
    training = [row for _, _, rows in fit_games for row in rows]
    evaluation = [row for _, _, rows in eval_games for row in rows]
    assert {row.game_id for row in training}.isdisjoint(row.game_id for row in evaluation)
    groups, replacements = fit_schedules(training)
    if not groups:
        raise SystemExit("Insufficient fitting rows for any paired five-slot group")
    high, mixed = ([row for group in groups for row in group[arm]] for arm in range(2))
    assert all(a.speed == b.speed and ((a is b) == (i % 5 < 4))
               for i, (a, b) in enumerate(zip(high, mixed, strict=True)))
    prep_wall = perf_counter() - wall_start
    weights, updates, flops = fit(groups)
    scores, eval_flops = evaluate(evaluation, weights)
    metrics = paired_report(evaluation, scores)
    report = {
        "source": args.pgn.as_posix(), "pgn_sha256": file_hash, "selected_records_sha256": records,
        "game_and_decision_exclusions": exclusions, "fixed_zero_based_plies": PLIES, "seed": SEED,
        "fitting_utc_unix_seconds": [fit_games[0][0], fit_games[-1][0]],
        "evaluation_utc_unix_seconds": [eval_games[0][0], eval_games[-1][0]],
        "fitting_games": len(fit_games), "evaluation_games": len(eval_games),
        "fitting_rows_available": summarize(training), "evaluation_rows": summarize(evaluation),
        "evaluation_decision_sha256": sha256("\n".join(row.identity for row in evaluation).encode()).hexdigest(),
        "shared_unique_examples": len(groups) * 4,
        "unique_examples_per_arm": len(high),
        "shared_schedule_sha256": sha256("\n".join(row.identity for group, _ in groups
                                                   for row in group[:4]).encode()).hexdigest(),
        "updates_per_arm": updates,
        "epochs": EPOCHS,
        "high_only_unique_exposure": summarize(high), "mixed_unique_exposure": summarize(mixed),
        "mixed_replacement_slots": replacements,
        "parameters_per_arm": weights.shape[1],
        "fit_estimated_logit_and_gradient_flops_per_arm": flops,
        "evaluation_estimated_logit_flops_both_arms": eval_flops,
        "metrics": metrics,
        "prep_wall_seconds": prep_wall,
        "elapsed_wall_seconds": perf_counter() - wall_start,
        "cpu_seconds": process_time() - cpu_start,
        "colab_compute_units": 0,
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
