"""Training-only CPU pilot for ordering information in a mover's recent choices.

Run from the repository with an installed mira package. Output is JSON.
"""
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
from mira.schema import classify_rating_band

FIRST_PLY = 24
LAST_PLY = 79
SIX_WEIGHTS = np.array([1, 2, 4, 8, 16, 32], dtype=np.float32) / 63
PIECES = np.eye(6, dtype=np.float32)
ZONES = np.eye(3, dtype=np.float32)
PHASE_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
BATCH_SIZE = 128
EPOCHS = 12
SEED = 162


@dataclass
class Decision:
    target: int
    baseline: np.ndarray
    descriptors: np.ndarray
    ordered: np.ndarray
    reversed: np.ndarray
    stratum: tuple
    quiet: bool


@dataclass
class Game:
    game_id: str
    timestamp: int
    date: str
    decisions: list[Decision]


def candidate_features(board, moves, piece_count):
    descriptors, features = [], []
    last_move = board.peek() if board.move_stack else None
    for move in moves:
        piece = board.piece_type_at(move.from_square)
        file = chess.square_file(move.to_square)
        rank = chess.square_rank(move.to_square)
        advance = rank if board.turn else 7 - rank
        origin_file = chess.square_file(move.from_square)
        origin_rank = chess.square_rank(move.from_square)
        capture = board.is_capture(move)
        check = board.gives_check(move)
        threatened = board.is_attacked_by(not board.turn, move.to_square)
        victim = board.piece_type_at(move.to_square) or (chess.PAWN if capture else 0)
        descriptor = np.r_[PIECES[piece - 1], ZONES[0 if file < 3 else 2 if file > 4 else 1]]
        descriptors.append(descriptor)
        features.append(np.r_[
            descriptor, capture, check, board.is_castling(move), bool(move.promotion),
            threatened, capture and last_move is not None and move.to_square == last_move.to_square,
            abs(file - 3.5) / 3.5, abs(rank - 3.5) / 3.5, advance / 7,
            chess.square_distance(move.from_square, move.to_square) / 7,
            (file - origin_file) / 7, (rank - origin_rank) * (1 if board.turn else -1) / 7,
            PIECES[victim - 1] if victim else np.zeros(6, dtype=np.float32),
            PIECES[piece - 1] * capture, PIECES[piece - 1] * threatened,
            descriptor * (piece_count / 14),
        ])
    return np.asarray(descriptors, dtype=np.float32), np.asarray(features, dtype=np.float32)


def residual_descriptors(board, moves):
    rows = np.empty((len(moves), 9), dtype=np.float32)
    for i, move in enumerate(moves):
        file = chess.square_file(move.to_square)
        rows[i, :6] = PIECES[board.piece_type_at(move.from_square) - 1]
        rows[i, 6:] = ZONES[0 if file < 3 else 2 if file > 4 else 1]
    return rows


def game_decisions(game, counts):
    board = chess.Board()
    history = {chess.WHITE: [], chess.BLACK: []}
    rows = []
    for ply, parsed in enumerate(game.moves[:LAST_PLY + 1]):
        move = chess.Move.from_uci(parsed.uci)
        own_history = history[board.turn]
        rating = game.header.white_elo if board.turn else game.header.black_elo
        if 2000 <= rating <= 3000:
            legal = sorted(board.legal_moves, key=lambda candidate: candidate.uci())
            target = legal.index(move)
            target_ply = ply >= FIRST_PLY and (ply - FIRST_PLY) % 8 in (0, 1)
            if target_ply and len(legal) > 1:
                phase = sum(chess.popcount(board.pieces_mask(piece, color))
                            for piece in PHASE_PIECES for color in chess.COLORS)
                descriptors, baseline = candidate_features(board, legal, phase)
                older = np.stack(own_history[-7:-1])
                mean = older.mean(axis=0)
                recent = own_history[-1]
                baseline = np.column_stack((baseline, descriptors @ recent, descriptors @ mean))
                rows.append(Decision(
                    target, baseline, descriptors, SIX_WEIGHTS @ older - mean,
                    SIX_WEIGHTS[::-1] @ older - mean,
                    (game.header.speed, classify_rating_band(rating), board.turn, ply, phase // 5),
                    not (board.is_capture(move) or board.gives_check(move) or move.promotion),
                ))
            else:
                if target_ply:
                    counts["forced_decisions"] += 1
                descriptors = residual_descriptors(board, legal)
            own_history.append(descriptors[target] - descriptors.mean(axis=0))
        board.push(move)
    return rows


def read_games(path, limit):
    counts = Counter()
    seen_ids, seen_records = set(), set()
    games = []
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
            if not any(2000 <= rating <= 3000 for rating in (header.white_elo, header.black_elo)):
                counts["no_primary_mover"] += 1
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
            rows = game_decisions(game, counts)
            if not rows:
                counts["no_sampled_decision"] += 1
                continue
            fingerprint.update(f"{header.game_id}:{record}\n".encode())
            games.append(Game(header.game_id, header.utc_timestamp, header.utc_date, rows))
            if len(games) == limit:
                break
    games.sort(key=lambda game: (game.timestamp, game.game_id))
    return games, counts, fingerprint.hexdigest()


def batch(rows, memory):
    masks = np.zeros((len(rows), max(len(row.baseline) for row in rows)), dtype=bool)
    features = np.zeros((*masks.shape, rows[0].baseline.shape[1] + 1), dtype=np.float32)
    targets = np.empty(len(rows), dtype=np.intp)
    for i, (row, vector) in enumerate(zip(rows, memory, strict=True)):
        size = len(row.baseline)
        features[i, :size, :-1] = row.baseline
        features[i, :size, -1] = row.descriptors @ vector
        masks[i, :size] = True
        targets[i] = row.target
    return features, masks, targets


def scores(features, legal, weights):
    logits = np.einsum("blf,f->bl", features, weights)
    logits[~legal] = -np.inf
    logits -= logits.max(axis=1, keepdims=True)
    return logits, np.exp(logits)


def fit(rows, memory):
    rng = np.random.default_rng(SEED)
    batches = []
    order = rng.permutation(len(rows))
    for start in range(0, len(rows), BATCH_SIZE):
        ix = order[start:start + BATCH_SIZE]
        batches.append(batch([rows[i] for i in ix], [memory[i] for i in ix]))
    weights = np.zeros(batches[0][0].shape[-1], dtype=np.float32)
    for epoch in range(EPOCHS):
        for i in rng.permutation(len(batches)):
            features, legal, target = batches[i]
            _, probability = scores(features, legal, weights)
            probability /= probability.sum(axis=1, keepdims=True)
            probability[np.arange(len(target)), target] -= 1
            gradient = np.einsum("blf,bl->f", features, probability) / len(target)
            weights -= (0.35 / np.sqrt(1 + epoch)) * (gradient + 0.002 * weights)
    padded_candidates = sum(features.shape[0] * features.shape[1] for features, _, _ in batches)
    return weights, 4 * EPOCHS * padded_candidates * len(weights)


def evaluate(rows, memory, weights):
    pieces = []
    for start in range(0, len(rows), BATCH_SIZE):
        features, legal, targets = batch(rows[start:start + BATCH_SIZE], memory[start:start + BATCH_SIZE])
        logits, exponent = scores(features, legal, weights)
        nll = np.log(exponent.sum(axis=1)) - logits[np.arange(len(targets)), targets]
        pieces.append(np.column_stack((logits.argmax(axis=1) == targets, nll)))
    return np.concatenate(pieces)


def paired_metrics(game_ids, ordered, control):
    _, inverse = np.unique(game_ids, return_inverse=True)
    game_n = np.bincount(inverse)
    delta = ordered - control
    delta[:, 0] *= 100
    delta[:, 1] *= -1
    sums = np.stack([np.bincount(inverse, weights=delta[:, i]) for i in range(2)], axis=-1)
    rng = np.random.default_rng(SEED)
    resampled = rng.integers(len(sums), size=(1000, len(sums)))
    replicates = sums[resampled].sum(axis=1) / game_n[resampled].sum(axis=1, keepdims=True)
    return {
        name: {"delta": float(effect), "game_bootstrap_95pct": interval.tolist()}
        for name, effect, interval in zip(
            ("top1_pp_gain", "nll_nats_reduction"), delta.mean(axis=0),
            np.percentile(replicates, [2.5, 97.5], axis=0).T, strict=True,
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--max-games", type=int, default=1200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_games < 4:
        parser.error("--max-games must be at least four")
    wall_start, cpu_start = perf_counter(), process_time()
    with args.pgn.open("rb") as source:
        file_hash = file_digest(source, "sha256").hexdigest()
    games, exclusions, fingerprint = read_games(args.pgn, args.max_games)
    if len(games) < 4:
        raise SystemExit(f"Insufficient earlier eligible games ({len(games)}). {dict(exclusions)}")
    cutoff = games[len(games) * 2 // 3].timestamp
    train_games = [g for g in games if g.timestamp < cutoff]
    eval_games = [g for g in games if g.timestamp >= cutoff]
    training = [row for game in train_games for row in game.decisions]
    pools = defaultdict(list)
    for row in training:
        pools[row.stratum].append(row.ordered)
    rng = np.random.default_rng(SEED)
    all_eval_ids, all_evaluation, supported_indices, donor = [], [], [], []
    available = Counter()
    for game in eval_games:
        for row in game.decisions:
            ix = len(all_evaluation)
            all_eval_ids.append(game.game_id)
            all_evaluation.append(row)
            available["all_eval"] += 1
            pool = pools[row.stratum]
            if len(pool) < 3:
                available["small_or_missing_donor_pool"] += 1
                continue
            supported_indices.append(ix)
            donor.append(pool[rng.integers(len(pool))])
    if not supported_indices:
        raise SystemExit(f"No supported earlier-game donor strata. {dict(available)}")
    prep_wall = perf_counter() - wall_start
    ordered_weights, ordered_flops = fit(training, [row.ordered for row in training])
    reversed_weights, reversed_flops = fit(training, [row.reversed for row in training])
    all_ordered = evaluate(all_evaluation, [row.ordered for row in all_evaluation], ordered_weights)
    all_reversed = evaluate(all_evaluation, [row.reversed for row in all_evaluation], reversed_weights)
    evaluation = [all_evaluation[ix] for ix in supported_indices]
    ordered = all_ordered[supported_indices]
    reversed_scores = all_reversed[supported_indices]
    shuffled = evaluate(evaluation, donor, ordered_weights)
    eval_ids = np.asarray(all_eval_ids)[supported_indices]
    quiet = np.array([row.quiet for row in evaluation])
    strata = Counter((row.stratum[0], row.stratum[1]) for row in evaluation)
    conditions = {"chronological": ordered, "reversed": reversed_scores, "matched_donor": shuffled}
    metrics = {}
    for label, mask in (("supported", np.ones(len(ordered), dtype=bool)), ("quiet", quiet)):
        if not np.any(mask):
            continue
        metrics[label] = {
            "decisions": int(mask.sum()),
            "games": len(np.unique(eval_ids[mask])),
            "scores": {name: {"top1_percent": float(100 * values[mask, 0].mean()),
                              "nll": float(values[mask, 1].mean())} for name, values in conditions.items()},
            "chronological_vs_reversed": paired_metrics(eval_ids[mask], ordered[mask], reversed_scores[mask]),
            "chronological_vs_donor": paired_metrics(eval_ids[mask], ordered[mask], shuffled[mask]),
        }
    report = {
        "pgn_sha256": file_hash,
        "selected_games_fingerprint": fingerprint,
        "source": str(args.pgn),
        "game_exclusions": exclusions,
        "eval_support": available,
        "fitting_games": len(train_games),
        "fitting_decisions": len(training),
        "fitting_dates": [train_games[0].date, train_games[-1].date],
        "eval_games_before_donor_filter": len(eval_games),
        "evaluation_dates": [eval_games[0].date, eval_games[-1].date],
        "fitting_end_utc_epoch": train_games[-1].timestamp,
        "evaluation_start_utc_epoch": eval_games[0].timestamp,
        "supported_by_speed_and_band": {"/".join(key): count for key, count in sorted(strata.items())},
        "full_eval_chronological_vs_reversed": paired_metrics(all_eval_ids, all_ordered, all_reversed),
        "metrics": metrics,
        "parameters_per_head": len(ordered_weights),
        "chronological_history_weight": float(ordered_weights[-1]),
        "reverse_history_weight": float(reversed_weights[-1]),
        "estimated_fit_logit_and_gradient_flops": ordered_flops + reversed_flops,
        "logit_flops_per_candidate": 2 * len(ordered_weights),
        "history_projection_flops_per_candidate": 2 * evaluation[0].descriptors.shape[-1],
        "prep_wall_seconds": prep_wall,
        "elapsed_wall_seconds": perf_counter() - wall_start,
        "cpu_seconds": process_time() - cpu_start,
        "colab_compute_units": 0,
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
