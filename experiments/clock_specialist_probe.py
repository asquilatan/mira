"""Registered August CPU pilot. Run with python experiments/clock_specialist_probe.py."""
from __future__ import annotations

from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import chess
import numpy as np

from persistent_history_probe import candidate_features
from mira.pgn_stream import compute_record_fingerprint, iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import replay_pgn_game
from mira.schema import (
    CLOCK_BANDS, PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS,
    classify_clock_band, classify_rating_band,
)


PGN = Path("data/pilot-2026-08.pgn")
REPORT = Path("reports/local-clock-specialists.json")
PLIES = (24, 25, 48, 49)
SEED = 913
BATCH = 128
EPOCHS = 8
WIDTH = 16
RESAMPLES = 1000


def read_rows():
    counts = Counter()
    games = []
    seen_ids = set()
    seen_records = set()
    with open_pgn_stream(PGN) as source:
        for headers, movetext in iter_raw_pgn_games(source):
            counts["games_scanned"] += 1
            head = screen_headers(headers)
            if not head.eligible:
                counts[head.exclusion_reason.value] += 1
                continue
            if head.utc_date != "2026.08.01" or head.white_provisional or head.black_provisional:
                counts["date_or_provisional"] += 1
                continue
            if head.game_id in seen_ids:
                counts["duplicate_id"] += 1
                continue
            game = replay_pgn_game(headers, movetext, head)
            if game is None or game.result not in {"1-0", "0-1", "1/2-1/2"}:
                counts["invalid_or_incomplete"] += 1
                continue
            record = compute_record_fingerprint(headers, [move.san for move in game.moves])
            if record in seen_records:
                counts["duplicate_record"] += 1
                continue
            seen_ids.add(head.game_id)
            seen_records.add(record)
            board = chess.Board()
            rows = []
            for ply, parsed in enumerate(game.moves[: max(PLIES) + 1]):
                move = chess.Move.from_uci(parsed.uci)
                if ply in PLIES:
                    rating = head.white_elo if board.turn else head.black_elo
                    opponent = head.black_elo if board.turn else head.white_elo
                    band = classify_rating_band(rating)
                    legal = sorted(board.legal_moves, key=chess.Move.uci)
                    if band == ">3000":
                        counts["overflow_decisions"] += 1
                    elif len(legal) < 2:
                        counts["forced_decisions"] += 1
                    else:
                        # Both snapshots were written before the current decision.
                        clock = game.moves[ply - 2].post_clk
                        opp_clock = game.moves[ply - 1].post_clk
                        gate = 0.5 if clock is None else (15 + 3 * head.increment_seconds) / (
                            15 + 3 * head.increment_seconds + clock
                        )
                        context = (
                            rating / 2500, opponent / 2500, ply / 50, board.turn,
                            board.is_check(), len(legal) / 40, gate,
                            np.log1p(head.base_seconds) / 8, np.log1p(head.increment_seconds) / 5,
                            np.log1p(clock or 0) / 8, clock is None,
                            np.log1p(opp_clock or 0) / 8, opp_clock is None,
                            *[head.speed == speed for speed in TARGET_SPEEDS],
                        )
                        phase = sum(chess.popcount(board.pieces_mask(piece, color))
                                    for piece in range(chess.KNIGHT, chess.QUEEN + 1)
                                    for color in chess.COLORS)
                        _, board_features = candidate_features(board, legal, phase)
                        features = np.column_stack((
                            board_features, np.broadcast_to(context, (len(legal), len(context)))
                        )).astype(np.float32)
                        rows.append((ply, features, legal.index(move), gate, head.speed, band,
                                     classify_clock_band(clock), headers["White" if board.turn else "Black"]))
                board.push(move)
            if rows:
                games.append((head.utc_timestamp, head.game_id, record, rows))
            else:
                counts["no_sampled_decisions"] += 1
    games.sort(key=lambda game: game[:2])
    return games, counts


def pack(rows):
    legal_max = max(len(row[2]) for row in rows)
    x = np.zeros((len(rows), legal_max, rows[0][2].shape[1]), np.float32)
    legal = np.zeros(x.shape[:2], bool)
    for index, (_, _, features, *_) in enumerate(rows):
        size = len(features)
        x[index, :size] = features
        legal[index, :size] = True
    target = np.array([row[3] for row in rows])
    gate = np.array([row[4] for row in rows], np.float32)
    return x, legal, target, gate


def forward(batch, params, specialists):
    x, legal, target, gate = batch
    w, b, v = params
    z = x @ w + b
    h = np.maximum(z, 0)
    if specialists:
        mix = np.repeat(np.column_stack((gate, 1 - gate)), WIDTH // 2, axis=1)[:, None, :]
        h *= mix
    else:
        mix = 1
    logits = h @ v
    logits[~legal] = -np.inf
    logits -= logits.max(axis=1, keepdims=True)
    return logits, h, z, mix


def fit(batches, initial, specialists):
    params = [param.copy() for param in initial]
    first = [np.zeros_like(param) for param in params]
    second = [np.zeros_like(param) for param in params]
    rng = np.random.default_rng(SEED)
    step = 0
    for _ in range(EPOCHS):
        for index in rng.permutation(len(batches)):
            batch = batches[index]
            x, _, target, _ = batch
            logits, h, z, mix = forward(batch, params, specialists)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            prob[np.arange(len(target)), target] -= 1
            prob /= len(target)
            dz = prob[..., None] * params[2] * (z > 0) * mix
            gradients = [x.reshape(-1, x.shape[-1]).T @ dz.reshape(-1, WIDTH),
                         dz.sum(axis=(0, 1)), h.reshape(-1, WIDTH).T @ prob.ravel()]
            step += 1
            for param, a, b, grad in zip(params, first, second, gradients, strict=True):
                grad += 0.0001 * param
                a *= 0.9
                a += 0.1 * grad
                b *= 0.999
                b += 0.001 * grad ** 2
                param -= 0.003 * (a / (1 - 0.9 ** step)) / (np.sqrt(b / (1 - 0.999 ** step)) + 1e-8)
    return params


def evaluate(batches, params, specialists):
    loss, hit = [], []
    for batch in batches:
        _, _, target, _ = batch
        logits, *_ = forward(batch, params, specialists)
        loss.extend(np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(target)), target])
        hit.extend(logits.argmax(axis=1) == target)
    return np.column_stack((loss, hit))


def summarize(rows, scores, indices):
    if not indices:
        return {"decisions": 0, "games": 0, "movers": 0}
    selected = [rows[i] for i in indices]
    _, game_index = np.unique([row[0] for row in selected], return_inverse=True)
    counts = np.bincount(game_index)
    output = {"decisions": len(selected), "games": len(counts), "movers": len({row[-1] for row in selected})}
    metric_diff = scores[1][indices] - scores[0][indices]
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(counts), size=(RESAMPLES, len(counts))) if len(counts) > 1 else None
    for j, metric in enumerate(("nll", "top1")):
        differences = np.bincount(game_index, weights=metric_diff[:, j])
        interval = (np.quantile(differences[samples].sum(axis=1) / counts[samples].sum(axis=1),
                                (0.025, 0.975)).tolist() if samples is not None else None)
        output[metric] = {
            "single": float(scores[0][indices, j].mean()),
            "specialists": float(scores[1][indices, j].mean()),
            "difference_specialists_minus_single": float(metric_diff[:, j].mean()),
            "paired_game_95_ci": interval,
        }
    return output


def get_rows(games):
    return [(game_id, *row) for _, game_id, _, game_rows in games for row in game_rows]


def main():
    start, cpu = perf_counter(), process_time()
    games, exclusions = read_rows()
    cut = 4 * len(games) // 5
    training, validation = get_rows(games[:cut]), get_rows(games[cut:])
    load_seconds = perf_counter() - start
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(training))
    train_batches = [pack([training[i] for i in order[start:start + BATCH]])
                     for start in range(0, len(order), BATCH)]
    val_batches = [pack(validation[start:start + BATCH]) for start in range(0, len(validation), BATCH)]
    dims = train_batches[0][0].shape[-1]
    initial = [rng.normal(0, np.sqrt(2 / dims), (dims, WIDTH)).astype(np.float32),
               np.zeros(WIDTH, np.float32), rng.normal(0, 0.05, WIDTH).astype(np.float32)]
    scores, fit_seconds, eval_seconds = [], [], []
    for specialists in (False, True):
        stamp = perf_counter()
        params = fit(train_batches, initial, specialists)
        fit_seconds.append(perf_counter() - stamp)
        stamp = perf_counter()
        scores.append(evaluate(val_batches, params, specialists))
        eval_seconds.append(perf_counter() - stamp)

    groups = {}
    for name, bands in (("primary", PRIMARY_BAND_NAMES), ("secondary", SECONDARY_BAND_NAMES)):
        groups[name] = [i for i, row in enumerate(validation) if row[6] in bands]
    for keys, columns in (
        ([(speed,) for speed in TARGET_SPEEDS], (5,)),
        ([(band,) for band in SECONDARY_BAND_NAMES + PRIMARY_BAND_NAMES], (6,)),
        ([(clock,) for clock in [band[0] for band in CLOCK_BANDS] + ["missing"]], (7,)),
        ([(speed, band) for speed in TARGET_SPEEDS for band in SECONDARY_BAND_NAMES + PRIMARY_BAND_NAMES], (5, 6)),
        ([(tier, clock) for tier in ("primary", "secondary")
          for clock in [band[0] for band in CLOCK_BANDS] + ["missing"]], ()),
    ):
        for key in keys:
            if columns:
                groups["/".join(key)] = [i for i, row in enumerate(validation)
                                         if tuple(row[column] for column in columns) == key]
            else:
                groups["/".join(key)] = [i for i in groups[key[0]] if validation[i][7] == key[1]]
    metrics = {name: summarize(validation, scores, indices) for name, indices in groups.items()}

    def digest_records(subset):
        return sha256("".join(f"{game_id}:{record}\n" for _, game_id, record, _ in subset).encode()).hexdigest()

    with PGN.open("rb") as handle:
        fingerprint = file_digest(handle, "sha256").hexdigest()
    train_slots = sum(batch[1].size for batch in train_batches)
    val_slots = sum(batch[1].size for batch in val_batches)
    matrix_forward = 2 * WIDTH * (dims + 1)
    report = {
        "status": "local exploratory pilot; August-only, one seed, no test or baseline claims",
        "registered": {
            "pgn": str(PGN), "pgn_sha256": fingerprint, "plies_zero_based": PLIES,
            "split": "chronological 80:20 by timestamp and game ID; whole games",
            "features": "shared handcrafted legal-move and pre-move context features, including gate for both arms",
            "gate": "(15 + 3 * increment) / (15 + 3 * increment + prior mover clock); 0.5 if missing",
            "single": "16 ReLU units", "specialists": "two 8-ReLU-unit heads, fixed gate blends logits",
            "batch": BATCH, "epochs": EPOCHS, "seed": SEED, "game_bootstrap_resamples": RESAMPLES,
            "aggregation": "decision-weighted within strata; unadjusted interval per stratum",
            "decision_rule": "advance only with positive primary paired top-1 lower bound and nonpositive primary NLL point difference",
        },
        "counts": dict(exclusions),
        "train_games": cut, "validation_games": len(games) - cut,
        "train_rows": len(training), "validation_rows": len(validation),
        "train_sha256": digest_records(games[:cut]), "validation_sha256": digest_records(games[cut:]),
        "first_validation_game_utc_timestamp": games[cut][0],
        "parameters_per_arm": sum(param.size for param in initial),
        "cost": {
            "paid_cu": 0, "completed_attempts": 1, "preprocessing_wall_seconds": load_seconds,
            "fit_wall_seconds_single_specialists": fit_seconds,
            "eval_wall_seconds_single_specialists": eval_seconds,
            "matrix_forward_flops_per_legal_candidate": matrix_forward,
            "train_matrix_flops_per_arm": EPOCHS * train_slots * matrix_forward * 3,
            "validation_matrix_flops_per_arm": val_slots * matrix_forward,
            "scope": "Matrix estimates count padded rows; training uses 3x forward proxy. Excludes replay, optimizer, activation, normalization, gate and mask FLOPs. Specialist uses 16 additional gate multiplications per candidate forward.",
        },
        "metrics": metrics,
    }
    report["cost"]["total_wall_seconds"] = perf_counter() - start
    report["cost"]["total_process_cpu_seconds"] = process_time() - cpu
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
