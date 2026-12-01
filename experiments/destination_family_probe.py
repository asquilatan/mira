"""CPU pilot testing whether legal moves benefit from a destination-first factorization."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import chess
import chess.pgn
import numpy as np

from habit_probe import paired_interval
from mira.schema import (
    PRIMARY_BAND_NAMES,
    SECONDARY_BAND_NAMES,
    TARGET_SPEEDS,
    classify_rating_band,
    classify_speed_from_tc,
    parse_time_control,
)


BANDS = SECONDARY_BAND_NAMES + PRIMARY_BAND_NAMES
REGISTRATION = {
    "question": "Does normalizing first over distinct legal destinations improve held-out move prediction?",
    "flat": "softmax of destination linear score plus move linear score across all legal moves",
    "hierarchy": "softmax of destination linear score times softmax of move linear score within destination",
    "data": "August 1 2026 prefix, whole games, union of 22 lowest SHA256 game IDs per speed/mover band",
    "eligibility": "matching rated event and computed speed, standard start, no BOT title, mover in registered bands, ply >= 8, more than one legal move",
    "split": "earliest 80% of eligible selected games by UTC start; UTC ties assigned to later block",
    "fit": "80 full-batch Adam steps at 0.12, zero initialization, 0.001 L2 on the sum of weight squares",
    "metric": "held-out paired mean NLL as primary and lexicographic top-1 as secondary, game bootstrap 1000 draws, seed 1660",
    "sparse_slices": "Display all rating and speed cells; omit bootstrap interval for slices with fewer than eight games",
    "decision": "require aggregate 95% interval upper endpoint below zero to pass on NLL, inspect top-1 and slices before allocating more work",
    "controls": "at zero logits a 2/1 destination partition produces 1/4,1/4,1/2 versus flat 1/3. Correct destination logits with child logsumexp to recover the flat probabilities numerically",
    "destination_features": [
        "centrality", "mover-relative destination rank", "log legal family size",
        "any capture", "any check", "any promotion", "centrality times capped ply fraction",
    ],
    "move_features": [
        "capture", "capture on previous landing square", "gives check", "moving piece type ID",
        "Chebyshev distance", "home-rank bishop or knight move", "castling", "promotion piece type ID",
    ],
}


def rating(headers, color):
    value = headers.get(("White" if color == chess.WHITE else "Black") + "Elo", "")
    if value.isdecimal() and 0 < int(value) <= 3000:
        return classify_rating_band(int(value))
    return None


def select_games(stream):
    cells = defaultdict(list)
    games = {}
    exclusions = Counter()
    while True:
        offset = stream.tell()
        headers = chess.pgn.read_headers(stream)
        if headers is None:
            break
        exclusions["scanned"] += 1
        match = re.fullmatch(r"https://lichess\.org/([A-Za-z0-9]{8})", headers.get("Site", ""))
        if match is None:
            exclusions["invalid_id"] += 1
            continue
        game_id = match.group(1)
        if headers.get("UTCDate") != "2026.08.01":
            raise ValueError("Only the development prefix dated 2026.08.01 is eligible")
        if game_id in games:
            exclusions["duplicate_game_id"] += 1
            continue
        event = headers.get("Event", "").lower().split()
        control = parse_time_control(headers.get("TimeControl", ""))
        if not control or len(event) < 2 or event[0] != "rated":
            exclusions["unrated_or_missing_time_control"] += 1
            continue
        speed = classify_speed_from_tc(*control)
        if speed not in TARGET_SPEEDS or speed != event[1]:
            exclusions["non_target_or_conflicting_speed"] += 1
            continue
        if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
            exclusions["bot_title"] += 1
            continue
        if headers.get("Variant", "Standard") != "Standard" or headers.get("FEN", chess.STARTING_FEN) != chess.STARTING_FEN:
            exclusions["nonstandard_game"] += 1
            continue
        sides = {color: rating(headers, color) for color in (chess.WHITE, chess.BLACK)}
        if not any(sides.values()):
            exclusions["unsupported_ratings"] += 1
            continue
        timestamp = datetime.strptime(headers["UTCDate"] + " " + headers["UTCTime"], "%Y.%m.%d %H:%M:%S")
        games[game_id] = (timestamp, game_id, offset, speed, sides)
        digest = hashlib.sha256(game_id.encode()).digest()
        for band in set(sides.values()) - {None}:
            cells[speed, band].append((digest, game_id))
    selected = {game_id for cell in cells.values() for _, game_id in sorted(cell)[:22]}
    return sorted(games[game_id] for game_id in selected), dict(exclusions)


def features(board, legal, ply):
    root = {}
    entries = {}
    recent = board.peek()
    for move in legal:
        square = move.to_square
        capture = board.is_capture(move)
        check = board.gives_check(move)
        promotion = (move.promotion or 0) / chess.QUEEN
        origin = move.from_square
        piece = board.piece_type_at(origin)
        distance = chess.square_distance(origin, square) / 7
        home = 0 if board.turn else 7
        development = piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(origin) == home
        entries[move] = (
            capture, capture and square == recent.to_square, check,
            piece / chess.KING, distance, development, board.is_castling(move), promotion,
        )
        root.setdefault(square, []).append((capture, check, promotion))
    group = {}
    for square, child in root.items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        central = 1 - (abs(file - 3.5) + abs(rank - 3.5)) / 7
        rank = rank if board.turn else 7 - rank
        capture = any(values[0] for values in child)
        check = any(values[1] for values in child)
        group[square] = (
            central, rank / 7, np.log(len(child)), capture, check,
            any(values[2] for values in child), central * min(ply / 80, 1),
        )
    return group, entries


def replay(stream, selected):
    rows = []
    omitted = Counter()
    for timestamp, game_id, offset, speed, sides in selected:
        stream.seek(offset)
        game = chess.pgn.read_game(stream)
        if game is None or game.errors:
            omitted["invalid_replay_games"] += 1
            continue
        board = game.board()
        for ply, move in enumerate(game.mainline_moves()):
            band = sides[board.turn]
            if ply >= 8 and band is not None:
                legal = sorted(board.legal_moves, key=chess.Move.uci)
                if len(legal) > 1:
                    group, entries = features(board, legal, ply)
                    rows.append((timestamp, game_id, speed, band, group, entries, move))
                else:
                    omitted["forced_decisions"] += 1
            board.push(move)
    return rows, dict(omitted)


class Design:
    def __init__(self, rows):
        group_features, move_features, group_to_row, move_to_row, move_to_group, targets = (
            [] for _ in range(6)
        )
        for row, (_, _, _, _, groups, entries, target) in enumerate(rows):
            mapping = {}
            for square, feature in groups.items():
                mapping[square] = len(group_features)
                group_features.append(feature)
                group_to_row.append(row)
            for move, feature in entries.items():
                if move == target:
                    targets.append(len(move_features))
                move_features.append(feature)
                move_to_row.append(row)
                move_to_group.append(mapping[move.to_square])
        self.group = np.asarray(group_features, dtype=np.float64)
        self.move = np.asarray(move_features, dtype=np.float64)
        self.group_row = np.asarray(group_to_row)
        self.move_row = np.asarray(move_to_row)
        self.move_group = np.asarray(move_to_group)
        self.targets = np.asarray(targets)
        self.target_group = self.move_group[self.targets]
        self.groups_per_row = np.bincount(self.group_row)
        self.moves_per_row = np.bincount(self.move_row)
        self.group_sizes = np.bincount(self.move_group)
        self.starts = np.r_[0, np.cumsum(self.moves_per_row)[:-1]]


def softmax(logits, indexes):
    probabilities = np.exp(logits)
    normalizer = np.bincount(indexes, weights=probabilities)
    return probabilities / normalizer[indexes], normalizer


def probabilities(data, group_score, move_score, hierarchy):
    if hierarchy:
        group, _ = softmax(group_score, data.group_row)
        conditional, _ = softmax(move_score, data.move_group)
        return group[data.move_group] * conditional, group, conditional
    flat, _ = softmax(group_score[data.move_group] + move_score, data.move_row)
    return flat, None, None


def evaluate(data, params, hierarchy, training=False):
    group_width = data.group.shape[1]
    group = np.einsum("ij,j->i", data.group, params[:group_width])
    move = np.einsum("ij,j->i", data.move, params[group_width:])
    pred, group_pred, conditional = probabilities(data, group, move, hierarchy)
    if training:
        if hierarchy:
            move_resid = conditional * group_indicator(data)
            group_resid = group_pred.copy()
        else:
            move_resid = pred.copy()
            group_resid = np.bincount(data.move_group, weights=pred)
        move_resid[data.targets] -= 1
        group_resid[data.target_group] -= 1
        group_grad = np.einsum("ij,i->j", data.group, group_resid)
        move_grad = np.einsum("ij,i->j", data.move, move_resid)
        return np.r_[group_grad, move_grad] / len(data.targets) + 0.002 * params
    best = np.maximum.reduceat(pred, data.starts)
    first = np.flatnonzero(pred == best[data.move_row])
    first_per_group = np.r_[True, np.diff(data.move_row[first]) != 0]
    top = first[first_per_group]
    return -np.log(pred[data.targets]), (top == data.targets).astype(np.float64)


def group_indicator(data):
    return data.move_group == data.target_group[data.move_row]


def fit(data, hierarchy):
    weights = np.zeros(data.group.shape[1] + data.move.shape[1])
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    started = perf_counter()
    for step in range(1, 81):
        grad = evaluate(data, weights, hierarchy, training=True)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        weights -= 0.12 * first / (1 - 0.9**step) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return weights, perf_counter() - started


def controls(data):
    toy = SimpleNamespace(
        move_row=np.array([0, 0, 0]), group_row=np.array([0, 0]), move_group=np.array([0, 0, 1]),
    )
    zeros = np.zeros(2), np.zeros(3)
    np.testing.assert_allclose(probabilities(toy, *zeros, False)[0], np.full(3, 1 / 3))
    np.testing.assert_allclose(probabilities(toy, *zeros, True)[0], [0.25, 0.25, 0.5])
    rng = np.random.default_rng(1660)
    group, move = rng.normal(size=len(data.group)), rng.normal(size=len(data.move))
    flat = probabilities(data, group, move, False)[0]
    _, child_sum = softmax(move, data.move_group)
    equivalent = probabilities(data, group + np.log(child_sum), move, True)[0]
    np.testing.assert_allclose(flat, equivalent, atol=1e-12)
    for hierarchy in (False, True):
        p = rng.normal(0, 0.1, data.group.shape[1] + data.move.shape[1])

        def objective(weights):
            return evaluate(data, weights, hierarchy)[0].mean() + 0.001 * np.sum(weights**2)

        direction = rng.normal(size=len(p))
        numerical = (objective(p + 1e-5 * direction) - objective(p - 1e-5 * direction)) / 2e-5
        analytical = evaluate(data, p, hierarchy, True) @ direction
        np.testing.assert_allclose(numerical, analytical, atol=1e-8)
    return {"distinct_uniform_priors_verified": True, "flat_equivalence_max_error": float(abs(flat - equivalent).max()), "both_gradients_checked": True}


def report_slice(metrics, groups, selected):
    result = {"decisions": int(selected.sum()), "games": len(set(groups[selected]))}
    if result["decisions"]:
        for model, values in metrics.items():
            result[model] = {"nll": float(values[0][selected].mean()), "top1": float(values[1][selected].mean())}
        for metric, index in [("nll", 0), ("top1", 1)]:
            delta = metrics["hierarchy"][index][selected] - metrics["flat"][index][selected]
            result["hierarchy_minus_flat_" + metric] = float(delta.mean())
            if result["games"] >= 8:
                result["paired_95_game_bootstrap_" + metric] = paired_interval(
                    delta, groups[selected], np.random.default_rng(1660),
                )
    return result


def arithmetic(data, hierarchy, training):
    g, m = len(data.group), len(data.move)
    routine = (2 * data.group.shape[1] - 1) * g + (2 * data.move.shape[1] - 1) * m
    routine += (2 * g + 3 * m) if hierarchy else 3 * m
    if training:
        routine += (2 * data.group.shape[1] + 1) * g + (2 * data.move.shape[1] + 1) * m
    return int(routine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    with args.pgn.open("rb") as binary:
        source_hash = hashlib.file_digest(binary, "sha256").hexdigest()
    with args.pgn.open(encoding="utf-8") as stream:
        selected, exclusions = select_games(stream)
        rows, replay_exclusions = replay(stream, selected)
    games = list(dict.fromkeys((row[0], row[1]) for row in rows))
    if len({timestamp for timestamp, _ in games}) < 2:
        parser.error("Selected games require at least two distinct UTC timestamps")
    threshold = games[len(games) * 4 // 5][0]
    split = next(index for index, row in enumerate(rows) if row[0] == threshold)
    train, heldout = Design(rows[:split]), Design(rows[split:])
    groups = np.array([row[1] for row in rows[split:]])
    speed = np.array([row[2] for row in rows[split:]])
    band = np.array([row[3] for row in rows[split:]])
    design_ready = perf_counter()
    control = controls(heldout)
    cpu_control = perf_counter() - design_ready
    first = Design(rows[split:split + 1])
    metrics = {}
    costs = {}
    for name, hierarchy in (("flat", False), ("hierarchy", True)):
        weights, fit_seconds = fit(train, hierarchy)
        metrics[name] = evaluate(heldout, weights, hierarchy)
        timer = []
        bulk_timer = []
        for _ in range(15):
            for dataset, timings in ((first, timer), (heldout, bulk_timer)):
                tick = perf_counter()
                evaluate(dataset, weights, hierarchy)
                timings.append(1e3 * (perf_counter() - tick))
        costs[name] = {
            "learned_parameters": len(weights), "train_seconds": fit_seconds,
            "cached_batch_one_median_ms": float(np.median(timer)),
            "cached_heldout_median_ms": float(np.median(bulk_timer)),
            "approx_training_fp_arithmetic_ops": arithmetic(train, hierarchy, True) * 80,
            "approx_inference_fp_arithmetic_ops_per_decision": arithmetic(heldout, hierarchy, False) / len(groups),
        }
    all_rows = np.ones(len(groups), dtype=bool)
    report = {
        "registration": REGISTRATION, "source_sha256": source_hash,
        "game_ids_by_split": {
            "train": [game_id for utc, game_id in games if utc < threshold],
            "heldout": [game_id for utc, game_id in games if utc >= threshold],
        },
        "utc_first_heldout_start": threshold.isoformat(), "header_exclusions": exclusions,
        "replay_exclusions": replay_exclusions, "retained_train_decisions": split,
        "train_candidate_moves": len(train.move), "train_candidate_destinations": len(train.group),
        "heldout_candidate_moves": len(heldout.move), "heldout_candidate_destinations": len(heldout.group),
        "controls": control, "heldout_all": report_slice(metrics, groups, all_rows),
        "heldout_primary": report_slice(metrics, groups, np.isin(band, PRIMARY_BAND_NAMES)),
        "heldout_secondary": report_slice(metrics, groups, np.isin(band, SECONDARY_BAND_NAMES)),
        "heldout_by_rating": {name: report_slice(metrics, groups, band == name) for name in BANDS},
        "heldout_by_speed": {name: report_slice(metrics, groups, speed == name) for name in TARGET_SPEEDS},
        "heldout_by_speed_and_rating": {
            pool: {name: report_slice(metrics, groups, (speed == pool) & (band == name)) for name in BANDS}
            for pool in TARGET_SPEEDS
        },
        "heldout_all_destinations_singleton": report_slice(metrics, groups, heldout.groups_per_row == heldout.moves_per_row),
        "heldout_at_least_one_multimove_destination": report_slice(metrics, groups, heldout.groups_per_row < heldout.moves_per_row),
        "costs": costs, "prep_seconds": design_ready - start, "control_seconds": cpu_control,
        "cost_scope": "CPU NumPy. FP estimate counts dense score, softmax arithmetic and gradient arithmetic. It excludes exp/log, optimizer bookkeeping, preparation, metric reductions and bootstrap. Timings exclude mask preparation in cached scoring.",
        "colab_cu": 0, "wall_seconds": perf_counter() - start,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
