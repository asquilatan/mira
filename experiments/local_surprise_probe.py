"""Test train-only region description-length deltas on developmental Lichess PGNs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter, process_time

import chess
import chess.pgn
import numpy as np

from habit_probe import paired_interval
from mira.schema import (
    PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS, classify_rating_band,
    classify_speed_from_tc, parse_time_control,
)


BANDS = SECONDARY_BAND_NAMES + PRIMARY_BAND_NAMES
GROUPS = ("horizontal", "vertical", "own_king", "opponent_king")
ALPHABET = 14
PATTERNS = ALPHABET**3
TABLE_SIZE = len(GROUPS) * PATTERNS
PATTERN_SCALE = 16
SMOOTHING = 0.5
STEPS = 50
RATE = 0.025
L2 = 0.003
SEED = 1660
MODELS = ("compact", "signed_choice", "direct", "direct_surprise")
REGISTRATION = {
    "data": "Verified August prefix, then independent July prefix only on gate; no October or named baseline comparison.",
    "eligibility": "Standard initial position, rated event agrees with clock-derived blitz/rapid/classical, no BOT title, valid mover ID and Lichess pool rating 1–3000.",
    "sample": "Union of lowest 32 SHA256 game IDs per speed/rating cell. Up to 12 eligible plies per game by lowest SHA256 of game ID, ply and seed 1660. Ply >=8 and at least two legal moves.",
    "split": "First 80% of selected game starts for fitting, UTC ties to later 20%. No cross-month warm start or tuning. Played targets are not used to fit the region distribution.",
    "regions": "All 96 length-three rank/file segments and four three-square cardinal rays rooted on each king. Encode mover-relative color and rank orientation, with edge padding; empirical joint categorical distributions per group, additive smoothing 0.5.",
    "models": "Compact legal linear base; add a tied signed pattern table learned from move choices; add independent before/after pattern tables learned from choices (direct); or add four signed description-length features to the same direct scorer. One legal softmax for each.",
    "fit": "50 full-batch Adam updates, zero initialization, learning rate 0.025, L2 penalty 0.003 times squared norm. All region features divided by 16. No tuned settings.",
    "metrics": "Primary 2000–3000 move-weighted top-1 and natural-log NLL; UCI tie break. Include fixes/spoils versus direct, 1000 paired game-bootstrap draws (seed 1660) where at least eight games; report all speed/rating cells.",
    "replication_gate": "Replicate if August primary direct_surprise minus direct NLL has paired 95% upper bound strictly below zero and top-1 point difference is nonnegative.",
}

MANIFESTS = {
    "2026-08": Path("benchmark/manifest/local-pilot-2026-08.json"),
    "2026-07": Path("benchmark/manifest/local-replication-2026-07.json"),
}


@dataclass(frozen=True)
class Game:
    start: datetime
    game_id: str
    offset: int
    speed: str
    sides: dict


@dataclass
class Row:
    game: Game
    ply: int
    player: str
    rating: int
    band: str
    features: np.ndarray
    target: int
    root_patterns: np.ndarray
    before: list[list[int]]
    after: list[list[int]]


def sha(value):
    return hashlib.sha256(value.encode()).digest()


def select_games(stream, month):
    cells = defaultdict(list)
    games = []
    seen = set()
    stats = Counter()
    while True:
        offset = stream.tell()
        headers = chess.pgn.read_headers(stream)
        if headers is None:
            break
        stats["scanned"] += 1
        match = re.fullmatch(r"https://lichess\.org/([A-Za-z0-9]{8})", headers.get("Site", ""))
        if not match:
            stats["invalid_game_id"] += 1
            continue
        game_id = match.group(1)
        if game_id in seen:
            stats["duplicate_game_id"] += 1
            continue
        seen.add(game_id)
        if headers.get("UTCDate") != month.replace("-", ".") + ".01":
            raise ValueError(f"Unexpected archive date for game {game_id}")
        event = headers.get("Event", "").lower().split()
        control = parse_time_control(headers.get("TimeControl", ""))
        if not control or len(event) < 2 or event[0] != "rated":
            stats["unrated_or_missing_control"] += 1
            continue
        speed = classify_speed_from_tc(*control)
        if speed not in TARGET_SPEEDS or speed != event[1]:
            stats["non_target_or_conflicting_speed"] += 1
            continue
        if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
            stats["known_bot"] += 1
            continue
        if headers.get("Variant", "Standard") != "Standard" or headers.get("FEN", chess.STARTING_FEN) != chess.STARTING_FEN:
            stats["nonstandard"] += 1
            continue
        sides = {}
        for color, name in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
            player = headers.get(name, "").lower()
            rating = headers.get(name + "Elo", "")
            if player not in ("", "?") and rating.isdecimal() and 0 < int(rating) <= 3000:
                sides[color] = (player, int(rating), classify_rating_band(int(rating)))
            else:
                stats["unsupported_mover_sides"] += 1
        if not sides:
            stats["no_supported_side"] += 1
            continue
        try:
            start = datetime.strptime(headers["UTCDate"] + " " + headers["UTCTime"], "%Y.%m.%d %H:%M:%S")
        except (KeyError, ValueError):
            stats["missing_or_invalid_utc_time"] += 1
            continue
        games.append(Game(start, game_id, offset, speed, sides))
        digest = sha(game_id)
        for band in {side[2] for side in sides.values()}:
            cells[speed, band].append((digest, game_id))
    selected = {game_id for cell in cells.values() for _, game_id in sorted(cell)[:32]}
    eligible = {speed: {band: len(cells[speed, band]) for band in BANDS} for speed in TARGET_SPEEDS}
    return sorted((game for game in games if game.game_id in selected), key=lambda game: (game.start, game.game_id)), dict(stats), eligible


FIXED = tuple(
    (group, tuple(chess.square(file + step * df, rank + step * dr) for step in range(3)))
    for group, (df, dr) in enumerate(((1, 0), (0, 1)))
    for rank in range(8 - 2 * dr) for file in range(8 - 2 * df)
)
FIXED_BY_SQUARE = tuple(
    tuple(index for index, (_, region) in enumerate(FIXED) if square in region)
    for square in chess.SQUARES
)


def king_regions(own, opponent):
    for group, king in ((2, own), (3, opponent)):
        file, rank = chess.square_file(king), chess.square_rank(king)
        for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            region = [king]
            for distance in (1, 2):
                x, y = file + distance * df, rank + distance * dr
                region.append(chess.square(x, y) if 0 <= x < 8 and 0 <= y < 8 else 64)
            yield group, region


def code(symbols, group, region):
    a, b, c = region
    return group * PATTERNS + (symbols[a] * ALPHABET + symbols[b]) * ALPHABET + symbols[c]


def symbol(piece, mover):
    return piece.piece_type + (0 if piece.color == mover else 6) if piece else 0


def root_regions(board):
    mover = board.turn
    flip = 0 if mover else 56
    symbols = [0] * 64 + [13]
    for square, piece in board.piece_map().items():
        symbols[square ^ flip] = symbol(piece, mover)
    regions = tuple(king_regions(board.king(mover) ^ flip, board.king(not mover) ^ flip))
    fixed = [code(symbols, *region) for region in FIXED]
    kings = [code(symbols, *region) for region in regions]
    return symbols, fixed, kings


def piece_masks(board):
    return (board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
            board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)


def candidate_regions(board, masks, symbols, fixed, kings, mover):
    flip = 0 if mover else 56
    changed = 0
    for old, new in zip(masks, piece_masks(board), strict=True):
        changed |= old ^ new
    child = symbols.copy()
    affected = set()
    for square in chess.scan_forward(changed):
        relative = square ^ flip
        child[relative] = symbol(board.piece_at(square), mover)
        affected.update(FIXED_BY_SQUARE[relative])
    impacted = sorted(affected)
    dynamic = king_regions(board.king(mover) ^ flip, board.king(not mover) ^ flip)
    before = [fixed[index] for index in impacted] + kings
    after = [code(child, *FIXED[index]) for index in impacted] + [code(child, *region) for region in dynamic]
    return before, after


def extract(board, legal, ply, rating, speed, with_regions=True):
    mover = board.turn
    flip = 0 if mover else 56
    recent = board.peek().to_square
    in_check = board.is_check()
    if with_regions:
        symbols, fixed, kings = root_regions(board)
        masks = piece_masks(board)
    before, after, base = [], [], []
    for move in legal:
        origin, dest = move.from_square, move.to_square
        piece = board.piece_type_at(origin)
        victim = board.piece_type_at(dest) or (chess.PAWN if board.is_en_passant(move) else 0)
        capture = bool(victim)
        castle = board.is_castling(move)
        distance = chess.square_distance(origin, dest) / 7
        relative_rank = chess.square_rank(dest ^ flip) / 7
        file = chess.square_file(dest)
        central = 1 - (abs(file - 3.5) + abs(chess.square_rank(dest) - 3.5)) / 7
        development = piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(origin ^ flip) == 0
        board.push(move)
        check = board.is_check()
        if with_regions:
            old, new = candidate_regions(board, masks, symbols, fixed, kings, mover)
            before.append(old)
            after.append(new)
        board.pop()
        base.append([
            capture, capture and dest == recent, check, castle, bool(move.promotion),
            distance, relative_rank, central, development, (victim - piece) / 6 * capture,
            *(piece == kind for kind in chess.PIECE_TYPES),
            capture * rating / 3000, capture * in_check, central * min(ply / 80, 1),
            *(capture and speed == pool for pool in TARGET_SPEEDS),
        ])
    patterns = np.array(fixed + kings, dtype=np.int32) if with_regions else None
    return np.array(base, dtype=np.float64), patterns, before, after


def replay(stream, games):
    rows, stats, examples = [], Counter(), []
    for metadata in games:
        stream.seek(metadata.offset)
        game = chess.pgn.read_game(stream)
        if game is None or game.errors:
            stats["invalid_replay_games"] += 1
            continue
        # Determine eligible plies without looking at the candidate scores or played labels.
        board = game.board()
        played = list(game.mainline_moves())
        eligible = []
        for ply, move in enumerate(played):
            if ply >= 8 and board.turn in metadata.sides:
                if board.legal_moves.count() > 1:
                    eligible.append((sha(f"{metadata.game_id}:{ply}:{SEED}"), ply))
                else:
                    stats["forced_decisions"] += 1
            board.push(move)
        plies = {ply for _, ply in sorted(eligible)[:12]}
        stats["eligible_unsampled_plies"] += len(eligible) - len(plies)
        if not plies:
            stats["games_without_sampled_plies"] += 1
            continue
        first_ply = min(plies)
        board = game.board()
        for ply, move in enumerate(played):
            if ply in plies:
                player, rating, band = metadata.sides[board.turn]
                legal = sorted(board.legal_moves, key=chess.Move.uci)
                if len(examples) < 24 and ply == first_ply:
                    examples.append((board.copy(), ply, rating, metadata.speed))
                features, patterns, before, after = extract(board, legal, ply, rating, metadata.speed)
                rows.append(Row(metadata, ply, player, rating, band, features, legal.index(move), patterns, before, after))
            board.push(move)
    return rows, dict(stats), examples


class Panel:
    def __init__(self, rows, nats):
        self.base = np.concatenate([row.features for row in rows])
        sizes = np.array([len(row.features) for row in rows])
        self.starts = np.r_[0, np.cumsum(sizes)[:-1]]
        self.move_row = np.repeat(np.arange(len(rows)), sizes)
        self.targets = self.starts + np.array([row.target for row in rows])
        self.before = np.array([token for row in rows for move in row.before for token in move], dtype=np.int32)
        self.after = np.array([token for row in rows for move in row.after for token in move], dtype=np.int32)
        token_counts = [len(move) for row in rows for move in row.before]
        self.token_move = np.repeat(np.arange(len(self.base)), token_counts) if token_counts else np.empty(0, dtype=int)
        if nats is not None:
            groups = self.before // PATTERNS
            np.testing.assert_array_equal(groups, self.after // PATTERNS)
            grouped_moves = self.token_move * len(GROUPS) + groups
            delta = nats[self.after] - nats[self.before]
            self.surprise = np.bincount(grouped_moves, delta, minlength=len(self.base) * len(GROUPS))
            self.surprise = self.surprise.reshape(-1, len(GROUPS)) / PATTERN_SCALE


def prior(rows):
    tokens = np.concatenate([row.root_patterns for row in rows])
    counts = np.bincount(tokens, minlength=TABLE_SIZE).reshape(len(GROUPS), PATTERNS)
    smoothed = counts + SMOOTHING
    probabilities = smoothed / smoothed.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(len(GROUPS)))
    return counts, -np.log(probabilities).ravel()


def dimensions(data, model):
    base = data.base.shape[1]
    if model == "compact":
        return base
    if model == "signed_choice":
        return base + TABLE_SIZE
    return base + 2 * TABLE_SIZE + (len(GROUPS) if model == "direct_surprise" else 0)


def evaluate(data, weights, model, gradient=False):
    width = data.base.shape[1]
    logits = np.einsum("ij,j->i", data.base, weights[:width])
    if model != "compact":
        before_scores = weights[width:width + TABLE_SIZE][data.before]
        if model == "signed_choice":
            token_scores = weights[width:][data.after] - before_scores
        else:
            token_scores = before_scores + weights[width + TABLE_SIZE:width + 2 * TABLE_SIZE][data.after]
        logits += np.bincount(data.token_move, token_scores, minlength=len(logits)) / PATTERN_SCALE
    if model == "direct_surprise":
        logits += np.einsum("ij,j->i", data.surprise, weights[-len(GROUPS):])
    maximum = np.maximum.reduceat(logits, data.starts)
    centered = logits - maximum[data.move_row]
    exp = np.exp(centered)
    denominator = np.add.reduceat(exp, data.starts)
    if not gradient:
        top = np.flatnonzero(centered == 0)
        top = top[np.r_[True, np.diff(data.move_row[top]) > 0]]
        return np.log(denominator) - centered[data.targets], (top == data.targets).astype(np.float64)
    error = exp / denominator[data.move_row]
    error[data.targets] -= 1
    grad = [np.einsum("ij,i->j", data.base, error)]
    if model != "compact":
        residual = error[data.token_move] / PATTERN_SCALE
        before = np.bincount(data.before, residual, minlength=TABLE_SIZE)
        after = np.bincount(data.after, residual, minlength=TABLE_SIZE)
        grad.extend((after - before,) if model == "signed_choice" else (before, after))
    if model == "direct_surprise":
        grad.append(np.einsum("ij,i->j", data.surprise, error))
    return np.concatenate(grad) / len(data.targets) + 2 * L2 * weights


def fit(data, model):
    weights = np.zeros(dimensions(data, model))
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    for step in range(1, STEPS + 1):
        grad = evaluate(data, weights, model, gradient=True)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        weights -= RATE * first / (1 - 0.9**step) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return weights

def verify_regions():
    cases = (
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ("e1g1", "e1c1")),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ("e8g8", "e8c8")),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", ("e5d6",)),
        ("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", ("e4d3",)),
        ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", ("a7b8n", "a7a8q")),
        ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", ("a2b1n", "a2a1q")),
        ("4k3/8/8/8/8/8/4p3/4K3 w - - 0 1", ("e1e2",)),
    )
    checked = 0
    for fen, moves in cases:
        board = chess.Board(fen)
        mover = board.turn
        symbols, fixed, kings = root_regions(board)
        masks = piece_masks(board)
        for uci in moves:
            move = chess.Move.from_uci(uci)
            assert move in board.legal_moves
            board.push(move)
            before, after = candidate_regions(board, masks, symbols, fixed, kings, mover)
            fresh = board.copy(stack=False)
            fresh.turn = mover
            _, child_fixed, child_kings = root_regions(fresh)
            incremental = Counter(after)
            incremental.subtract(before)
            full = Counter(child_fixed + child_kings)
            full.subtract(fixed + kings)
            assert incremental == full, uci
            assert board.pop() == move and board.fen() == fen
            checked += 1
    return checked


def verify_models(data):
    rng = np.random.default_rng(SEED)
    for model in MODELS:
        shape = dimensions(data, model)
        weights = rng.normal(0, 0.025, shape)
        direction = rng.normal(size=shape)

        def objective(parameters):
            nll, _ = evaluate(data, parameters, model)
            return nll.mean() + L2 * (parameters @ parameters)

        step = 1e-5
        numerical = (objective(weights + step * direction) - objective(weights - step * direction)) / (2 * step)
        analytical = evaluate(data, weights, model, gradient=True) @ direction
        np.testing.assert_allclose(numerical, analytical, atol=1e-8)


def arithmetic(data, model, training):
    """Estimate ordinary FP arithmetic, counting reductions and optimizer updates."""
    moves, width = data.base.shape
    tokens = len(data.before) if model != "compact" else 0
    extra = len(GROUPS) if model == "direct_surprise" else 0
    weights = dimensions(data, model)
    forward = (2 * (width + extra) + 2) * moves + 2 * tokens
    if not training:
        return forward + (2 * tokens + extra * moves if extra else 0)
    gradient = (2 * (width + extra) + 1) * moves + 2 * tokens
    if model == "signed_choice":
        gradient += TABLE_SIZE
    return (forward + gradient + 16 * weights) * STEPS


def measure_batch_one(example, model, nats, weights):
    from types import SimpleNamespace

    timers = []
    for board, ply, rating, speed in example:
        start = perf_counter()
        legal = sorted(board.legal_moves, key=chess.Move.uci)
        base, _, before, after = extract(board, legal, ply, rating, speed, model != "compact")
        row = SimpleNamespace(features=base, target=0, before=before, after=after)
        evaluate(Panel([row], nats if model == "direct_surprise" else None), weights, model)
        timers.append(1000 * (perf_counter() - start))
    return {
        "sample_positions": len(example),
        "median_ms": float(np.median(timers)),
        "p90_ms": float(np.quantile(timers, 0.9)),
    }


def summarize(metrics, rows, mask):
    selected = [row for row, keep in zip(rows, mask, strict=True) if keep]
    game_ids = np.array([row.game.game_id for row in selected])
    result = {
        "decisions": len(selected),
        "games": len(set(game_ids)),
        "distinct_movers": len({row.player for row in selected}),
    }
    if not selected:
        return result
    result["observed_rating_range"] = [min(row.rating for row in selected), max(row.rating for row in selected)]
    for name, (losses, correct) in metrics.items():
        result[name] = {"nll": float(losses[mask].mean()), "top1": float(correct[mask].mean())}
        if name == "direct":
            continue
        nll_delta = losses[mask] - metrics["direct"][0][mask]
        top_delta = correct[mask] - metrics["direct"][1][mask]
        comparison = {
            "nll": float(nll_delta.mean()), "top1": float(top_delta.mean()),
            "fixes": int(np.count_nonzero(top_delta == 1)), "spoils": int(np.count_nonzero(top_delta == -1)),
        }
        if result["games"] >= 8:
            for metric, values in (("nll", nll_delta), ("top1", top_delta)):
                comparison[f"paired_95_game_bootstrap_{metric}"] = paired_interval(
                    values, game_ids, np.random.default_rng(SEED),
                )
        result[name + "_minus_direct"] = comparison
    return result


def fingerprint(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def run_month(month, special_cases):
    clock, cpu = perf_counter(), process_time()
    manifest_path = MANIFESTS[month]
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    pgn_path = Path(source["local_pgn"])
    with pgn_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["pgn_sha256"]:
        raise ValueError(f"Source fingerprint differs from {manifest_path}")
    with pgn_path.open(encoding="utf-8") as stream:
        games, headers, eligible = select_games(stream, month)
        threshold = games[4 * len(games) // 5].start
        train_games = [game for game in games if game.start < threshold]
        test_games = [game for game in games if game.start >= threshold]
        assert train_games and test_games
        assert not ({game.game_id for game in train_games} & {game.game_id for game in test_games})
        header_seconds = perf_counter() - clock
        train_rows, train_omitted, _ = replay(stream, train_games)
        test_rows, test_omitted, profile_examples = replay(stream, test_games)
    replay_seconds = perf_counter() - clock - header_seconds
    tick = perf_counter()
    counts, nats = prior(train_rows)
    prior_seconds = perf_counter() - tick
    train, test = Panel(train_rows, nats), Panel(test_rows, nats)
    small = Panel(train_rows[:3], nats)
    verify_models(small)
    prep_seconds = perf_counter() - clock
    costs, metrics = {}, {}
    for name in MODELS:
        tick = perf_counter()
        weights = fit(train, name)
        fit_seconds = perf_counter() - tick
        tick = perf_counter()
        metrics[name] = evaluate(test, weights, name)
        score_seconds = perf_counter() - tick
        assert np.isfinite(metrics[name][0]).all()
        frozen_size = TABLE_SIZE if name == "direct_surprise" else 0
        deployed = len(weights) + frozen_size
        costs[name] = {
            "choice_trained_parameters": len(weights),
            "choice_nonzero_parameters": int(np.count_nonzero(weights)),
            "frozen_prior_parameters": frozen_size,
            "deployed_parameters": deployed,
            "float64_bytes": 8 * deployed,
            "weights_sha256": fingerprint(weights),
            "choice_fit_seconds": fit_seconds,
            "cached_panel_eval_seconds": score_seconds,
            "warm_batch_one_features_through_score": measure_batch_one(profile_examples, name, nats, weights),
            "estimated_training_fp_arithmetic": arithmetic(train, name, training=True),
            "estimated_heldout_fp_arithmetic": arithmetic(test, name, training=False),
            "estimated_inference_fp_arithmetic_per_decision": arithmetic(test, name, training=False) / len(test_rows),
        }
    bands = np.array([row.band for row in test_rows])
    speeds = np.array([row.game.speed for row in test_rows])
    report = {
        "source_manifest": str(manifest_path.as_posix()),
        "source_sha256": digest,
        "game_ids_by_split": {
            "train": [game.game_id for game in train_games],
            "heldout": [game.game_id for game in test_games],
        },
        "decision_manifest_sha256": {
            name: hashlib.sha256("".join(f"{row.game.game_id}:{row.ply}\n" for row in rows).encode()).hexdigest()
            for name, rows in (("train", train_rows), ("heldout", test_rows))
        },
        "first_heldout_utc_start": threshold.isoformat(),
        "header_exclusions": headers,
        "eligible_header_games_by_speed_rating": eligible,
        "replay_exclusions": {"train": train_omitted, "heldout": test_omitted},
        "train_decisions": len(train_rows),
        "train_candidates": len(train.base),
        "heldout_candidates": len(test.base),
        "integer_prior_updates": int(counts.sum()),
        "prior_table": {
            "fit_seconds": prior_seconds,
            "table_sha256": fingerprint(nats),
            "legal_region_slots_per_board": len(FIXED) + 8,
            "allocated_entries_per_group": PATTERNS,
            "observed_entries_by_group": dict(zip(GROUPS, np.count_nonzero(counts, axis=1).tolist(), strict=True)),
            "training_distinct_before_entries": int(len(np.unique(train.before))),
            "training_distinct_after_entries": int(len(np.unique(train.after))),
            "heldout_before_tokens_with_observed_prior_fraction": float(np.mean(counts.ravel()[test.before] > 0)),
            "heldout_after_tokens_with_observed_prior_fraction": float(np.mean(counts.ravel()[test.after] > 0)),
        },
        "heldout_all": summarize(metrics, test_rows, np.ones(len(test_rows), dtype=bool)),
        "heldout_primary": summarize(metrics, test_rows, np.isin(bands, PRIMARY_BAND_NAMES)),
        "heldout_secondary": summarize(metrics, test_rows, np.isin(bands, SECONDARY_BAND_NAMES)),
        "heldout_by_rating": {band: summarize(metrics, test_rows, bands == band) for band in BANDS},
        "heldout_by_speed": {speed: summarize(metrics, test_rows, speeds == speed) for speed in TARGET_SPEEDS},
        "heldout_by_speed_rating": {
            speed: {band: summarize(metrics, test_rows, (speeds == speed) & (bands == band)) for band in BANDS}
            for speed in TARGET_SPEEDS
        },
        "verification": {"exact_edit_cases_checked": special_cases, "normalized_categoricals": True, "all_four_gradients_checked": True},
        "model_costs": costs,
        "header_and_hash_seconds": header_seconds,
        "replay_and_candidate_extraction_seconds": replay_seconds,
        "total_prep_seconds": prep_seconds,
        "wall_seconds": perf_counter() - clock,
        "process_cpu_seconds": process_time() - cpu,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clock = perf_counter()
    special_cases = verify_regions()
    august = run_month("2026-08", special_cases)
    comparison = august["heldout_primary"]["direct_surprise_minus_direct"]
    gate = comparison["paired_95_game_bootstrap_nll"][1] < 0 and comparison["top1"] >= 0
    replication = run_month("2026-07", special_cases) if gate else None
    if replication:
        all_ids = lambda report: set(report["game_ids_by_split"]["train"] + report["game_ids_by_split"]["heldout"])
        assert not all_ids(august) & all_ids(replication)
    report = {
        "registration": REGISTRATION,
        "base_git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
        "august": august,
        "replication_gate_passed": gate,
        "july": replication,
        "limitations": [
            "Exploratory rate-balanced prefix selection and move-weighted scoring. Same-day start times are only a coarse chronological split, and players can recur across games.",
            "No Maia-3, Allie 2.1 or MARVIN measurements, neural board encoder, clock conditioning, opponent rolls or final benchmark.",
            "The four surprise features are exactly representable by the direct additive tables. Any gain measures train-only position counts as a fixed basis and the resulting regularization/optimization bias, not more expressive logits.",
            "The direct tables share only region family and pattern, with no nonlinear interaction; impossible and unseen categorical entries consume allocated storage but are not independent evidence.",
            "BOT-title exclusions cannot verify the status of accounts without the title. Small cells are descriptive; intervals omit slices with fewer than eight games and do not account for recurring movers.",
        ],
        "cost_scope": "Local CPU float64. Arithmetic estimates include score, softmax arithmetic, choice gradients and Adam, and exclude exp/log/sqrt, categorical smoothing, bootstrap and reporting. Categorical counting and board operations are mostly integer; prep wall time includes them. Warm batch-one timing takes a replayed board and includes legal move generation, feature extraction, table scoring, the legal normalizer and metric reduction.",
        "colab_cu": 0,
        "session_wall_seconds": perf_counter() - clock,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
