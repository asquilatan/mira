"""Bounded CPU screen for whether generated replies improve human-move prediction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from subprocess import check_output
from time import perf_counter, process_time

import chess
import numpy as np

from destination_family_probe import features
from habit_probe import paired_interval
from mira.pgn_stream import compute_record_fingerprint, iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import replay_pgn_game
from mira.schema import PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS, classify_rating_band

CAP = 400
ROOT_WIDTH = 15
HEAD_WIDTH = ROOT_WIDTH + 5
STEPS = 80
SEED = 17
ARMS = ("endpoint", "uniform_reply", "policy_reply")
REGISTRATION = {
    "objective": "Policy-reply versus endpoint mean human-move NLL on primary August decisions",
    "secondary": "Uniform-reply control, secondary cohort, top-1 and paired 95% game bootstrap",
    "positive_signal": "Primary policy-minus-endpoint NLL interval entirely below zero; inspect policy-minus-uniform and top-1",
    "data": "July 1 2026 and August 1 2026 Lichess PGN prefixes",
    "split": "Median eligible July start timestamp separates root and correction fits, ties assigned to correction; August held out",
    "sampling": "Mixed-tier games assigned one eligible tier by game ID hash. Up to 400 lowest hash game IDs per split, speed and tier before replay, no refill. Choose lowest hashed eligible nonforced zero-based ply 16–79 using seed 17",
    "root": "15-feature shared board-only linear legal policy; also used after each frozen top-two root candidate",
    "corrections": {
        "shared": "20 learned weights each. Common 15 root candidate features. Frozen initial logits plus correction on top two candidates, followed by all-legal normalization.",
        "endpoint": "Extra inputs are pre-move destination enemy attackers, destination friendly attackers, origin enemy attackers, destination king distance, and current check.",
        "uniform_reply": "Uniform mean across all rule-legal replies of capture, recapture on candidate destination, check, normalized captured piece type, and terminal flag.",
        "policy_reply": "Same descriptors weighted by a temperature-one frozen shared reply policy on the child board. Terminal children use the same flag as the uniform arm.",
    },
    "fit": "80 fixed full-batch Adam steps, learning rate 0.12, zero initialization, 0.001 sum-of-squares regularizer",
    "intervals": "1,000 paired bootstrap draws clustered on games, seed 17; omitted below 8 games",
    "aggregation": "Unweighted decision average over selected games, with separate speed/rating bands",
    "limitations": "Development-only prefixes, board-only linear proxy, no clock, rating, position frequency, player profiles or external baseline inputs, no compact encoder or learned cheap reply update",
}


@dataclass
class Decision:
    game_id: str
    timestamp: int
    ply: int
    speed: str
    tier: str
    rating: int
    mover: str
    board: chess.Board
    target: chess.Move


@dataclass
class CandidateSet:
    root: np.ndarray
    selected: np.ndarray
    extras: dict
    reply_count: int


def hashed(value):
    return sha256(f"{SEED}:{value}".encode()).digest()


def read_headers(path, expected_date, seen_ids):
    games, exclusions = [], Counter()
    with open_pgn_stream(path) as source:
        for headers, movetext in iter_raw_pgn_games(source):
            exclusions["scanned"] += 1
            header = screen_headers(headers)
            if not header.eligible:
                exclusions[header.exclusion_reason.value] += 1
                continue
            if headers.get("UTCDate") != expected_date or not headers.get("UTCTime"):
                raise ValueError(f"Unexpected chronology in {path}")
            if header.game_id in seen_ids:
                exclusions["duplicate_game_id"] += 1
                continue
            seen_ids.add(header.game_id)
            if header.white_provisional or header.black_provisional:
                exclusions["provisional"] += 1
                continue
            tiers = sorted({rating_tier(elo) for elo in (header.white_elo, header.black_elo)} - {None})
            if not tiers:
                exclusions["unsupported_ratings"] += 1
                continue
            digest = hashed(header.game_id)
            tier = tiers[digest[-1] % len(tiers)]
            games.append((digest, header, tier, headers, movetext))
    return games, exclusions


def rating_tier(elo):
    if 2000 <= elo <= 3000:
        return "primary"
    if 0 < elo < 2000:
        return "secondary"
    return None


def sample_decisions(games, seen_records):
    cells = defaultdict(list)
    exclusions = Counter()
    for item in games:
        cells[item[1].speed, item[2]].append(item)
    rows = []
    for cell in sorted(cells):
        selected = sorted(cells[cell], key=lambda item: item[0])[:CAP]
        exclusions["above_cell_cap"] += len(cells[cell]) - len(selected)
        for _, header, tier, headers, movetext in selected:
            game = replay_pgn_game(headers, movetext, header)
            if game is None or game.result not in ("1-0", "0-1", "1/2-1/2"):
                exclusions["incomplete_or_invalid_replay"] += 1
                continue
            record = compute_record_fingerprint(headers, [move.san for move in game.moves])
            if record in seen_records:
                exclusions["duplicate_record"] += 1
                continue
            seen_records.add(record)
            board = chess.Board()
            best = None
            for ply, parsed in enumerate(game.moves[:80]):
                move = chess.Move.from_uci(parsed.uci)
                rating = header.white_elo if board.turn else header.black_elo
                if ply >= 16 and rating_tier(rating) == tier:
                    if board.legal_moves.count() >= 2:
                        key = hashed(f"{header.game_id}:{ply}")
                        if best is None or key < best[0]:
                            mover = header.white if board.turn else header.black
                            best = key, Decision(header.game_id, header.utc_timestamp, ply, header.speed,
                                                 tier, rating, mover, board.copy(stack=1), move)
                    else:
                        exclusions["forced_eligible_plies"] += 1
                board.push(move)
            if best is None:
                exclusions["no_eligible_sampled_ply"] += 1
            else:
                rows.append(best[1])
    return sorted(rows, key=lambda row: (row.timestamp, row.game_id)), dict(exclusions)


def legal_features(board, ply):
    legal = sorted(board.legal_moves, key=chess.Move.uci)
    groups, moves = features(board, legal, ply)
    matrix = np.array([groups[move.to_square] + moves[move] for move in legal], dtype=np.float32)
    return legal, matrix


def root_rows(decisions):
    entries = []
    for row in decisions:
        legal, matrix = legal_features(row.board, row.ply)
        entries.append((legal, matrix, legal.index(row.target)))
    return entries


def static_descriptor(board, move):
    dest = move.to_square
    enemy = not board.turn
    return [
        chess.popcount(board.attackers_mask(enemy, dest)) / 4,
        chess.popcount(board.attackers_mask(board.turn, dest)) / 4,
        chess.popcount(board.attackers_mask(enemy, move.from_square)) / 4,
        chess.square_distance(dest, board.king(enemy)) / 7,
        board.is_check(),
    ]


def child_descriptors(board, move, ply, weights, mode):
    with_move = board.copy(stack=1)
    with_move.push(move)
    if mode == "uniform_reply":
        legal = sorted(with_move.legal_moves, key=chess.Move.uci)
    else:
        legal, matrix = legal_features(with_move, ply + 1)
    if not legal:
        terminal = np.array([0, 0, 0, 0, 1], dtype=np.float32)
        return terminal, terminal, 0
    descriptors = []
    for reply in legal:
        capture = with_move.is_capture(reply)
        victim = with_move.piece_type_at(reply.to_square) or int(capture)
        capture_square = reply.to_square
        if with_move.is_en_passant(reply):
            capture_square += -8 if with_move.turn else 8
        descriptors.append([
            capture, capture and capture_square == move.to_square, with_move.gives_check(reply),
            victim / chess.KING, 0,
        ])
    descriptors = np.array(descriptors, dtype=np.float32)
    uniform = descriptors.mean(axis=0)
    if mode == "uniform_reply":
        return uniform, None, len(legal)
    probability = softmax(matrix @ weights)
    return uniform, probability @ descriptors, len(legal)


def candidates(row, legal, matrix, weights, mode="all"):
    logits = matrix @ weights
    selected = np.argsort(-logits, kind="stable")[:2]
    extras = {arm: [] for arm in ARMS}
    reply_count = 0
    for i in selected:
        move = legal[i]
        if mode in ("all", "endpoint"):
            extras["endpoint"].append(static_descriptor(row.board, move))
        if mode != "endpoint":
            uniform, policy, count = child_descriptors(row.board, move, row.ply, weights, mode)
            extras["uniform_reply"].append(uniform)
            extras["policy_reply"].append(policy)
            reply_count += count
    return CandidateSet(logits, selected, extras, reply_count)


def batch(entries, corrections=None, arm=None):
    size = len(entries)
    legal_width = max(len(matrix) for _, matrix, _ in entries)
    width = ROOT_WIDTH if corrections is None else HEAD_WIDTH
    inputs = np.zeros((size, legal_width, width), dtype=np.float32)
    offsets = np.full((size, legal_width), -np.inf, dtype=np.float32)
    targets = np.empty(size, dtype=np.intp)
    for i, (_, matrix, target) in enumerate(entries):
        targets[i] = target
        if corrections is None:
            inputs[i, :len(matrix)] = matrix
            offsets[i, :len(matrix)] = 0
        else:
            correction = corrections[i]
            selected = correction.selected
            inputs[i, selected, :ROOT_WIDTH] = matrix[selected]
            inputs[i, selected, ROOT_WIDTH:] = correction.extras[arm]
            offsets[i, :len(matrix)] = correction.root
    return inputs, offsets, targets


def scores(inputs, offsets, weights):
    return np.einsum("nld,d->nl", inputs, weights) + offsets


def softmax(logits):
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def fit(inputs, offsets, targets):
    weights = np.zeros(inputs.shape[-1], dtype=np.float32)
    momentum = np.zeros_like(weights)
    power = np.zeros_like(weights)
    rows = np.arange(len(targets))
    for step in range(1, STEPS + 1):
        error = softmax(scores(inputs, offsets, weights))
        error[rows, targets] -= 1
        gradient = np.einsum("nl,nld->d", error, inputs) / len(targets) + 0.002 * weights
        momentum = 0.9 * momentum + 0.1 * gradient
        power = 0.999 * power + 0.001 * np.square(gradient)
        weights -= 0.12 * (momentum / (1 - 0.9 ** step)) / (np.sqrt(power / (1 - 0.999 ** step)) + 1e-8)
    # Padded forward dot products and backward contractions, plus forward offsets.
    flops = STEPS * offsets.size * (4 * len(weights) - 1)
    return weights, flops


def evaluate(rows, entries, sets, heads):
    _, offsets, targets = batch(entries, sets, "endpoint")
    logits = {"root": offsets}
    for arm, weights in heads.items():
        inputs, offsets, _ = batch(entries, sets, arm)
        logits[arm] = scores(inputs, offsets, weights)
    winners = {arm: value.argmax(axis=1) for arm, value in logits.items()}
    correct = {arm: value == targets for arm, value in winners.items()}
    nll = {arm: -np.log(softmax(value)[np.arange(len(rows)), targets]) for arm, value in logits.items()}
    selected = np.stack([item.selected for item in sets])
    report = {}
    bands = (*SECONDARY_BAND_NAMES, *PRIMARY_BAND_NAMES)
    groups = {"all": np.ones(len(rows), dtype=bool)}
    for tier in ("primary", "secondary"):
        groups[tier] = np.array([row.tier == tier for row in rows])
    for band in bands:
        for speed in (None, *TARGET_SPEEDS):
            groups[f"{speed}/{band}" if speed else band] = np.array([
                classify_rating_band(row.rating) == band and (speed is None or row.speed == speed)
                for row in rows
            ])
    for group, mask in groups.items():
        sample = [row for row, keep in zip(rows, mask, strict=True) if keep]
        summary = {"games": len(sample)}
        report[group] = summary
        if not sample:
            continue
        ids = np.array([row.game_id for row in sample])
        summary.update({
            "distinct_movers": len({row.mover.lower() for row in sample}),
            "rating_range": [min(row.rating for row in sample), max(row.rating for row in sample)],
            "root_top2": float(np.mean(np.any(selected[mask] == targets[mask, None], axis=1))),
            "root_second_rank_fraction": float(np.mean(selected[mask, 1] == targets[mask])),
            "arms": {},
            "paired": {},
        })
        for arm in logits:
            outside_pair = ~np.any(selected[mask] == winners[arm][mask, None], axis=1)
            summary["arms"][arm] = {
                "nll": float(nll[arm][mask].mean()),
                "top1": float(correct[arm][mask].mean()),
                "fixes_from_root": int(sum(correct[arm][mask] & ~correct["root"][mask])),
                "spoils_from_root": int(sum(~correct[arm][mask] & correct["root"][mask])),
                "winner_outside_root_pair": int(sum(outside_pair)),
            }
        for arm, base in (("endpoint", "root"), ("uniform_reply", "endpoint"),
                          ("policy_reply", "endpoint"), ("policy_reply", "uniform_reply")):
            delta_nll = nll[arm][mask] - nll[base][mask]
            delta_top = correct[arm][mask].astype(float) - correct[base][mask]
            comparison = {"nll": float(delta_nll.mean()), "top1": float(delta_top.mean())}
            if len(sample) >= 8:
                comparison["nll_ci95"] = paired_interval(delta_nll, ids, np.random.default_rng(SEED))
                comparison["top1_ci95"] = paired_interval(delta_top, ids, np.random.default_rng(SEED))
            summary["paired"][f"{arm}_minus_{base}"] = comparison
    return report


def profile(rows, root, heads):
    sample = rows[:128]
    results = {}
    for arm in ("root", *ARMS):
        elapsed, flops, reply_legal = [], [], []
        for row in sample:
            start = perf_counter()
            legal, matrix = legal_features(row.board, row.ply)
            count = 0
            dot_flops = len(legal) * (2 * ROOT_WIDTH - 1)
            if arm == "root":
                probability = softmax(matrix @ root)
            else:
                work = candidates(row, legal, matrix, root, mode=arm)
                inputs = np.column_stack((matrix[work.selected], work.extras[arm]))
                work.root[work.selected] += inputs @ heads[arm]
                probability = softmax(work.root)
                dot_flops += 2 * (2 * HEAD_WIDTH)
                count = work.reply_count
                if arm == "uniform_reply":
                    dot_flops += 5 * count
                if arm == "policy_reply":
                    dot_flops += (2 * ROOT_WIDTH - 1 + 2 * 5) * count
            elapsed.append((perf_counter() - start) * 1000)
            flops.append(dot_flops)
            reply_legal.append(count)
            np.testing.assert_allclose(probability.sum(), 1, atol=1e-6)
        results[arm] = {
            "median_ms": float(np.median(elapsed)), "p95_ms": float(np.quantile(elapsed, 0.95)),
            "mean_legal_reply_count": float(np.mean(reply_legal)),
            "mean_scoring_flops": float(np.mean(flops)),
        }
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--july", type=Path, default=Path("data/pilot-2026-07.pgn"))
    parser.add_argument("--august", type=Path, default=Path("data/pilot-2026-08.pgn"))
    parser.add_argument("--output", type=Path, default=Path("reports/local-reply-screen.json"))
    args = parser.parse_args()
    print(json.dumps(REGISTRATION, indent=2), flush=True)
    start, cpu_start = perf_counter(), process_time()
    seen_ids, seen_records = set(), set()
    july, july_exclusions = read_headers(args.july, "2026.07.01", seen_ids)
    timestamps = sorted(item[1].utc_timestamp for item in july)
    cutoff = timestamps[len(timestamps) // 2]
    raw_root = [item for item in july if item[1].utc_timestamp < cutoff]
    raw_head = [item for item in july if item[1].utc_timestamp >= cutoff]
    training, root_exclusions = sample_decisions(raw_root, seen_records)
    correction, correction_exclusions = sample_decisions(raw_head, seen_records)
    after_replay = perf_counter()
    train_entries = root_rows(training)
    root, root_flops = fit(*batch(train_entries))
    correction_entries = root_rows(correction)
    correction_sets = [
        candidates(row, legal, matrix, root)
        for row, (legal, matrix, _) in zip(correction, correction_entries, strict=True)
    ]
    heads, head_flops = {}, {}
    for arm in ARMS:
        heads[arm], head_flops[arm] = fit(*batch(correction_entries, correction_sets, arm))
    after_fit = perf_counter()
    august, august_exclusions = read_headers(args.august, "2026.08.01", seen_ids)
    heldout, heldout_exclusions = sample_decisions(august, seen_records)
    if not max(row.timestamp for row in training) < min(row.timestamp for row in correction):
        raise ValueError("Root and correction date order violated")
    if not max(row.timestamp for row in correction) < min(row.timestamp for row in heldout):
        raise ValueError("Correction and held-out date order violated")
    heldout_entries = root_rows(heldout)
    heldout_sets = [
        candidates(row, legal, matrix, root)
        for row, (legal, matrix, _) in zip(heldout, heldout_entries, strict=True)
    ]
    metrics = evaluate(heldout, heldout_entries, heldout_sets, heads)
    after_evaluate = perf_counter()
    timings = profile(heldout, root, heads)
    report = {
        "registration": REGISTRATION,
        "revision": {
            "base_git_head": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "experiment_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "root_weights_sha256": sha256(root.tobytes()).hexdigest(),
            "head_weights_sha256": {arm: sha256(weight.tobytes()).hexdigest() for arm, weight in heads.items()},
        },
        "data": {
            "july": fingerprint(args.july), "august": fingerprint(args.august),
            "july_header_exclusions": dict(july_exclusions), "august_header_exclusions": dict(august_exclusions),
            "root_fit": manifest(training, root_exclusions), "correction_fit": manifest(correction, correction_exclusions),
            "heldout": manifest(heldout, heldout_exclusions), "july_cutoff_unix_utc": cutoff,
        },
        "metrics": metrics,
        "compute": {
            "platform": platform.platform(), "cpu": platform.processor(), "numpy": np.__version__,
            "deployed_params": {"root": len(root), **{arm: len(root) + len(heads[arm]) for arm in ARMS}},
            "training_fit_flops": {"root": root_flops, **head_flops},
            "scoring_and_reply_pool_flops": {
                "training_features": feature_flops(correction_entries, correction_sets),
                "heldout": feature_flops(heldout_entries, heldout_sets, include_head_scores=True),
                "profile": 128 * sum(result["mean_scoring_flops"] for result in timings.values()),
            },
            "flop_scope": "Float32 dot products, correction adds and reply mean/pooling contractions. Fit uses padded forward and gradient contractions and offset adds. Excludes optimizer and normalization, chess feature arithmetic and interval calculations.",
            "wall_seconds": perf_counter() - start, "cpu_seconds": process_time() - cpu_start, "colab_cu": 0,
            "july_scan_and_replay_seconds": after_replay - start,
            "july_feature_generation_and_fit_seconds": after_fit - after_replay,
            "august_scan_replay_scoring_and_bootstrap_seconds": after_evaluate - after_fit,
            "batch_one_profile": {
                "inputs": "First 128 held-out positions, in-memory boards",
                "scope": "From reconstructed board through legal generation and normalization, including generated replies; PGN parsing measured separately",
                "arms": timings,
            },
        },
        "unavailable": ["Maia-3", "Allie 2.1", "MARVIN", "timing", "professional style"],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def feature_flops(entries, sets, include_head_scores=False):
    roots = sum(len(matrix) for _, matrix, _ in entries)
    replies = sum(item.reply_count for item in sets)
    head_scoring = 3 * len(entries) * 2 * (2 * HEAD_WIDTH) if include_head_scores else 0
    return roots * (2 * ROOT_WIDTH - 1) + replies * (2 * ROOT_WIDTH - 1 + 3 * 5) + head_scoring


def fingerprint(path):
    with path.open("rb") as source:
        return {"path": str(path), "sha256": file_digest(source, "sha256").hexdigest()}


def manifest(rows, exclusions):
    digest = sha256()
    for row in rows:
        digest.update(f"{row.game_id}:{row.ply}\n".encode())
    return {
        "games": len(rows), "ids_and_plies_sha256": digest.hexdigest(), "exclusions": exclusions,
        "timestamp_range_utc": [rows[0].timestamp, rows[-1].timestamp],
        "speed_and_tier": dict(Counter(f"{row.speed}/{row.tier}" for row in rows)),
    }


if __name__ == "__main__":
    main()
