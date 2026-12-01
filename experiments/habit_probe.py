"""Run the local GTX/OpenCL habit probe with Python, NumPy and python-chess."""

import argparse
import ctypes as ct
from contextlib import ExitStack
from datetime import datetime, date
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import chess
import chess.pgn
import numpy as np
from mira.schema import TARGET_SPEEDS, classify_rating_band, classify_speed_from_tc, parse_time_control


HABITS = 7
CONTEXTS = 4
MOVES = 218
BITS = 1 << np.arange(HABITS)


class OpenCL:
    def __init__(self, resources):
        dll = ct.WinDLL("OpenCL.dll")
        ptr, uint, integer, size, flags = ct.c_void_p, ct.c_uint, ct.c_int, ct.c_size_t, ct.c_uint64
        self.ptr = ptr
        self.resources = resources
        signatures = {
            "clGetPlatformIDs": (integer, uint, ptr, ptr),
            "clGetDeviceIDs": (integer, ptr, flags, uint, ptr, ptr),
            "clGetDeviceInfo": (integer, ptr, uint, size, ptr, ptr),
            "clCreateContext": (ptr, ptr, uint, ptr, ptr, ptr, ptr),
            "clCreateCommandQueue": (ptr, ptr, ptr, flags, ptr),
            "clCreateProgramWithSource": (ptr, ptr, uint, ptr, ptr, ptr),
            "clBuildProgram": (integer, ptr, uint, ptr, ptr, ptr, ptr),
            "clGetProgramBuildInfo": (integer, ptr, ptr, uint, size, ptr, ptr),
            "clCreateKernel": (ptr, ptr, ptr, ptr),
            "clCreateBuffer": (ptr, ptr, flags, size, ptr, ptr),
            "clEnqueueWriteBuffer": (integer, ptr, ptr, uint, size, size, ptr, uint, ptr, ptr),
            "clEnqueueReadBuffer": (integer, ptr, ptr, uint, size, size, ptr, uint, ptr, ptr),
            "clSetKernelArg": (integer, ptr, uint, size, ptr),
            "clEnqueueNDRangeKernel": (integer, ptr, ptr, uint, ptr, ptr, ptr, uint, ptr, ptr),
            "clReleaseContext": (integer, ptr),
            "clReleaseCommandQueue": (integer, ptr),
            "clReleaseProgram": (integer, ptr),
            "clReleaseKernel": (integer, ptr),
            "clReleaseMemObject": (integer, ptr),
        }
        for name, (restype, *argtypes) in signatures.items():
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = restype, argtypes
            setattr(self, name, fn)

        count = uint()
        self.check(self.clGetPlatformIDs(0, None, ct.byref(count)), "platform count")
        platforms = (ptr * count.value)()
        self.check(self.clGetPlatformIDs(len(platforms), platforms, None), "platform list")
        self.device = ptr()
        for platform in platforms:
            if self.clGetDeviceIDs(platform, 4, 1, ct.byref(self.device), None) == 0:
                break
        if not self.device:
            raise RuntimeError("OpenCL found no GPU")

        device_name = ct.create_string_buffer(256)
        self.check(self.clGetDeviceInfo(self.device, 0x102B, len(device_name), device_name, None), "name")
        self.name = device_name.value.decode()
        self.context = self.create("Context", None, 1, ct.byref(self.device), None, None)
        self.queue = self.create("CommandQueue", self.context, self.device, 0)
        source = ct.c_char_p(Path(__file__).with_suffix(".cl").read_bytes())
        program = self.create("ProgramWithSource", self.context, 1, ct.byref(source), None)
        status = self.clBuildProgram(program, 1, ct.byref(self.device), None, None, None)
        if status:
            log = ct.create_string_buffer(8192)
            self.clGetProgramBuildInfo(program, self.device, 0x1183, len(log), log, None)
            self.check(status, log.value.decode())
        self.kernel = self.create("Kernel", program, ct.c_char_p(b"score"))

    @staticmethod
    def check(error, operation):
        if error:
            raise RuntimeError(f"OpenCL {operation} failed ({error})")

    def create(self, kind, *args):
        error = ct.c_int()
        result = getattr(self, "clCreate" + kind)(*args, ct.byref(error))
        self.check(error.value, "create " + kind)
        release_kind = {"ProgramWithSource": "Program", "Buffer": "MemObject"}.get(kind, kind)
        self.resources.callback(getattr(self, "clRelease" + release_kind), result)
        return self.ptr(result)

    def buffer(self, array):
        return self.create("Buffer", self.context, 1, array.nbytes, None)

    def transfer(self, function, buffer, array):
        self.check(
            function(self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None),
            function.__name__,
        )


class DeviceDataset:
    def __init__(self, cl, data):
        self.cl = cl
        masks, counts, self.contexts, labels, _ = data
        self.inputs = [cl.buffer(array) for array in [masks, counts, self.contexts, labels]]
        for buffer, array in zip(self.inputs, [masks, counts, self.contexts, labels]):
            cl.transfer(cl.clEnqueueWriteBuffer, buffer, array)
        self.scores = np.empty((len(counts), 2), dtype=np.float32)
        self.grads = np.empty((len(counts), HABITS), dtype=np.float32)
        self.score_buffer, self.grad_buffer = cl.buffer(self.scores), cl.buffer(self.grads)
        self.weight_buffer = cl.buffer(np.empty((CONTEXTS, HABITS), dtype=np.float32))

    def run(self, weights, mixture, train):
        cl = self.cl
        cl.transfer(cl.clEnqueueWriteBuffer, self.weight_buffer, weights)
        args = [
            *self.inputs, self.weight_buffer, ct.c_int(mixture), self.score_buffer,
            self.grad_buffer, ct.c_int(train),
        ]
        for index, arg in enumerate(args):
            cl.check(cl.clSetKernelArg(cl.kernel, index, ct.sizeof(arg), ct.byref(arg)), "kernel arg")
        work = ct.c_size_t(len(self.scores))
        cl.check(
            cl.clEnqueueNDRangeKernel(cl.queue, cl.kernel, 1, None, ct.byref(work), None, 0, None, None),
            "score kernel",
        )
        if train:
            cl.transfer(cl.clEnqueueReadBuffer, self.grad_buffer, self.grads)
            return self.grads
        cl.transfer(cl.clEnqueueReadBuffer, self.score_buffer, self.scores)
        return self.scores


def move_masks(board, legal):
    previous = board.peek() if board.move_stack else None
    result = []
    for move in legal:
        piece = board.piece_type_at(move.from_square)
        capture = board.is_capture(move)
        recapture = capture and previous is not None and move.to_square == previous.to_square
        check = board.gives_check(move)
        home_rank = 0 if board.turn == chess.WHITE else 7
        develop = piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == home_rank
        quiet_center_pawn = (
            piece == chess.PAWN and not capture and chess.square_file(move.to_square) in (3, 4)
        )
        predicates = (True, capture, recapture, check, develop, quiet_center_pawn, capture and check)
        result.append(sum(int(active) << index for index, active in enumerate(predicates)))
    return result


def positions(games, rng, pgn=None, before=None):
    if pgn:
        selected = []
        seen = set()
        with pgn.open(encoding="utf-8", errors="replace") as stream:
            while len(selected) < games:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                if game.errors:
                    raise ValueError(f"Invalid PGN game: {game.errors}")
                site = re.fullmatch(r"https://lichess\.org/([a-zA-Z0-9]{8})", game.headers["Site"])
                if site is None:
                    continue
                source_id = site.group(1)
                timestamp = datetime.strptime(
                    game.headers["UTCDate"] + " " + game.headers["UTCTime"], "%Y.%m.%d %H:%M:%S",
                )
                if timestamp.date() >= before:
                    raise ValueError(f"PGN data must predate {before}")
                if source_id in seen:
                    continue
                seen.add(source_id)
                event = game.headers["Event"].lower().split()
                control = parse_time_control(game.headers.get("TimeControl", ""))
                if not control or len(event) < 2 or event[0] != "rated":
                    continue
                speed = classify_speed_from_tc(*control)
                if speed not in TARGET_SPEEDS or speed != event[1]:
                    continue
                if "BOT" in (game.headers.get("WhiteTitle"), game.headers.get("BlackTitle")):
                    continue
                rated = {}
                for side, name in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
                    value = game.headers.get(f"{name}Elo", "")
                    rated[side] = int(value) if value.isdecimal() and 2000 <= int(value) <= 3000 else 0
                if not any(rated.values()):
                    continue
                board = game.board()
                if board.fen() != chess.STARTING_FEN or board.chess960:
                    continue
                game_rows = []
                for ply, move in enumerate(game.mainline_moves()):
                    if ply >= 8 and rated[board.turn]:
                        legal = sorted(board.legal_moves, key=chess.Move.uci)
                        if len(legal) > 1:
                            context = min(ply // 20, 3)
                            game_rows.append((
                                move_masks(board, legal), context, legal.index(move),
                                speed, classify_rating_band(rated[board.turn]),
                            ))
                    board.push(move)
                if game_rows:
                    selected.append((timestamp, source_id, game_rows))
        for game_id, (timestamp, source_id, game_rows) in enumerate(sorted(selected)):
            for bits, context, label, speed, band in game_rows:
                yield bits, game_id, context, label, (timestamp, source_id, speed, band)
        return

    for game_id in range(games):
        board = chess.Board()
        for ply in range(36):
            legal = sorted(board.legal_moves, key=chess.Move.uci)
            if not legal:
                break
            if ply >= 8 and ply % 2 == 0 and len(legal) > 1:
                yield move_masks(board, legal), game_id, int(rng.integers(CONTEXTS)), -1, None
            board.push(legal[int(rng.integers(len(legal)))])


def probability(bits, weights, mixture):
    active = (np.asarray(bits)[:, None] & BITS) != 0
    if not mixture:
        mass = np.exp(active @ weights)
        return mass / mass.sum()
    mass = np.exp(weights)
    size = active.sum(axis=0)
    share = active / np.maximum(size, 1)
    share[:, size == 0] = 1 / len(bits)
    return share @ mass / mass.sum()


def pack(rows, labels):
    masks = np.zeros((len(rows), MOVES), dtype=np.uint8)
    counts = np.empty(len(rows), dtype=np.int32)
    groups = np.empty(len(rows), dtype=np.int32)
    contexts = np.empty(len(rows), dtype=np.int32)
    for index, (bits, game_id, context, _, _) in enumerate(rows):
        counts[index] = len(bits)
        masks[index, : len(bits)] = bits
        groups[index], contexts[index] = game_id, context
    return masks, counts, contexts, np.asarray(labels, dtype=np.int32), groups


def fit(device, mixture, steps):
    weights = np.zeros((CONTEXTS, HABITS), dtype=np.float32)
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    context_rows = [device.contexts == context for context in range(CONTEXTS)]
    start = perf_counter()
    for step in range(1, steps + 1):
        gradients = device.run(weights, mixture, True)
        batch = np.zeros_like(weights)
        for context, rows in enumerate(context_rows):
            if rows.any():
                batch[context] = gradients[rows].mean(axis=0)
        first = 0.9 * first + 0.1 * batch
        second = 0.999 * second + 0.001 * batch**2
        weights -= 0.1 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return weights, perf_counter() - start


def paired_interval(values, games, rng):
    _, indexes = np.unique(games, return_inverse=True)
    totals = np.bincount(indexes, weights=values)
    counts = np.bincount(indexes)
    draws = rng.integers(len(totals), size=(1000, len(totals)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def verify_kernel(cl, split, rows, weights, mixture):
    # Compare against independent NumPy inference and finite differences.
    with ExitStack() as resources:
        original = cl.resources
        cl.resources = resources
        try:
            subset = tuple(array[:16] for array in split)
            device = DeviceDataset(cl, subset)
            scores = device.run(weights, mixture, False).copy()
            grads = device.run(weights, mixture, True).copy()
            for index, ((bits, _, context, _, _), target) in enumerate(zip(rows[:16], subset[3])):
                w = weights[context].astype(np.float64)
                predicted = probability(bits, w, mixture)
                np.testing.assert_allclose(scores[index, 0], -np.log(predicted[target]), atol=2e-6)
                expected = []
                for delta in np.eye(HABITS) * 1e-4:
                    plus = probability(bits, w + delta, mixture)[target]
                    minus = probability(bits, w - delta, mixture)[target]
                    expected.append((np.log(minus) - np.log(plus)) / 2e-4)
                np.testing.assert_allclose(grads[index], expected, atol=2e-6)
        finally:
            cl.resources = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=800)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1660)
    parser.add_argument("--pgn", type=Path, help="Use externally selected earlier games as held-out blocks")
    parser.add_argument("--before", type=date.fromisoformat, help="Exclusive UTC date limit for PGN games")
    args = parser.parse_args()
    if args.games < 5 or args.steps < 1:
        parser.error("Use at least five games and one step")
    if args.pgn and (args.before is None or args.before > date(2026, 10, 1)):
        parser.error("Use --before 2026-10-01 or an earlier limit with --pgn")
    start = perf_counter()
    rng = np.random.default_rng(args.seed)
    rows = list(positions(args.games, rng, args.pgn, args.before))
    game_ids = np.unique([row[1] for row in rows])
    if len(game_ids) < 5:
        parser.error("At least five games must have eligible decisions")
    first_heldout = game_ids[len(game_ids) * 4 // 5]
    cutoff = next(index for index, row in enumerate(rows) if row[1] == first_heldout)
    if args.pgn:
        timestamp = rows[cutoff][4][0]
        cutoff = next(index for index, row in enumerate(rows) if row[4][0] == timestamp)
        if cutoff == 0:
            parser.error("The selected games need differing UTC start timestamps")
    prep = perf_counter() - start
    modes = ["human_pgn"] if args.pgn else ["mixture_teacher", "flat_teacher", "uniform"]
    teacher = np.full((CONTEXTS, HABITS), -1.5)
    teacher[:, 0] = 0
    for context, habits in enumerate([(1, 4), (2, 3), (3, 5), (4, 5)]):
        teacher[context, list(habits)] = [2.2, 1.7]
    summary = {
        "games": len(game_ids), "train_games": len({row[1] for row in rows[:cutoff]}),
        "heldout_games": len({row[1] for row in rows[cutoff:]}),
        "train_decisions": cutoff, "heldout_decisions": len(rows) - cutoff,
        "legal_candidates": sum(len(row[0]) for row in rows),
        "heldout_legal_candidates": sum(len(row[0]) for row in rows[cutoff:]),
        "cpu_positions_and_masks_seconds": prep, "steps": args.steps,
        "seed": args.seed, "learned_parameters_each": CONTEXTS * HABITS,
        "local_cu": 0, "modes": {},
    }
    if args.pgn:
        with args.pgn.open("rb") as stream:
            summary["source_pgn_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        summary["source_pgn"] = str(args.pgn)
        summary["exclusive_utc_date_limit"] = args.before.isoformat()
        summary["train_start_time_range_utc"] = [rows[i][4][0].isoformat() for i in (0, cutoff - 1)]
        summary["heldout_start_time_range_utc"] = [rows[i][4][0].isoformat() for i in (cutoff, -1)]
        summary["ordered_game_ids"] = list(dict.fromkeys(row[4][1] for row in rows))
    for mode in modes:
        prepare_start = perf_counter()
        labels = []
        for bits, _, context, actual, _ in rows:
            if mode == "human_pgn":
                label = actual
            elif mode == "uniform":
                label = rng.integers(len(bits))
            else:
                probs = probability(bits, teacher[context], mode == "mixture_teacher")
                label = rng.choice(len(bits), p=probs)
            labels.append(label)
        data = pack(rows, labels)
        train, heldout = (tuple(array[slice_] for array in data) for slice_ in (slice(cutoff), slice(cutoff, None)))
        label_seconds = perf_counter() - prepare_start

        with ExitStack() as resources:
            setup_start = perf_counter()
            cl = OpenCL(resources)
            setup = perf_counter() - setup_start
            upload_start = perf_counter()
            fit_data = DeviceDataset(cl, train)
            score_data = DeviceDataset(cl, heldout)
            single = DeviceDataset(cl, tuple(array[:1] for array in heldout))
            upload = perf_counter() - upload_start
            summary["gpu"] = cl.name
            mode_result = {
                "host_label_and_pack_seconds": label_seconds, "opencl_setup_seconds": setup,
                "host_to_device_dataset_setup_seconds": upload,
                "dataset_sha256": hashlib.sha256(b"".join(array.tobytes() for array in data)).hexdigest(),
                "uniform_baseline_nll": float(np.log(heldout[1]).mean()),
                "uniform_expected_top1": float(np.mean(1 / heldout[1])),
                "heldout_fraction_nontrivial_masks": float(np.mean([
                    len(set(bits)) > 1 for bits, *_ in rows[cutoff:]
                ])),
                "heldout_fraction_move_matches_nonfallback": float(np.mean([
                    bool(row[0][label] & ~1) for row, label in zip(rows[cutoff:], heldout[3])
                ])),
            }
            scores = {}
            for name, mixture in [("flat", False), ("mixture", True)]:
                weights, elapsed = fit(fit_data, mixture, args.steps)
                if mode == modes[0]:
                    verify_kernel(cl, heldout, rows[cutoff:], weights, mixture)
                for dataset in (score_data, single):
                    dataset.run(weights, mixture, False)
                batch_latencies = []
                single_latencies = []
                for _ in range(25):
                    for dataset, timings in ((score_data, batch_latencies), (single, single_latencies)):
                        batch_start = perf_counter()
                        dataset.run(weights, mixture, False)
                        timings.append(1e3 * (perf_counter() - batch_start))
                scores[name] = score_data.scores.copy()
                n = train[1].astype(np.int64)
                # Count float additions, subtractions, multiplications and divisions on source paths.
                # Integer mask counts, comparisons, exp/log, CPU optimization and I/O are excluded.
                training_ops = ((4 * HABITS + 2) * n + 2 * HABITS + 1 if not mixture
                                else np.full(len(n), 9 * HABITS + 1))
                inference_ops = ((2 * HABITS + 2) * heldout[1] + 1 if not mixture
                                 else (HABITS * 3) * heldout[1] + 5 * HABITS + 1)
                mode_result[name] = {
                    "train_seconds": elapsed, "warm_cached_batch_median_ms": float(np.median(batch_latencies)),
                    "warm_cached_batch_one_median_ms": float(np.median(single_latencies)),
                    "heldout_top1": float(scores[name][:, 1].mean()),
                    "heldout_nll": float(scores[name][:, 0].mean()),
                    "approx_train_gpu_arithmetic_ops": int(training_ops.sum() * args.steps),
                    "approx_heldout_gpu_arithmetic_ops_per_decision": float(inference_ops.mean()),
                }
            delta = scores["mixture"] - scores["flat"]
            bootstrap_rng = np.random.default_rng(args.seed)
            for index, metric in enumerate(("nll", "top1")):
                mode_result[f"mixture_minus_flat_{metric}"] = float(delta[:, index].mean())
                mode_result[f"mixture_minus_flat_{metric}_95_game_bootstrap"] = paired_interval(
                    delta[:, index], heldout[4], bootstrap_rng,
                )
            mode_result["mixture_only_correct"] = int(np.sum(delta[:, 1] > 0))
            mode_result["flat_only_correct"] = int(np.sum(delta[:, 1] < 0))
            if args.pgn:
                for axis, name in ((2, "speed_pool"), (3, "rating_band")):
                    groups = np.array([row[4][axis] for row in rows[cutoff:]])
                    mode_result[name] = {}
                    for group in np.unique(groups):
                        selected = groups == group
                        mode_result[name][group] = {
                            "games": len(set(heldout[4][selected])),
                            "decisions": int(selected.sum()),
                            **{
                                model: {
                                    "nll": float(values[selected, 0].mean()),
                                    "top1": float(values[selected, 1].mean()),
                                }
                                for model, values in scores.items()
                            },
                        }
            summary["modes"][mode] = mode_result
    summary["wall_seconds"] = perf_counter() - start
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
