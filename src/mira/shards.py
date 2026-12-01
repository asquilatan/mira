"""Memory-mapped NumPy shard loader and Rust tensor-shard invocation (Phase 3/4 acceleration)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any, Optional, Sequence

import chess
import numpy as np
from numpy.typing import NDArray

from mira.compact_inputs import PROMOTION_CHOICES
from mira.compact_model import CompactBatch, CompactLegalMoveModel, ContextScaler, duration_to_bin
from mira.inventory import find_rust_binary

_PROMO_SUFFIX = ("", "q", "r", "b", "n")
_SQUARE_NAMES = tuple(chess.SQUARE_NAMES)


def actions_to_legal_uci(actions_slice: NDArray[np.uint8]) -> tuple[str, ...]:
    """Reconstruct ordered UCI move strings from (M, 3) uint8 action triples."""
    return tuple(
        f"{_SQUARE_NAMES[int(src)]}{_SQUARE_NAMES[int(dst)]}{_PROMO_SUFFIX[int(promo)]}"
        for src, dst, promo in actions_slice
    )


def encode_pgn_to_shards(
    pgn_path: Path | str,
    out_dir: Path | str,
    mode: str = "one-per-game",
    seed: int = 17,
    max_games: Optional[int] = None,
    max_per_cell: Optional[int] = None,
    min_ply: int = 0,
    include_forced: bool = False,
    exclude_provisional: bool = False,
    utc_dates: Sequence[str] = (),
    exclude_ids_path: Optional[Path | str] = None,
    shard_size: int = 250_000,
    write_meta: bool = True,
    binary_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Run Rust `mira_fast encode-shards` to replay and encode decisions directly into .npy shards."""
    bin_path = Path(binary_path) if binary_path else find_rust_binary()
    if bin_path is None or not bin_path.exists():
        raise FileNotFoundError("Compiled mira_fast binary not found; build rust/mira_fast first")

    cmd = [
        str(bin_path),
        "encode-shards",
        str(pgn_path),
        "--out-dir",
        str(out_dir),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--min-ply",
        str(min_ply),
        "--shard-size",
        str(shard_size),
    ]
    if max_games is not None:
        cmd.extend(["--max-games", str(max_games)])
    if max_per_cell is not None:
        cmd.extend(["--max-per-cell", str(max_per_cell)])
    if include_forced:
        cmd.append("--include-forced")
    if exclude_provisional:
        cmd.append("--exclude-provisional")
    for d in utc_dates:
        cmd.extend(["--utc-date", d])
    if exclude_ids_path is not None:
        cmd.extend(["--exclude-ids", str(exclude_ids_path)])
    if write_meta:
        cmd.append("--write-meta")

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"mira_fast encode-shards failed (rc={res.returncode}): {res.stderr}")
    return json.loads(res.stdout)


@dataclass
class _ShardArrays:
    dir_path: Path
    n: int
    squares: NDArray[np.uint8]
    context: NDArray[np.float32]
    actions: NDArray[np.uint8]
    offsets: NDArray[np.int64]
    targets: NDArray[np.int32]
    durations: NDArray[np.float32]
    duration_ok: NDArray[np.uint8]
    speed_idx: NDArray[np.uint8]
    band_idx: NDArray[np.uint8]


class PackedShardDataset:
    """Zero-copy memory-mapped reader over Rust-encoded .npy decision shards."""

    def __init__(self, shard_root: Path | str, mmap_mode: Optional[str] = "r") -> None:
        self.root = Path(shard_root)
        self.manifest = json.loads((self.root / "shard_manifest.json").read_text(encoding="utf-8"))
        self._shards: list[_ShardArrays] = []
        self._cum_offsets: list[int] = [0]

        for sub in self.manifest["shards"]:
            sdir = self.root / sub
            squares = np.load(sdir / "squares.npy", mmap_mode=mmap_mode)
            context = np.load(sdir / "context.npy", mmap_mode=mmap_mode)
            actions = np.load(sdir / "actions.npy", mmap_mode=mmap_mode)
            offsets = np.load(sdir / "action_offsets.npy", mmap_mode=mmap_mode)
            targets = np.load(sdir / "target_action_idx.npy", mmap_mode=mmap_mode)
            durations = np.load(sdir / "duration_sec.npy", mmap_mode=mmap_mode)
            duration_ok = np.load(sdir / "duration_ok.npy", mmap_mode=mmap_mode)
            speed_idx = np.load(sdir / "speed_idx.npy", mmap_mode=mmap_mode)
            band_idx = np.load(sdir / "band_idx.npy", mmap_mode=mmap_mode)
            n = int(targets.shape[0])
            self._shards.append(
                _ShardArrays(
                    dir_path=sdir,
                    n=n,
                    squares=squares,
                    context=context,
                    actions=actions,
                    offsets=offsets,
                    targets=targets,
                    durations=durations,
                    duration_ok=duration_ok,
                    speed_idx=speed_idx,
                    band_idx=band_idx,
                )
            )
            self._cum_offsets.append(self._cum_offsets[-1] + n)

        self._cum_arr = np.asarray(self._cum_offsets, dtype=np.int64)
        self.total_decisions = self._cum_offsets[-1]

    def __len__(self) -> int:
        return self.total_decisions

    def _locate(self, global_idx: int) -> tuple[int, int]:
        if global_idx < 0 or global_idx >= self.total_decisions:
            raise IndexError(global_idx)
        s_idx = int(np.searchsorted(self._cum_arr, global_idx, side="right") - 1)
        return s_idx, global_idx - self._cum_offsets[s_idx]

    def raw_contexts(self) -> NDArray[np.float32]:
        """Return concatenated unscaled (N, 29) context vectors for train-only scaler fitting."""
        if not self._shards:
            return np.zeros((0, 29), dtype=np.float32)
        return np.concatenate([np.asarray(s.context) for s in self._shards], axis=0)

    def get_batch(
        self,
        indices: Sequence[int] | NDArray[np.integer],
        scaler: ContextScaler,
        bin_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
        include_labels: bool = True,
        include_legal_uci: bool = False,
        dtype: Any = np.float32,
    ) -> CompactBatch:
        """Assemble a padded CompactBatch directly from memory-mapped .npy shards."""
        idx_list = [int(i) for i in indices]
        bsz = len(idx_list)
        if bsz == 0:
            raise ValueError("Cannot build empty batch")

        if len(self._shards) == 1:
            sh = self._shards[0]
            arr_idx = np.asarray(idx_list, dtype=np.int64)
            squares = np.asarray(sh.squares[arr_idx], dtype=np.int64)
            raw_ctx = np.asarray(sh.context[arr_idx], dtype=np.float32)
            starts = np.asarray(sh.offsets[arr_idx], dtype=np.int64)
            ends = np.asarray(sh.offsets[arr_idx + 1], dtype=np.int64)
            counts = ends - starts
            max_m = int(np.max(counts)) if counts.size else 0
            actions = np.zeros((bsz, max_m, 3), dtype=np.int64)
            action_mask = np.zeros((bsz, max_m), dtype=np.bool_)
            legal_lists: list[tuple[str, ...]] = []
            for b in range(bsz):
                m = int(counts[b])
                if m > 0:
                    sl = sh.actions[int(starts[b]) : int(ends[b])]
                    actions[b, :m] = sl
                    action_mask[b, :m] = True
                    legal_lists.append(actions_to_legal_uci(sl) if include_legal_uci else ())
                else:
                    legal_lists.append(())
            targets = np.asarray(sh.targets[arr_idx], dtype=np.int64) if include_labels else None
            d_ok = np.asarray(sh.duration_ok[arr_idx], dtype=np.bool_) if include_labels else None
            d_sec = np.asarray(sh.durations[arr_idx], dtype=np.float64) if include_labels else None
        else:
            squares = np.empty((bsz, 64, 5), dtype=np.int64)
            raw_ctx = np.empty((bsz, 29), dtype=np.float32)
            slices: list[NDArray[np.uint8]] = []
            targets_list = []
            d_ok_list = []
            d_sec_list = []
            max_m = 0
            for b, g_i in enumerate(idx_list):
                s_idx, loc_i = self._locate(g_i)
                sh = self._shards[s_idx]
                squares[b] = sh.squares[loc_i]
                raw_ctx[b] = sh.context[loc_i]
                st, en = int(sh.offsets[loc_i]), int(sh.offsets[loc_i + 1])
                sl = np.asarray(sh.actions[st:en])
                slices.append(sl)
                if sl.shape[0] > max_m:
                    max_m = int(sl.shape[0])
                if include_labels:
                    targets_list.append(int(sh.targets[loc_i]))
                    d_ok_list.append(bool(sh.duration_ok[loc_i]))
                    d_sec_list.append(float(sh.durations[loc_i]))

            actions = np.zeros((bsz, max_m, 3), dtype=np.int64)
            action_mask = np.zeros((bsz, max_m), dtype=np.bool_)
            legal_lists = []
            for b, sl in enumerate(slices):
                m = int(sl.shape[0])
                if m > 0:
                    actions[b, :m] = sl
                    action_mask[b, :m] = True
                    legal_lists.append(actions_to_legal_uci(sl) if include_legal_uci else ())
                else:
                    legal_lists.append(())
            targets = np.asarray(targets_list, dtype=np.int64) if include_labels else None
            d_ok = np.asarray(d_ok_list, dtype=np.bool_) if include_labels else None
            d_sec = np.asarray(d_sec_list, dtype=np.float64) if include_labels else None

        context = scaler.transform(raw_ctx, dtype=dtype)
        target_bins = None
        if include_labels and d_ok is not None and d_sec is not None:
            target_bins = np.zeros(bsz, dtype=np.int64)
            for b in range(bsz):
                if d_ok[b]:
                    target_bins[b] = duration_to_bin(float(d_sec[b]), bin_edges)

        return CompactBatch(
            squares=squares,
            context=context,
            actions=actions,
            action_mask=action_mask,
            legal_uci=tuple(legal_lists),
            target_action_idx=targets,
            target_duration_bin=target_bins,
            duration_mask=d_ok,
        )

    def load_scorer_inputs_and_labels(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Load scorer.py-compatible input/label dicts from shard meta.jsonl + actions.npy."""
        inputs: list[dict[str, Any]] = []
        labels: list[dict[str, Any]] = []
        for sh in self._shards:
            meta_path = sh.dir_path / "meta.jsonl"
            if not meta_path.exists():
                raise FileNotFoundError(f"Missing {meta_path}; encode shards with write_meta=True")
            with meta_path.open("r", encoding="utf-8") as fh:
                for local_i, line in enumerate(fh):
                    row = json.loads(line)
                    st, en = int(sh.offsets[local_i]), int(sh.offsets[local_i + 1])
                    legal = list(actions_to_legal_uci(sh.actions[st:en]))
                    inputs.append(
                        {
                            "decision_id": row["decision_id"],
                            "game_id": row["game_id"],
                            "ply": row["ply"],
                            "speed": row["speed"],
                            "rating_band": row["rating_band"],
                            "legal_uci": legal,
                        }
                    )
                    labels.append(row)
        return inputs, labels


def fit_compact_model_on_shards(
    model: CompactLegalMoveModel,
    dataset: PackedShardDataset,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    time_loss_weight: float = 0.25,
    fit_scaler: bool = True,
    shuffle: bool = True,
) -> list[dict[str, float]]:
    """Train CompactLegalMoveModel directly on memory-mapped Rust shards (zero python-chess)."""
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot train on empty shard dataset")
    if fit_scaler:
        model.scaler = ContextScaler.fit(dataset.raw_contexts())

    rng = np.random.default_rng(model.config.seed)
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        order = rng.permutation(n) if shuffle else np.arange(n)
        ep_pol = 0.0
        ep_time = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            batch = dataset.get_batch(
                order[start : start + batch_size],
                model.scaler,
                bin_edges=model.config.duration_bin_edges,
                include_labels=True,
                dtype=model.dtype,
            )
            losses, grads = model.compute_loss_and_grads(batch, time_loss_weight=time_loss_weight)
            model.adamw_step(grads, lr=lr, weight_decay=weight_decay)
            ep_pol += losses["policy_loss"]
            ep_time += losses["time_loss"]
            n_batches += 1
        history.append(
            {
                "epoch": float(epoch + 1),
                "policy_loss": ep_pol / max(1, n_batches),
                "time_loss": ep_time / max(1, n_batches),
            }
        )
    return history


def predict_on_shards(
    model: CompactLegalMoveModel,
    dataset: PackedShardDataset,
    decision_ids: Sequence[str],
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Predict scorer.py-compatible distributions directly from memory-mapped shards."""
    n = len(dataset)
    if len(decision_ids) != n:
        raise ValueError("decision_ids length must match shard dataset length")
    out: list[dict[str, Any]] = []
    reps = np.asarray(model.config.duration_bin_reps, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = dataset.get_batch(
            range(start, end),
            model.scaler,
            bin_edges=model.config.duration_bin_edges,
            include_labels=False,
            include_legal_uci=True,
            dtype=model.dtype,
        )
        h_out, _ = model._encode_forward(batch.squares, batch.context)
        probs, _, _ = model._policy_logits_forward(
            h_out, batch.actions, batch.action_mask, batch.player_vectors
        )
        bsz, max_m = probs.shape
        pred_durations: Optional[NDArray[np.float64]] = None
        if max_m > 0:
            t_logits, _ = model._time_head_forward(h_out, batch.actions)
            t_max = np.max(t_logits, axis=-1, keepdims=True)
            t_exp = np.exp(t_logits - t_max)
            t_probs = t_exp / np.sum(t_exp, axis=-1, keepdims=True)
            move_dur = np.sum(t_probs.astype(np.float64) * reps, axis=-1)
            pred_durations = np.sum(probs.astype(np.float64) * move_dur, axis=-1)

        for b in range(bsz):
            legal = batch.legal_uci[b]
            m = len(legal)
            if m == 0:
                move_probs: dict[str, float] = {}
                dur = None
            else:
                p_row = probs[b, :m].astype(np.float64)
                p_sum = float(np.sum(p_row))
                if p_sum > 0.0:
                    p_row = p_row / p_sum
                move_probs = {uci: float(val) for uci, val in zip(legal, p_row, strict=True)}
                dur = float(pred_durations[b]) if pred_durations is not None else None
            out.append(
                {
                    "decision_id": decision_ids[start + b],
                    "model_id": model.config.model_id,
                    "model_revision": model.config.model_revision,
                    "probs": move_probs,
                    "predicted_duration_sec": dur,
                }
            )
    return out
