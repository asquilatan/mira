"""Trainable compact board encoder, legal-move policy scorer, and duration head (TASK-402..404)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional

import chess
import numpy as np
from numpy.typing import NDArray

from mira.compact_inputs import (
    CONTEXT_COLUMNS,
    PROMOTION_CHOICES,
    CompactInput,
    encode_compact_input,
)
from mira.replay import DecisionInput

_CONTINUOUS_CONTEXT_NAMES = (
    "mover_elo",
    "opponent_elo",
    "log_base_seconds",
    "log_increment_seconds",
    "log_mover_clock",
    "log_opponent_clock",
)
_CLOCK_VALIDITY_PAIRS = (
    ("log_mover_clock", "mover_clock_valid"),
    ("log_opponent_clock", "opponent_clock_valid"),
)

_CONT_INDICES = tuple(CONTEXT_COLUMNS.index(name) for name in _CONTINUOUS_CONTEXT_NAMES)
_CLOCK_PAIR_INDICES = tuple(
    (CONTEXT_COLUMNS.index(col), CONTEXT_COLUMNS.index(flag))
    for col, flag in _CLOCK_VALIDITY_PAIRS
)

# Static 64x64 relative file/rank geometry tables for absolute a1..h8 square order.
_FILES = np.array([chess.square_file(sq) for sq in chess.SQUARES], dtype=np.int64)
_RANKS = np.array([chess.square_rank(sq) for sq in chess.SQUARES], dtype=np.int64)
_REL_FILE_IDX = (_FILES[:, None] - _FILES[None, :]) + 7  # 0..14
_REL_RANK_IDX = (_RANKS[:, None] - _RANKS[None, :]) + 7  # 0..14
_REL_FILE_ONEHOT = np.eye(15, dtype=np.float64)[_REL_FILE_IDX.reshape(-1)]  # (4096, 15)
_REL_RANK_ONEHOT = np.eye(15, dtype=np.float64)[_REL_RANK_IDX.reshape(-1)]  # (4096, 15)

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_NUM_PIECES = 13
_NUM_COORDS = 8
_NUM_FLAGS = 2
_NUM_PROMOS = len(PROMOTION_CHOICES)
_MAX_DEPLOYED_PARAMS = 5_000_000


@dataclass(frozen=True)
class CompactModelConfig:
    """Architecture and training configuration for the compact reference model."""

    d_model: int = 96
    n_layers: int = 4
    n_heads: int = 3
    d_ff: int = 192
    d_policy: int = 32
    d_time_promo: int = 16
    d_time_hidden: int = 64
    duration_bin_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
    duration_bin_reps: tuple[float, ...] = (0.5, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 192.0)
    include_profile_descriptor: bool = True
    seed: int = 17
    model_id: str = "mira_compact_ref"
    model_revision: str = "v1"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0 or self.d_ff <= 0:
            raise ValueError("Encoder dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_policy <= 0 or self.d_time_hidden <= 0:
            raise ValueError("Head dimensions must be positive")
        if len(self.duration_bin_edges) != len(self.duration_bin_reps):
            raise ValueError("duration_bin_edges and duration_bin_reps must match in length")


@dataclass(frozen=True)
class ContextScaler:
    """Train-fitted mean/std scaling for continuous context features."""

    means: NDArray[np.float64]
    stds: NDArray[np.float64]

    @classmethod
    def identity(cls) -> "ContextScaler":
        n = len(_CONT_INDICES)
        return cls(means=np.zeros(n, dtype=np.float64), stds=np.ones(n, dtype=np.float64))

    @classmethod
    def fit(cls, raw_contexts: NDArray[np.floating]) -> "ContextScaler":
        if raw_contexts.ndim != 2 or raw_contexts.shape[1] != len(CONTEXT_COLUMNS):
            raise ValueError(f"Expected contexts shape (N, {len(CONTEXT_COLUMNS)}), got {raw_contexts.shape}")
        means = np.zeros(len(_CONT_INDICES), dtype=np.float64)
        stds = np.ones(len(_CONT_INDICES), dtype=np.float64)
        clock_map = dict(_CLOCK_PAIR_INDICES)

        for k, col_idx in enumerate(_CONT_INDICES):
            vals = raw_contexts[:, col_idx].astype(np.float64)
            if col_idx in clock_map:
                valid = raw_contexts[:, clock_map[col_idx]] > 0.5
                vals = vals[valid]
            if vals.size > 0:
                means[k] = float(np.mean(vals))
                s = float(np.std(vals))
                stds[k] = s if s > 1e-6 else 1.0
        return cls(means=means, stds=stds)

    def transform(self, raw_contexts: NDArray[np.floating], dtype: Any = np.float32) -> NDArray[Any]:
        out = raw_contexts.astype(dtype, copy=True)
        for k, col_idx in enumerate(_CONT_INDICES):
            out[:, col_idx] = (out[:, col_idx] - dtype(self.means[k])) / dtype(self.stds[k])
        for col_idx, flag_idx in _CLOCK_PAIR_INDICES:
            invalid = raw_contexts[:, flag_idx] <= 0.5
            out[invalid, col_idx] = dtype(0.0)
        return out

    def to_dict(self) -> dict[str, list[float]]:
        return {"means": self.means.tolist(), "stds": self.stds.tolist()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextScaler":
        return cls(
            means=np.asarray(data["means"], dtype=np.float64),
            stds=np.asarray(data["stds"], dtype=np.float64),
        )


@dataclass(frozen=True)
class CompactBatch:
    """Padded batch tensors for training or batched inference."""

    squares: NDArray[np.int64]
    context: NDArray[Any]
    actions: NDArray[np.int64]
    action_mask: NDArray[np.bool_]
    legal_uci: tuple[tuple[str, ...], ...]
    target_action_idx: Optional[NDArray[np.int64]] = None
    target_duration_bin: Optional[NDArray[np.int64]] = None
    duration_mask: Optional[NDArray[np.bool_]] = None
    player_vectors: Optional[NDArray[Any]] = None


def duration_to_bin(duration_sec: float, bin_edges: tuple[float, ...]) -> int:
    """Map a nonnegative duration in seconds to its bucket index."""
    idx = 0
    for edge in bin_edges[1:]:
        if duration_sec >= edge:
            idx += 1
        else:
            break
    return idx


def collate_compact_batch(
    inputs: Sequence[CompactInput],
    scaler: ContextScaler,
    labels: Optional[Sequence[Mapping[str, Any]]] = None,
    bin_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
    player_vectors: Optional[NDArray[np.floating]] = None,
    dtype: Any = np.float32,
) -> CompactBatch:
    """Collate encoded inputs (and optional labels) with right-side action padding."""
    bsz = len(inputs)
    if bsz == 0:
        raise ValueError("Cannot collate an empty batch")

    squares = np.stack([item.squares for item in inputs], axis=0)
    raw_ctx = np.stack([item.context for item in inputs], axis=0)
    context = scaler.transform(raw_ctx, dtype=dtype)

    max_m = max((len(item.legal_uci) for item in inputs), default=0)
    actions = np.zeros((bsz, max_m, 3), dtype=np.int64)
    action_mask = np.zeros((bsz, max_m), dtype=np.bool_)
    legal_lists: list[tuple[str, ...]] = []
    for b, item in enumerate(inputs):
        m = len(item.legal_uci)
        legal_lists.append(item.legal_uci)
        if m > 0:
            actions[b, :m] = item.actions
            action_mask[b, :m] = True

    target_action_idx = None
    target_duration_bin = None
    duration_mask = None
    if labels is not None:
        if len(labels) != bsz:
            raise ValueError("inputs and labels length mismatch")
        target_action_idx = np.full(bsz, -1, dtype=np.int64)
        target_duration_bin = np.zeros(bsz, dtype=np.int64)
        duration_mask = np.zeros(bsz, dtype=np.bool_)
        for b, (item, lbl) in enumerate(zip(inputs, labels, strict=True)):
            if item.legal_uci:
                human_uci = lbl["human_uci"]
                try:
                    target_action_idx[b] = item.legal_uci.index(human_uci)
                except ValueError as exc:
                    raise ValueError(f"human_uci={human_uci!r} not in legal_uci") from exc
                if lbl.get("duration_status") == "ok" and lbl.get("target_duration_sec") is not None:
                    target_duration_bin[b] = duration_to_bin(float(lbl["target_duration_sec"]), bin_edges)
                    duration_mask[b] = True

    pv = None
    if player_vectors is not None:
        pv = np.asarray(player_vectors, dtype=dtype)
        if pv.shape[0] != bsz:
            raise ValueError("player_vectors batch dimension mismatch")

    return CompactBatch(
        squares=squares,
        context=context,
        actions=actions,
        action_mask=action_mask,
        legal_uci=tuple(legal_lists),
        target_action_idx=target_action_idx,
        target_duration_bin=target_duration_bin,
        duration_mask=duration_mask,
        player_vectors=pv,
    )


def _gelu_fwd(x: NDArray[Any]) -> tuple[NDArray[Any], tuple[NDArray[Any], ...]]:
    dtype = x.dtype
    c = dtype.type(0.044715)
    k = dtype.type(_SQRT_2_OVER_PI)
    half = dtype.type(0.5)
    one = dtype.type(1.0)
    x2 = x * x
    u = k * (x + c * x2 * x)
    t = np.tanh(u)
    out = half * x * (one + t)
    return out, (x, x2, t, dtype)


def _gelu_bwd(dout: NDArray[Any], cache: tuple[NDArray[Any], ...]) -> NDArray[Any]:
    x, x2, t, dtype = cache
    c3 = dtype.type(3.0 * 0.044715)
    k = dtype.type(_SQRT_2_OVER_PI)
    half = dtype.type(0.5)
    one = dtype.type(1.0)
    sech2 = one - t * t
    du_dx = k * (one + c3 * x2)
    dgelu = half * (one + t) + half * x * sech2 * du_dx
    return dout * dgelu


def _layernorm_fwd(
    x: NDArray[Any], gamma: NDArray[Any], beta: NDArray[Any], eps: float = 1e-5
) -> tuple[NDArray[Any], tuple[Any, ...]]:
    dtype = x.dtype
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = dtype.type(1.0) / np.sqrt(var + dtype.type(eps))
    x_hat = xc * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std, gamma)


def _layernorm_bwd(
    dout: NDArray[Any], cache: tuple[Any, ...]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    x_hat, inv_std, gamma = cache
    axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * x_hat, axis=axes)
    dbeta = np.sum(dout, axis=axes)
    dxhat = dout * gamma
    d_feat = dout.shape[-1]
    mean_dxhat = np.mean(dxhat, axis=-1, keepdims=True)
    mean_dxhat_xhat = np.mean(dxhat * x_hat, axis=-1, keepdims=True)
    dx = (dxhat - mean_dxhat - x_hat * mean_dxhat_xhat) * inv_std
    return dx, dgamma, dbeta


def _linear_fwd(x: NDArray[Any], w: NDArray[Any], b: Optional[NDArray[Any]] = None) -> NDArray[Any]:
    out = x @ w
    if b is not None:
        out = out + b
    return out


def _linear_bwd(
    dout: NDArray[Any], x: NDArray[Any], w: NDArray[Any], has_bias: bool = True
) -> tuple[NDArray[Any], NDArray[Any], Optional[NDArray[Any]]]:
    dx = dout @ w.T
    x_2d = x.reshape(-1, x.shape[-1])
    dout_2d = dout.reshape(-1, dout.shape[-1])
    dw = x_2d.T @ dout_2d
    db = np.sum(dout_2d, axis=0) if has_bias else None
    return dx, dw, db


class CompactLegalMoveModel:
    """Shared 64-square relative transformer encoder with legal policy and duration heads."""

    def __init__(
        self,
        config: Optional[CompactModelConfig] = None,
        scaler: Optional[ContextScaler] = None,
        dtype: Any = np.float32,
    ) -> None:
        self.config = config or CompactModelConfig()
        self.scaler = scaler or ContextScaler.identity()
        self.dtype = np.dtype(dtype).type
        self.params: dict[str, NDArray[Any]] = self._init_params()
        self._opt_step = 0
        self._opt_m: dict[str, NDArray[Any]] = {}
        self._opt_v: dict[str, NDArray[Any]] = {}

        if self.parameter_count() > _MAX_DEPLOYED_PARAMS:
            raise ValueError(
                f"Parameter count {self.parameter_count()} exceeds {_MAX_DEPLOYED_PARAMS} ceiling"
            )

    def _init_params(self) -> dict[str, NDArray[Any]]:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        dt = self.dtype

        def norm(shape: tuple[int, ...], scale: float) -> NDArray[Any]:
            return (rng.standard_normal(shape) * scale).astype(dt)

        def ones(shape: tuple[int, ...]) -> NDArray[Any]:
            return np.ones(shape, dtype=dt)

        def zeros(shape: tuple[int, ...]) -> NDArray[Any]:
            return np.zeros(shape, dtype=dt)

        d = cfg.d_model
        n_ctx = len(CONTEXT_COLUMNS)
        emb_scale = 0.02
        p: dict[str, NDArray[Any]] = {
            "emb_piece": norm((_NUM_PIECES, d), emb_scale),
            "emb_file": norm((_NUM_COORDS, d), emb_scale),
            "emb_rank": norm((_NUM_COORDS, d), emb_scale),
            "emb_prev_src": norm((_NUM_FLAGS, d), emb_scale),
            "emb_prev_dst": norm((_NUM_FLAGS, d), emb_scale),
            "ctx_w1": norm((n_ctx, d), math.sqrt(2.0 / n_ctx)),
            "ctx_b1": zeros((d,)),
            "ctx_w2": norm((d, d), math.sqrt(1.0 / d)),
            "ctx_b2": zeros((d,)),
        }

        attn_scale = math.sqrt(1.0 / d)
        ff_in_scale = math.sqrt(2.0 / d)
        ff_out_scale = math.sqrt(1.0 / (2.0 * cfg.n_layers * cfg.d_ff))
        proj_out_scale = math.sqrt(1.0 / (2.0 * cfg.n_layers * d))
        for layer in range(cfg.n_layers):
            pre = f"b{layer}_"
            p[f"{pre}ln1_g"] = ones((d,))
            p[f"{pre}ln1_b"] = zeros((d,))
            p[f"{pre}qkv_w"] = norm((d, 3 * d), attn_scale)
            p[f"{pre}qkv_b"] = zeros((3 * d,))
            p[f"{pre}rel_file"] = zeros((cfg.n_heads, 15))
            p[f"{pre}rel_rank"] = zeros((cfg.n_heads, 15))
            p[f"{pre}out_w"] = norm((d, d), proj_out_scale)
            p[f"{pre}out_b"] = zeros((d,))
            p[f"{pre}ln2_g"] = ones((d,))
            p[f"{pre}ln2_b"] = zeros((d,))
            p[f"{pre}ff1_w"] = norm((d, cfg.d_ff), ff_in_scale)
            p[f"{pre}ff1_b"] = zeros((cfg.d_ff,))
            p[f"{pre}ff2_w"] = norm((cfg.d_ff, d), ff_out_scale)
            p[f"{pre}ff2_b"] = zeros((d,))

        p["final_ln_g"] = ones((d,))
        p["final_ln_b"] = zeros((d,))

        # Legal policy endpoint projections and promotion endpoint biases (Q, R, B, N = indices 1..4)
        pol_scale = math.sqrt(1.0 / d)
        p["pol_src_w"] = norm((d, cfg.d_policy), pol_scale)
        p["pol_src_b"] = zeros((cfg.d_policy,))
        p["pol_dst_w"] = norm((d, cfg.d_policy), pol_scale)
        p["pol_dst_b"] = zeros((cfg.d_policy,))
        p["pol_promo_src"] = zeros((_NUM_PROMOS - 1, cfg.d_policy))
        p["pol_promo_dst"] = zeros((_NUM_PROMOS - 1, cfg.d_policy))
        p["pol_promo_b"] = zeros((_NUM_PROMOS - 1,))

        # Duration head: [pooled(D), H_src(D), H_dst(D), promo_emb(d_time_promo)] -> d_time_hidden -> bins
        t_in = 3 * d + cfg.d_time_promo
        n_bins = len(cfg.duration_bin_reps)
        p["time_promo_emb"] = norm((_NUM_PROMOS, cfg.d_time_promo), 0.02)
        p["time_w1"] = norm((t_in, cfg.d_time_hidden), math.sqrt(2.0 / t_in))
        p["time_b1"] = zeros((cfg.d_time_hidden,))
        p["time_w2"] = norm((cfg.d_time_hidden, n_bins), math.sqrt(1.0 / cfg.d_time_hidden))
        p["time_b2"] = zeros((n_bins,))

        if cfg.include_profile_descriptor:
            p["prof_src_w"] = norm((cfg.d_policy, cfg.d_policy), 0.02)
            p["prof_dst_w"] = norm((cfg.d_policy, cfg.d_policy), 0.02)
            p["prof_promo_w"] = zeros((_NUM_PROMOS, cfg.d_policy))
            p["prof_b"] = zeros((cfg.d_policy,))

        return p

    def parameter_count(self, deployed_player_vectors: int = 0) -> int:
        """Total unique learned parameters, including any deployed profile vectors."""
        total = sum(int(arr.size) for arr in self.params.values())
        return total + deployed_player_vectors * self.config.d_policy

    def fit_scaler(self, train_records: Sequence[DecisionInput | Mapping[str, Any]]) -> ContextScaler:
        """Fit continuous context normalization strictly on training records."""
        encoded = [encode_compact_input(r) for r in train_records]
        raw_ctx = np.stack([item.context for item in encoded], axis=0)
        self.scaler = ContextScaler.fit(raw_ctx)
        return self.scaler

    def _encode_forward(
        self, squares: NDArray[np.int64], context: NDArray[Any]
    ) -> tuple[NDArray[Any], dict[str, Any]]:
        cfg = self.config
        p = self.params
        dt = self.dtype
        bsz = squares.shape[0]
        d = cfg.d_model
        h = cfg.n_heads
        hd = d // h

        # 1. Board token embeddings (B, 64, D) + 2-layer context broadcast
        x = (
            p["emb_piece"][squares[:, :, 0]]
            + p["emb_file"][squares[:, :, 1]]
            + p["emb_rank"][squares[:, :, 2]]
            + p["emb_prev_src"][squares[:, :, 3]]
            + p["emb_prev_dst"][squares[:, :, 4]]
        )
        c_h1 = _linear_fwd(context, p["ctx_w1"], p["ctx_b1"])
        c_act, c_gelu_cache = _gelu_fwd(c_h1)
        c_out = _linear_fwd(c_act, p["ctx_w2"], p["ctx_b2"])
        x = x + c_out[:, None, :]

        # 2. Pre-LN transformer blocks with relative file/rank attention bias
        block_caches: list[dict[str, Any]] = []
        attn_scale = dt(1.0 / math.sqrt(hd))
        for layer in range(cfg.n_layers):
            pre = f"b{layer}_"
            ln1_out, ln1_cache = _layernorm_fwd(x, p[f"{pre}ln1_g"], p[f"{pre}ln1_b"])
            qkv = _linear_fwd(ln1_out, p[f"{pre}qkv_w"], p[f"{pre}qkv_b"])
            q, k, v = np.split(qkv, 3, axis=-1)
            qh = q.reshape(bsz, 64, h, hd).transpose(0, 2, 1, 3)
            kh = k.reshape(bsz, 64, h, hd).transpose(0, 2, 1, 3)
            vh = v.reshape(bsz, 64, h, hd).transpose(0, 2, 1, 3)

            rel_bias = (
                p[f"{pre}rel_file"][:, _REL_FILE_IDX] + p[f"{pre}rel_rank"][:, _REL_RANK_IDX]
            )  # (H, 64, 64)
            scores = np.matmul(qh, kh.transpose(0, 1, 3, 2)) * attn_scale + rel_bias[None, :, :, :]
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - scores_max)
            attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

            ctx_h = np.matmul(attn, vh)  # (B, H, 64, hd)
            ctx_flat = ctx_h.transpose(0, 2, 1, 3).reshape(bsz, 64, d)
            attn_out = _linear_fwd(ctx_flat, p[f"{pre}out_w"], p[f"{pre}out_b"])
            x_mid = x + attn_out

            ln2_out, ln2_cache = _layernorm_fwd(x_mid, p[f"{pre}ln2_g"], p[f"{pre}ln2_b"])
            ff1 = _linear_fwd(ln2_out, p[f"{pre}ff1_w"], p[f"{pre}ff1_b"])
            ff_act, ff_gelu_cache = _gelu_fwd(ff1)
            ff2 = _linear_fwd(ff_act, p[f"{pre}ff2_w"], p[f"{pre}ff2_b"])
            x = x_mid + ff2

            block_caches.append(
                {
                    "ln1_cache": ln1_cache,
                    "ln1_out": ln1_out,
                    "qh": qh,
                    "kh": kh,
                    "vh": vh,
                    "attn": attn,
                    "ctx_flat": ctx_flat,
                    "ln2_cache": ln2_cache,
                    "ln2_out": ln2_out,
                    "ff_act": ff_act,
                    "ff_gelu_cache": ff_gelu_cache,
                }
            )

        h_out, final_ln_cache = _layernorm_fwd(x, p["final_ln_g"], p["final_ln_b"])
        cache = {
            "squares": squares,
            "context": context,
            "c_h1": c_h1,
            "c_act": c_act,
            "c_gelu_cache": c_gelu_cache,
            "block_caches": block_caches,
            "final_ln_cache": final_ln_cache,
        }
        return h_out, cache

    def _encode_backward(
        self, dh_out: NDArray[Any], cache: dict[str, Any], grads: dict[str, NDArray[Any]]
    ) -> None:
        cfg = self.config
        p = self.params
        dt = self.dtype
        bsz = dh_out.shape[0]
        d = cfg.d_model
        h = cfg.n_heads
        hd = d // h
        attn_scale = dt(1.0 / math.sqrt(hd))

        dx, grads["final_ln_g"], grads["final_ln_b"] = _layernorm_bwd(
            dh_out, cache["final_ln_cache"]
        )

        rel_f_oh = _REL_FILE_ONEHOT.astype(dt, copy=False)
        rel_r_oh = _REL_RANK_ONEHOT.astype(dt, copy=False)

        for layer in range(cfg.n_layers - 1, -1, -1):
            pre = f"b{layer}_"
            bc = cache["block_caches"][layer]

            # Residual 2: x = x_mid + ff2
            dff2 = dx
            dff_act, grads[f"{pre}ff2_w"], grads[f"{pre}ff2_b"] = _linear_bwd(
                dff2, bc["ff_act"], p[f"{pre}ff2_w"]
            )
            dff1 = _gelu_bwd(dff_act, bc["ff_gelu_cache"])
            dln2_out, grads[f"{pre}ff1_w"], grads[f"{pre}ff1_b"] = _linear_bwd(
                dff1, bc["ln2_out"], p[f"{pre}ff1_w"]
            )
            dx_mid_ln, grads[f"{pre}ln2_g"], grads[f"{pre}ln2_b"] = _layernorm_bwd(
                dln2_out, bc["ln2_cache"]
            )
            dx_mid = dx + dx_mid_ln

            # Residual 1: x_mid = x + attn_out
            dctx_flat, grads[f"{pre}out_w"], grads[f"{pre}out_b"] = _linear_bwd(
                dx_mid, bc["ctx_flat"], p[f"{pre}out_w"]
            )
            dctx_h = dctx_flat.reshape(bsz, 64, h, hd).transpose(0, 2, 1, 3)

            attn = bc["attn"]
            vh = bc["vh"]
            qh = bc["qh"]
            kh = bc["kh"]
            dattn = np.matmul(dctx_h, vh.transpose(0, 1, 3, 2))
            dvh = np.matmul(attn.transpose(0, 1, 3, 2), dctx_h)

            # Softmax backward along last axis
            dot_attn = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot_attn)

            dscores_flat = np.sum(dscores, axis=0).reshape(h, 4096)  # (H, 4096)
            grads[f"{pre}rel_file"] = dscores_flat @ rel_f_oh
            grads[f"{pre}rel_rank"] = dscores_flat @ rel_r_oh

            dscores_scaled = dscores * attn_scale
            dqh = np.matmul(dscores_scaled, kh)
            dkh = np.matmul(dscores_scaled.transpose(0, 1, 3, 2), qh)

            dq = dqh.transpose(0, 2, 1, 3).reshape(bsz, 64, d)
            dk = dkh.transpose(0, 2, 1, 3).reshape(bsz, 64, d)
            dv = dvh.transpose(0, 2, 1, 3).reshape(bsz, 64, d)
            dqkv = np.concatenate([dq, dk, dv], axis=-1)

            dln1_out, grads[f"{pre}qkv_w"], grads[f"{pre}qkv_b"] = _linear_bwd(
                dqkv, bc["ln1_out"], p[f"{pre}qkv_w"]
            )
            dx_ln1, grads[f"{pre}ln1_g"], grads[f"{pre}ln1_b"] = _layernorm_bwd(
                dln1_out, bc["ln1_cache"]
            )
            dx = dx_mid + dx_ln1

        # Context broadcast backward
        dc_out = np.sum(dx, axis=1)  # (B, D)
        dc_act, grads["ctx_w2"], grads["ctx_b2"] = _linear_bwd(
            dc_out, cache["c_act"], p["ctx_w2"]
        )
        dc_h1 = _gelu_bwd(dc_act, cache["c_gelu_cache"])
        _, grads["ctx_w1"], grads["ctx_b1"] = _linear_bwd(
            dc_h1, cache["context"], p["ctx_w1"]
        )

        # Square embedding table gradients
        sq = cache["squares"]
        g_piece = np.zeros_like(p["emb_piece"])
        g_file = np.zeros_like(p["emb_file"])
        g_rank = np.zeros_like(p["emb_rank"])
        g_psrc = np.zeros_like(p["emb_prev_src"])
        g_pdst = np.zeros_like(p["emb_prev_dst"])
        dx_flat = dx.reshape(-1, d)
        np.add.at(g_piece, sq[:, :, 0].reshape(-1), dx_flat)
        np.add.at(g_file, sq[:, :, 1].reshape(-1), dx_flat)
        np.add.at(g_rank, sq[:, :, 2].reshape(-1), dx_flat)
        np.add.at(g_psrc, sq[:, :, 3].reshape(-1), dx_flat)
        np.add.at(g_pdst, sq[:, :, 4].reshape(-1), dx_flat)
        grads["emb_piece"] = g_piece
        grads["emb_file"] = g_file
        grads["emb_rank"] = g_rank
        grads["emb_prev_src"] = g_psrc
        grads["emb_prev_dst"] = g_pdst

    def _policy_logits_forward(
        self,
        h_out: NDArray[Any],
        actions: NDArray[np.int64],
        action_mask: NDArray[np.bool_],
        player_vectors: Optional[NDArray[Any]] = None,
    ) -> tuple[NDArray[Any], NDArray[Any], dict[str, Any]]:
        """Score legal actions (B, M, 3) and return masked probs and log_probs."""
        cfg = self.config
        p = self.params
        dt = self.dtype
        bsz, max_m, _ = actions.shape

        s_all = _linear_fwd(h_out, p["pol_src_w"], p["pol_src_b"])  # (B, 64, 32)
        t_all = _linear_fwd(h_out, p["pol_dst_w"], p["pol_dst_b"])  # (B, 64, 32)

        if max_m == 0:
            empty = np.zeros((bsz, 0), dtype=dt)
            return empty, empty, {
                "s_all": s_all,
                "t_all": t_all,
                "actions": actions,
                "action_mask": action_mask,
                "player_vectors": player_vectors,
            }

        b_idx = np.arange(bsz, dtype=np.int64)[:, None]
        src_idx = actions[:, :, 0]
        dst_idx = actions[:, :, 1]
        promo_idx = actions[:, :, 2]

        s_m = s_all[b_idx, src_idx]  # (B, M, 32)
        t_m = t_all[b_idx, dst_idx]  # (B, M, 32)
        inv_sqrt_d = dt(1.0 / math.sqrt(cfg.d_policy))
        logits = np.sum(s_m * t_m, axis=-1) * inv_sqrt_d

        # Promotion endpoint bias (only applied when promo_idx > 0, i.e., Q/R/B/N)
        is_promo = promo_idx > 0
        p_idx_m1 = np.where(is_promo, promo_idx - 1, 0)
        ps = np.where(is_promo[:, :, None], p["pol_promo_src"][p_idx_m1], dt(0.0))
        pd = np.where(is_promo[:, :, None], p["pol_promo_dst"][p_idx_m1], dt(0.0))
        pb = np.where(is_promo, p["pol_promo_b"][p_idx_m1], dt(0.0))
        logits = logits + (np.sum(s_m * ps + t_m * pd, axis=-1) * inv_sqrt_d + pb)

        prof_cache: dict[str, Any] = {}
        if cfg.include_profile_descriptor and player_vectors is not None:
            desc_pre = (
                s_m @ p["prof_src_w"]
                + t_m @ p["prof_dst_w"]
                + p["prof_promo_w"][promo_idx]
                + p["prof_b"]
            )
            desc = np.tanh(desc_pre)
            logits = logits + np.sum(desc * player_vectors[:, None, :], axis=-1)
            prof_cache = {"desc": desc, "player_vectors": player_vectors}

        # Mask padded slots before normalization
        has_legal = np.any(action_mask, axis=1, keepdims=True)
        neg_large = dt(-1e9)
        masked_logits = np.where(action_mask, logits, neg_large)
        row_max = np.where(has_legal, np.max(masked_logits, axis=-1, keepdims=True), dt(0.0))
        shifted = masked_logits - row_max
        exp_l = np.where(action_mask, np.exp(shifted), dt(0.0))
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        safe_sum = np.where(has_legal, sum_exp, dt(1.0))
        probs = np.where(action_mask, exp_l / safe_sum, dt(0.0))
        log_sum = np.where(has_legal, np.log(safe_sum), dt(0.0))
        log_probs = np.where(action_mask, shifted - log_sum, dt(0.0))

        cache = {
            "s_all": s_all,
            "t_all": t_all,
            "s_m": s_m,
            "t_m": t_m,
            "actions": actions,
            "action_mask": action_mask,
            "is_promo": is_promo,
            "p_idx_m1": p_idx_m1,
            "ps": ps,
            "pd": pd,
            "prof_cache": prof_cache,
            "inv_sqrt_d": inv_sqrt_d,
        }
        return probs, log_probs, cache

    def _time_head_forward(
        self, h_out: NDArray[Any], move_triples: NDArray[np.int64]
    ) -> tuple[NDArray[Any], dict[str, Any]]:
        """Compute duration-bin logits for move_triples (..., 3) aligned with batch dim 0."""
        p = self.params
        pooled = np.mean(h_out, axis=1)  # (B, D)
        if move_triples.ndim == 2:
            b_idx = np.arange(h_out.shape[0], dtype=np.int64)
            src_h = h_out[b_idx, move_triples[:, 0]]
            dst_h = h_out[b_idx, move_triples[:, 1]]
            promo_e = p["time_promo_emb"][move_triples[:, 2]]
            feat = np.concatenate([pooled, src_h, dst_h, promo_e], axis=-1)
        else:
            bsz, max_m, _ = move_triples.shape
            b_idx = np.arange(bsz, dtype=np.int64)[:, None]
            pooled_exp = np.broadcast_to(pooled[:, None, :], (bsz, max_m, pooled.shape[-1]))
            src_h = h_out[b_idx, move_triples[:, :, 0]]
            dst_h = h_out[b_idx, move_triples[:, :, 1]]
            promo_e = p["time_promo_emb"][move_triples[:, :, 2]]
            feat = np.concatenate([pooled_exp, src_h, dst_h, promo_e], axis=-1)

        t_h1 = _linear_fwd(feat, p["time_w1"], p["time_b1"])
        t_act, t_gelu_cache = _gelu_fwd(t_h1)
        t_logits = _linear_fwd(t_act, p["time_w2"], p["time_b2"])
        cache = {
            "feat": feat,
            "t_act": t_act,
            "t_gelu_cache": t_gelu_cache,
            "move_triples": move_triples,
        }
        return t_logits, cache

    def compute_loss_and_grads(
        self,
        batch: CompactBatch,
        time_loss_weight: float = 0.25,
    ) -> tuple[dict[str, float], dict[str, NDArray[Any]]]:
        """Forward + analytical backward pass returning scalar losses and parameter gradients."""
        if batch.target_action_idx is None:
            raise ValueError("Batch must include target_action_idx for loss computation")

        cfg = self.config
        p = self.params
        dt = self.dtype
        bsz = batch.squares.shape[0]

        h_out, enc_cache = self._encode_forward(batch.squares, batch.context)
        probs, log_probs, pol_cache = self._policy_logits_forward(
            h_out, batch.actions, batch.action_mask, batch.player_vectors
        )

        # Policy cross-entropy over non-terminal boards
        valid_pol = batch.target_action_idx >= 0
        n_pol = int(np.sum(valid_pol))
        dlogits = np.zeros_like(probs)
        if n_pol > 0:
            b_idx = np.arange(bsz, dtype=np.int64)[valid_pol]
            t_idx = batch.target_action_idx[valid_pol]
            policy_loss = float(-np.mean(log_probs[b_idx, t_idx]))
            inv_n_pol = dt(1.0 / n_pol)
            dlogits[valid_pol] = probs[valid_pol] * inv_n_pol
            dlogits[b_idx, t_idx] -= inv_n_pol
            dlogits = np.where(batch.action_mask, dlogits, dt(0.0))
        else:
            policy_loss = 0.0

        # Duration cross-entropy only on moves with duration_status == "ok"
        grads: dict[str, NDArray[Any]] = {name: np.zeros_like(arr) for name, arr in p.items()}
        dh_out = np.zeros_like(h_out)
        valid_time = (
            (batch.duration_mask if batch.duration_mask is not None else np.zeros(bsz, dtype=bool))
            & valid_pol
        )
        n_time = int(np.sum(valid_time))
        if n_time > 0 and batch.target_duration_bin is not None:
            b_t = np.arange(bsz, dtype=np.int64)[valid_time]
            played_triples = batch.actions[b_t, batch.target_action_idx[valid_time]]
            t_logits, t_cache = self._time_head_forward(h_out[b_t], played_triples)
            t_max = np.max(t_logits, axis=-1, keepdims=True)
            t_shift = t_logits - t_max
            t_exp = np.exp(t_shift)
            t_sum = np.sum(t_exp, axis=-1, keepdims=True)
            t_probs = t_exp / t_sum
            t_log_probs = t_shift - np.log(t_sum)
            t_targets = batch.target_duration_bin[valid_time]
            time_loss = float(-np.mean(t_log_probs[np.arange(n_time), t_targets]))

            dt_logits = t_probs * dt(time_loss_weight / n_time)
            dt_logits[np.arange(n_time), t_targets] -= dt(time_loss_weight / n_time)
            dt_act, grads["time_w2"], grads["time_b2"] = _linear_bwd(
                dt_logits, t_cache["t_act"], p["time_w2"]
            )
            dt_h1 = _gelu_bwd(dt_act, t_cache["t_gelu_cache"])
            dfeat, grads["time_w1"], grads["time_b1"] = _linear_bwd(
                dt_h1, t_cache["feat"], p["time_w1"]
            )
            d = cfg.d_model
            d_pooled = dfeat[:, :d]
            d_src_h = dfeat[:, d : 2 * d]
            d_dst_h = dfeat[:, 2 * d : 3 * d]
            d_promo_e = dfeat[:, 3 * d :]

            dh_out[b_t] += (d_pooled / dt(64.0))[:, None, :]
            np.add.at(dh_out, (b_t, played_triples[:, 0]), d_src_h)
            np.add.at(dh_out, (b_t, played_triples[:, 1]), d_dst_h)
            np.add.at(grads["time_promo_emb"], played_triples[:, 2], d_promo_e)
        else:
            time_loss = 0.0

        # Policy head backward into H_out
        if batch.actions.shape[1] > 0:
            s_m = pol_cache["s_m"]
            t_m = pol_cache["t_m"]
            inv_sqrt_d = pol_cache["inv_sqrt_d"]
            is_promo = pol_cache["is_promo"]
            p_idx_m1 = pol_cache["p_idx_m1"]
            dl3 = dlogits[:, :, None]

            ds_m = dl3 * (t_m * inv_sqrt_d + pol_cache["ps"] * inv_sqrt_d)
            dt_m = dl3 * (s_m * inv_sqrt_d + pol_cache["pd"] * inv_sqrt_d)

            if np.any(is_promo):
                p_flat = p_idx_m1[is_promo]
                dl_p = dlogits[is_promo]
                np.add.at(grads["pol_promo_b"], p_flat, dl_p)
                np.add.at(grads["pol_promo_src"], p_flat, dl_p[:, None] * s_m[is_promo] * inv_sqrt_d)
                np.add.at(grads["pol_promo_dst"], p_flat, dl_p[:, None] * t_m[is_promo] * inv_sqrt_d)

            prof_cache = pol_cache["prof_cache"]
            if prof_cache:
                desc = prof_cache["desc"]
                pv = prof_cache["player_vectors"]
                ddesc = dl3 * pv[:, None, :]
                dpre = ddesc * (dt(1.0) - desc * desc)
                ds_m = ds_m + dpre @ p["prof_src_w"].T
                dt_m = dt_m + dpre @ p["prof_dst_w"].T
                dpre_2d = dpre.reshape(-1, cfg.d_policy)
                grads["prof_src_w"] = s_m.reshape(-1, cfg.d_policy).T @ dpre_2d
                grads["prof_dst_w"] = t_m.reshape(-1, cfg.d_policy).T @ dpre_2d
                grads["prof_b"] = np.sum(dpre_2d, axis=0)
                np.add.at(grads["prof_promo_w"], batch.actions[:, :, 2].reshape(-1), dpre_2d)

            ds_all = np.zeros_like(pol_cache["s_all"])
            dt_all = np.zeros_like(pol_cache["t_all"])
            b_idx = np.arange(bsz, dtype=np.int64)[:, None]
            np.add.at(ds_all, (b_idx, batch.actions[:, :, 0]), ds_m)
            np.add.at(dt_all, (b_idx, batch.actions[:, :, 1]), dt_m)

            dh_src, grads["pol_src_w"], grads["pol_src_b"] = _linear_bwd(
                ds_all, h_out, p["pol_src_w"]
            )
            dh_dst, grads["pol_dst_w"], grads["pol_dst_b"] = _linear_bwd(
                dt_all, h_out, p["pol_dst_w"]
            )
            dh_out = dh_out + dh_src + dh_dst

        self._encode_backward(dh_out, enc_cache, grads)

        total_loss = policy_loss + time_loss_weight * time_loss
        losses = {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "time_loss": time_loss,
        }
        return losses, grads

    def adamw_step(
        self,
        grads: Mapping[str, NDArray[Any]],
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        grad_clip: Optional[float] = 1.0,
    ) -> float:
        """Apply one AdamW update across all learned parameters."""
        dt = self.dtype
        total_sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
        grad_norm = math.sqrt(total_sq)
        scale = 1.0
        if grad_clip is not None and grad_norm > grad_clip and grad_norm > 0.0:
            scale = grad_clip / grad_norm

        self._opt_step += 1
        bc1 = 1.0 - beta1**self._opt_step
        bc2 = 1.0 - beta2**self._opt_step

        for name, param in self.params.items():
            g = grads[name] * dt(scale)
            m = self._opt_m.get(name)
            if m is None:
                m = np.zeros_like(param)
                v = np.zeros_like(param)
                self._opt_m[name] = m
                self._opt_v[name] = v
            else:
                v = self._opt_v[name]

            m *= dt(beta1)
            m += dt(1.0 - beta1) * g
            v *= dt(beta2)
            v += dt(1.0 - beta2) * (g * g)

            if weight_decay > 0.0 and param.ndim >= 2:
                param -= dt(lr * weight_decay) * param

            m_hat = m / dt(bc1)
            v_hat = v / dt(bc2)
            param -= dt(lr) * m_hat / (np.sqrt(v_hat) + dt(eps))

        return grad_norm

    def fit(
        self,
        train_inputs: Sequence[DecisionInput | Mapping[str, Any]],
        train_labels: Sequence[Mapping[str, Any]],
        epochs: int = 4,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        time_loss_weight: float = 0.25,
        fit_scaler: bool = True,
        shuffle: bool = True,
    ) -> list[dict[str, float]]:
        """Fit the compact model on training inputs and aligned labels."""
        if len(train_inputs) != len(train_labels):
            raise ValueError("train_inputs and train_labels must match in length")
        if not train_inputs:
            raise ValueError("Cannot fit on empty training records")

        encoded = [encode_compact_input(r) for r in train_inputs]
        if fit_scaler:
            raw_ctx = np.stack([item.context for item in encoded], axis=0)
            self.scaler = ContextScaler.fit(raw_ctx)

        rng = np.random.default_rng(self.config.seed)
        history: list[dict[str, float]] = []
        n = len(encoded)
        for epoch in range(epochs):
            order = rng.permutation(n) if shuffle else np.arange(n)
            ep_pol = 0.0
            ep_time = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                batch = collate_compact_batch(
                    [encoded[i] for i in idx],
                    self.scaler,
                    labels=[train_labels[i] for i in idx],
                    bin_edges=self.config.duration_bin_edges,
                    dtype=self.dtype,
                )
                losses, grads = self.compute_loss_and_grads(batch, time_loss_weight=time_loss_weight)
                self.adamw_step(grads, lr=lr, weight_decay=weight_decay)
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

    def predict_batch(
        self,
        records: Sequence[DecisionInput | Mapping[str, Any]],
        player_vectors: Optional[NDArray[np.floating]] = None,
    ) -> list[dict[str, Any]]:
        """Run inference and emit scorer.py-compatible predictions."""
        if not records:
            return []
        encoded = [encode_compact_input(r) for r in records]
        batch = collate_compact_batch(
            encoded,
            self.scaler,
            labels=None,
            bin_edges=self.config.duration_bin_edges,
            player_vectors=player_vectors,
            dtype=self.dtype,
        )
        h_out, _ = self._encode_forward(batch.squares, batch.context)
        probs, _, _ = self._policy_logits_forward(
            h_out, batch.actions, batch.action_mask, batch.player_vectors
        )

        bsz, max_m = probs.shape
        pred_durations: Optional[NDArray[np.float64]] = None
        if max_m > 0:
            t_logits, _ = self._time_head_forward(h_out, batch.actions)
            t_max = np.max(t_logits, axis=-1, keepdims=True)
            t_exp = np.exp(t_logits - t_max)
            t_probs = t_exp / np.sum(t_exp, axis=-1, keepdims=True)
            reps = np.asarray(self.config.duration_bin_reps, dtype=np.float64)
            move_dur = np.sum(t_probs.astype(np.float64) * reps, axis=-1)  # (B, M)
            pred_durations = np.sum(probs.astype(np.float64) * move_dur, axis=-1)

        out: list[dict[str, Any]] = []
        for b, (rec, item) in enumerate(zip(records, encoded, strict=True)):
            row = vars(rec) if isinstance(rec, DecisionInput) else rec
            m = len(item.legal_uci)
            if m == 0:
                move_probs: dict[str, float] = {}
                dur = None
            else:
                p_row = probs[b, :m].astype(np.float64)
                p_sum = float(np.sum(p_row))
                if p_sum > 0.0:
                    p_row = p_row / p_sum
                move_probs = {uci: float(val) for uci, val in zip(item.legal_uci, p_row, strict=True)}
                dur = float(pred_durations[b]) if pred_durations is not None else None
            out.append(
                {
                    "decision_id": row["decision_id"],
                    "model_id": self.config.model_id,
                    "model_revision": self.config.model_revision,
                    "probs": move_probs,
                    "predicted_duration_sec": dur,
                }
            )
        return out

    def predict(
        self,
        records: Sequence[DecisionInput | Mapping[str, Any]],
        batch_size: int = 64,
        player_vectors: Optional[NDArray[np.floating]] = None,
    ) -> list[dict[str, Any]]:
        """Predict in batches over an arbitrary sequence of records."""
        results: list[dict[str, Any]] = []
        for start in range(0, len(records), batch_size):
            pv_slice = None if player_vectors is None else player_vectors[start : start + batch_size]
            results.extend(self.predict_batch(records[start : start + batch_size], player_vectors=pv_slice))
        return results

    def save(self, checkpoint_dir: Path | str) -> Path:
        """Save config, train-fitted scaler, optimizer state, and parameters atomically."""
        cdir = Path(checkpoint_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "config": asdict(self.config),
            "scaler": self.scaler.to_dict(),
            "dtype": np.dtype(self.dtype).name,
            "opt_step": self._opt_step,
            "parameter_count": self.parameter_count(),
        }
        meta_path = cdir / "metadata.json"
        tmp_meta = cdir / "metadata.json.tmp"
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        tmp_meta.replace(meta_path)

        arrays: dict[str, NDArray[Any]] = dict(self.params)
        for k, v in self._opt_m.items():
            arrays[f"__m_{k}"] = v
        for k, v in self._opt_v.items():
            arrays[f"__v_{k}"] = v

        weights_path = cdir / "weights.npz"
        tmp_weights = cdir / "weights.tmp.npz"
        with tmp_weights.open("wb") as fh:
            np.savez(fh, **arrays)
        tmp_weights.replace(weights_path)
        return cdir

    @classmethod
    def load(cls, checkpoint_dir: Path | str) -> "CompactLegalMoveModel":
        """Reload model weights, train-fitted scaler, and optimizer state from checkpoint_dir."""
        cdir = Path(checkpoint_dir)
        meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
        cfg_dict = dict(meta["config"])
        cfg_dict["duration_bin_edges"] = tuple(cfg_dict["duration_bin_edges"])
        cfg_dict["duration_bin_reps"] = tuple(cfg_dict["duration_bin_reps"])
        cfg = CompactModelConfig(**cfg_dict)
        scaler = ContextScaler.from_dict(meta["scaler"])
        dtype = np.dtype(meta.get("dtype", "float32")).type

        model = cls(config=cfg, scaler=scaler, dtype=dtype)
        model._opt_step = int(meta.get("opt_step", 0))
        with np.load(cdir / "weights.npz") as npz:
            for key in model.params:
                model.params[key] = npz[key].astype(dtype, copy=True)
            for key in model.params:
                mk = f"__m_{key}"
                vk = f"__v_{key}"
                if mk in npz and vk in npz:
                    model._opt_m[key] = npz[mk].astype(dtype, copy=True)
                    model._opt_v[key] = npz[vk].astype(dtype, copy=True)
        return model
