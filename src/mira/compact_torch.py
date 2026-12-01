"""PyTorch autograd backend and GPU trainer for the compact move policy and duration head."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mira.compact_inputs import PROMOTION_CHOICES
from mira.compact_model import CompactBatch, CompactLegalMoveModel, ContextScaler, duration_to_bin

_NUM_PIECES = 13
_NUM_PROMOS = len(PROMOTION_CHOICES)


class TorchCompactModel(nn.Module):
    """Use the CPU reference's architecture and named weights on CPU or CUDA.

    Replaces high-contention CUDA scatter-add indexers (``IndexBackward0``) with
    static coordinate sums, linear 0/1 flag blends, and one-hot matrix multiplies
    while preserving exact mathematical equivalence to ``CompactLegalMoveModel``.
    """

    def __init__(self, reference: CompactLegalMoveModel) -> None:
        super().__init__()
        self.config = reference.config
        self.scaler = reference.scaler
        self.weights = nn.ParameterDict(
            {
                name: nn.Parameter(torch.from_numpy(np.array(array, copy=True)))
                for name, array in reference.params.items()
            }
        )
        squares = torch.arange(64, dtype=torch.long)
        files, ranks = squares % 8, squares // 8
        self.register_buffer("static_files", files, persistent=False)
        self.register_buffer("static_ranks", ranks, persistent=False)
        file_delta = files[:, None] - files[None, :] + 7
        rank_delta = ranks[:, None] - ranks[None, :] + 7
        self.register_buffer(
            "file_delta_oh",
            F.one_hot(file_delta.reshape(-1), 15).float().T,
            persistent=False,
        )
        self.register_buffer(
            "rank_delta_oh",
            F.one_hot(rank_delta.reshape(-1), 15).float().T,
            persistent=False,
        )

    def _tensor(self, array: np.ndarray) -> Tensor:
        return torch.as_tensor(np.ascontiguousarray(array), device=self.static_files.device)

    def _affine(self, x: Tensor, name: str, suffix: str = "") -> Tensor:
        w = self.weights[f"{name}_w{suffix}"].to(x.dtype)
        b = self.weights[f"{name}_b{suffix}"].to(x.dtype)
        return x @ w + b

    def _norm(self, x: Tensor, name: str) -> Tensor:
        return F.layer_norm(
            x,
            (self.config.d_model,),
            self.weights[f"{name}_g"].to(x.dtype),
            self.weights[f"{name}_b"].to(x.dtype),
        )

    def encode(self, squares: Tensor, context: Tensor) -> Tensor:
        cfg = self.config
        p = self.weights
        sq = squares.long()
        piece, _file, _rank, previous_source, previous_destination = sq.unbind(dim=-1)

        coord_emb = p["emb_file"][self.static_files] + p["emb_rank"][self.static_ranks]
        piece_emb = F.one_hot(piece, _NUM_PIECES).to(context.dtype) @ p["emb_piece"].to(context.dtype)
        ps = previous_source.unsqueeze(-1).to(context.dtype)
        pd = previous_destination.unsqueeze(-1).to(context.dtype)
        emb_ps = p["emb_prev_src"].to(context.dtype)
        emb_pd = p["emb_prev_dst"].to(context.dtype)
        prev_src_emb = emb_ps[0] + ps * (emb_ps[1] - emb_ps[0])
        prev_dst_emb = emb_pd[0] + pd * (emb_pd[1] - emb_pd[0])

        context_state = self._affine(
            F.gelu(self._affine(context, "ctx", "1"), approximate="tanh"), "ctx", "2"
        )
        state = coord_emb.to(context.dtype).unsqueeze(0) + piece_emb + prev_src_emb + prev_dst_emb + context_state[:, None, :]

        head_width = cfg.d_model // cfg.n_heads
        file_oh = self.file_delta_oh.to(state.dtype)
        rank_oh = self.rank_delta_oh.to(state.dtype)
        inv_sqrt_hd = head_width**-0.5

        for layer in range(cfg.n_layers):
            name = f"b{layer}"
            normalized = self._norm(state, f"{name}_ln1")
            qkv = self._affine(normalized, f"{name}_qkv")
            q, k, v = qkv.reshape(-1, 64, 3, cfg.n_heads, head_width).permute(2, 0, 3, 1, 4).unbind()
            bias = (
                (p[f"{name}_rel_file"].to(state.dtype) @ file_oh)
                + (p[f"{name}_rel_rank"].to(state.dtype) @ rank_oh)
            ).view(cfg.n_heads, 64, 64)
            scores = (q @ k.transpose(-1, -2)).to(state.dtype) * inv_sqrt_hd + bias
            attention = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(-1, 64, cfg.d_model)
            state = state + self._affine(attention, f"{name}_out")
            ff = self._affine(self._norm(state, f"{name}_ln2"), f"{name}_ff1")
            state = state + self._affine(F.gelu(ff, approximate="tanh"), f"{name}_ff2")
        return self._norm(state, "final_ln")

    def _policy(
        self, state: Tensor, actions: Tensor, mask: Tensor, player_vectors: Tensor | None
    ) -> Tensor:
        if actions.size(1) == 0:
            return state[:, :0, 0]
        p = self.weights
        act = actions.long()
        source, destination, promotion = act.unbind(dim=-1)
        s_all = self._affine(state, "pol_src")
        d_all = self._affine(state, "pol_dst")
        s = torch.bmm(F.one_hot(source, 64).to(s_all.dtype), s_all)
        d = torch.bmm(F.one_hot(destination, 64).to(d_all.dtype), d_all)

        is_promotion = (promotion > 0).to(state.dtype)
        promo_index = (promotion - 1).clamp_min(0)
        promo_oh = F.one_hot(promo_index, _NUM_PROMOS - 1).to(state.dtype)
        promo_src_v = promo_oh @ p["pol_promo_src"].to(state.dtype)
        promo_dst_v = promo_oh @ p["pol_promo_dst"].to(state.dtype)
        promo_b = promo_oh @ p["pol_promo_b"].to(state.dtype)
        promo_uv = s * promo_src_v + d * promo_dst_v

        scale = self.config.d_policy**-0.5
        logits = (s * d).sum(dim=-1) * scale
        logits = logits + (promo_uv.sum(dim=-1) * scale + promo_b) * is_promotion

        if self.config.include_profile_descriptor and player_vectors is not None:
            promo_full_oh = F.one_hot(promotion, _NUM_PROMOS).to(state.dtype)
            descriptor = (
                s @ p["prof_src_w"].to(state.dtype)
                + d @ p["prof_dst_w"].to(state.dtype)
                + promo_full_oh @ p["prof_promo_w"].to(state.dtype)
                + p["prof_b"].to(state.dtype)
            )
            logits = logits + (descriptor.tanh() * player_vectors.to(state.dtype)[:, None, :]).sum(dim=-1)

        logits = logits.float().masked_fill(~mask, -torch.inf)
        logits = torch.where(mask.any(dim=-1, keepdim=True), logits, 0.0)
        return logits.log_softmax(dim=-1).masked_fill(~mask, -torch.inf)

    def _duration_logits(self, state: Tensor, actions: Tensor) -> Tensor:
        act = actions.long()
        source, destination, promotion = act.unbind(dim=-1)
        pooled = state.mean(dim=1, keepdim=True).expand(-1, act.size(1), -1)
        h_src = torch.bmm(F.one_hot(source, 64).to(state.dtype), state)
        h_dst = torch.bmm(F.one_hot(destination, 64).to(state.dtype), state)
        promo_e = F.one_hot(promotion, _NUM_PROMOS).to(state.dtype) @ self.weights["time_promo_emb"].to(state.dtype)
        features = torch.cat((pooled, h_src, h_dst, promo_e), dim=-1)
        hidden = F.gelu(self._affine(features, "time", "1"), approximate="tanh")
        return self._affine(hidden, "time", "2").float()

    def forward(self, batch: CompactBatch) -> tuple[Tensor, Tensor]:
        """Return padded legal move log probabilities and the marginal duration distribution."""
        state = self.encode(self._tensor(batch.squares), self._tensor(batch.context))
        actions, mask = self._tensor(batch.actions), self._tensor(batch.action_mask)
        profiles = None if batch.player_vectors is None else self._tensor(batch.player_vectors)
        log_policy = self._policy(state, actions, mask, profiles)
        conditional_time = self._duration_logits(state, actions).softmax(dim=-1)
        return log_policy, (log_policy.exp().unsqueeze(-1) * conditional_time).sum(dim=1)

    def loss_sums(self, batch: CompactBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return move and duration loss sums followed by their valid-label counts."""
        if (
            batch.target_action_idx is None
            or batch.target_duration_bin is None
            or batch.duration_mask is None
        ):
            raise ValueError("Training requires collated move and duration labels")
        return self.loss_sums_tensors(
            self._tensor(batch.squares),
            self._tensor(batch.context),
            self._tensor(batch.actions),
            self._tensor(batch.action_mask),
            self._tensor(batch.target_action_idx),
            self._tensor(batch.target_duration_bin),
            self._tensor(batch.duration_mask),
            None if batch.player_vectors is None else self._tensor(batch.player_vectors),
        )

    def loss_sums_tensors(
        self,
        squares: Tensor,
        context: Tensor,
        actions: Tensor,
        mask: Tensor,
        targets: Tensor,
        duration_bins: Tensor,
        duration_mask: Tensor,
        player_vectors: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute move and duration loss sums directly from device tensors."""
        state = self.encode(squares, context)
        move_valid = targets >= 0
        time_valid = duration_mask & move_valid
        if actions.size(1) == 0:
            zero = state.sum() * 0
            return zero, zero, move_valid.sum(), time_valid.sum()
        rows = torch.arange(state.size(0), device=state.device)
        legal_targets = targets.clamp_min(0).long()
        policy = self._policy(state, actions, mask, player_vectors)
        move_loss = -policy[rows, legal_targets].masked_fill(~move_valid, 0.0).sum()
        played = actions[rows, legal_targets].unsqueeze(1)
        conditional = self._duration_logits(state, played).squeeze(1)
        time_loss = F.cross_entropy(conditional, duration_bins.long(), reduction="none")
        return move_loss, time_loss.masked_fill(~time_valid, 0.0).sum(), move_valid.sum(), time_valid.sum()

    def to_reference(self) -> CompactLegalMoveModel:
        """Copy trained weights and scaler back into a NumPy CompactLegalMoveModel."""
        ref = CompactLegalMoveModel(config=self.config, scaler=self.scaler)
        with torch.no_grad():
            for name, param in self.weights.items():
                ref.params[name] = param.detach().cpu().numpy().astype(ref.dtype, copy=True)
        return ref


def _prepare_gpu_shard_tensors(
    dataset: Any,
    scaler: ContextScaler,
    bin_edges: tuple[float, ...],
    device: torch.device,
) -> dict[str, Any]:
    """Flatten shard arrays for fast bucketed GPU batching."""
    squares_list = []
    ctx_list = []
    actions_list = []
    offsets_list = []
    targets_list = []
    d_ok_list = []
    d_sec_list = []
    act_base = 0
    for sh in dataset._shards:
        squares_list.append(np.asarray(sh.squares))
        ctx_list.append(np.asarray(sh.context))
        actions_list.append(np.asarray(sh.actions))
        off = np.asarray(sh.offsets, dtype=np.int64)
        offsets_list.append(off[:-1] + act_base)
        act_base += int(sh.actions.shape[0])
        targets_list.append(np.asarray(sh.targets))
        d_ok_list.append(np.asarray(sh.duration_ok, dtype=np.bool_))
        d_sec_list.append(np.asarray(sh.durations, dtype=np.float64))

    squares_np = np.concatenate(squares_list, axis=0)
    raw_ctx_np = np.concatenate(ctx_list, axis=0)
    ctx_np = scaler.transform(raw_ctx_np, dtype=np.float32)
    actions_np = np.concatenate(actions_list, axis=0)
    starts_np = np.concatenate(offsets_list, axis=0)
    ends_np = np.empty_like(starts_np)
    ends_np[:-1] = starts_np[1:]
    ends_np[-1] = act_base
    counts_np = ends_np - starts_np
    targets_np = np.concatenate(targets_list, axis=0)
    d_ok_np = np.concatenate(d_ok_list, axis=0)
    d_sec_np = np.concatenate(d_sec_list, axis=0)

    n = len(targets_np)
    d_bins_np = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if d_ok_np[i]:
            d_bins_np[i] = duration_to_bin(float(d_sec_np[i]), bin_edges)

    return {
        "n": n,
        "squares": squares_np,
        "context": ctx_np,
        "actions": actions_np,
        "starts": starts_np,
        "counts": counts_np,
        "targets": targets_np,
        "d_bins": d_bins_np,
        "d_ok": d_ok_np,
        "device": device,
    }


def _bucketed_batches(
    counts: np.ndarray, batch_size: int, rng: Optional[np.random.Generator]
) -> list[np.ndarray]:
    """Sort by legal move count (with small jitter when shuffling) to cut padding waste."""
    if rng is not None:
        jitter = rng.uniform(-1.5, 1.5, size=len(counts))
        order = np.argsort(counts.astype(np.float64) + jitter, kind="stable")
        batches = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
        rng.shuffle(batches)  # type: ignore[arg-type]
        return batches
    order = np.argsort(counts, kind="stable")
    return [order[s : s + batch_size] for s in range(0, len(order), batch_size)]


def fit_torch_on_shards(
    reference: CompactLegalMoveModel,
    dataset: Any,
    epochs: int = 2,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    time_loss_weight: float = 0.25,
    fit_scaler: bool = True,
    bucket_by_legal_moves: bool = False,
    device: Optional[str | torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[TorchCompactModel, list[dict[str, float]]]:
    """Train TorchCompactModel on memory-mapped Rust shards using empirically tuned GPU defaults."""
    if len(dataset) == 0:
        raise ValueError("Cannot train on empty shard dataset")
    if fit_scaler:
        reference.scaler = ContextScaler.fit(dataset.raw_contexts())

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TorchCompactModel(reference).to(dev)
    use_fused = dev.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=use_fused)
    use_amp = amp_dtype is not None and dev.type == "cuda"
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    arrays = _prepare_gpu_shard_tensors(dataset, reference.scaler, reference.config.duration_bin_edges, dev)
    n = arrays["n"]
    rng = np.random.default_rng(reference.config.seed)
    history: list[dict[str, float]] = []

    model.train()
    for epoch in range(epochs):
        if bucket_by_legal_moves:
            batches = _bucketed_batches(arrays["counts"], batch_size, rng)
        else:
            perm = rng.permutation(n)
            batches = [perm[s : s + batch_size] for s in range(0, n, batch_size)]

        ep_move = 0.0
        ep_time = 0.0
        n_move_tot = 0
        n_time_tot = 0

        for idx in batches:
            bsz = len(idx)
            cnt = arrays["counts"][idx]
            st = arrays["starts"][idx]
            max_m = int(cnt.max()) if cnt.size else 0
            act_b = np.zeros((bsz, max_m, 3), dtype=np.uint8)
            mask_b = np.zeros((bsz, max_m), dtype=np.bool_)
            for b in range(bsz):
                mc = int(cnt[b])
                if mc > 0:
                    act_b[b, :mc] = arrays["actions"][st[b] : st[b] + mc]
                    mask_b[b, :mc] = True

            sq_t = torch.from_numpy(arrays["squares"][idx]).to(dev, non_blocking=True)
            cx_t = torch.from_numpy(arrays["context"][idx]).to(dev, non_blocking=True)
            act_t = torch.from_numpy(act_b).to(dev, non_blocking=True)
            msk_t = torch.from_numpy(mask_b).to(dev, non_blocking=True)
            tg_t = torch.from_numpy(arrays["targets"][idx]).to(dev, non_blocking=True)
            db_t = torch.from_numpy(arrays["d_bins"][idx]).to(dev, non_blocking=True)
            dk_t = torch.from_numpy(arrays["d_ok"][idx]).to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                ml_sum, tl_sum, nm, nt = model.loss_sums_tensors(
                    sq_t, cx_t, act_t, msk_t, tg_t, db_t, dk_t
                )
                loss = ml_sum / nm.clamp_min(1) + time_loss_weight * tl_sum / nt.clamp_min(1)

            if scaler_amp.is_enabled():
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            ep_move += float(ml_sum.detach())
            ep_time += float(tl_sum.detach())
            n_move_tot += int(nm.detach())
            n_time_tot += int(nt.detach())

        history.append(
            {
                "epoch": float(epoch + 1),
                "policy_loss": ep_move / max(1, n_move_tot),
                "time_loss": ep_time / max(1, n_time_tot),
            }
        )

    return model, history


def predict_torch_on_shards(
    model: TorchCompactModel,
    dataset: Any,
    decision_ids: Sequence[str],
    batch_size: int = 512,
) -> list[dict[str, Any]]:
    """Run batched GPU/CPU inference on PackedShardDataset and emit scorer.py predictions."""
    from mira.shards import actions_to_legal_uci

    n = len(dataset)
    if len(decision_ids) != n:
        raise ValueError("decision_ids length must match shard dataset length")

    dev = model.static_files.device
    reps = torch.tensor(model.config.duration_bin_reps, device=dev, dtype=torch.float32)
    out: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch = dataset.get_batch(
                range(start, end),
                model.scaler,
                bin_edges=model.config.duration_bin_edges,
                include_labels=False,
                include_legal_uci=True,
            )
            log_pol, marginal_time = model.forward(batch)
            probs_np = log_pol.exp().cpu().numpy()
            dur_np = (marginal_time @ reps).cpu().numpy()
            for b in range(end - start):
                legal = batch.legal_uci[b]
                m = len(legal)
                if m == 0:
                    move_probs: dict[str, float] = {}
                    dur = None
                else:
                    p_row = probs_np[b, :m].astype(np.float64)
                    p_sum = float(np.sum(p_row))
                    if p_sum > 0.0:
                        p_row = p_row / p_sum
                    move_probs = {uci: float(val) for uci, val in zip(legal, p_row, strict=True)}
                    dur = float(dur_np[b])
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
