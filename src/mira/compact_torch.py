"""Autograd backend for the compact move policy and duration head."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mira.compact_model import CompactBatch, CompactLegalMoveModel


class TorchCompactModel(nn.Module):
    """Use the CPU reference's architecture and named weights on CPU or CUDA."""

    def __init__(self, reference: CompactLegalMoveModel) -> None:
        super().__init__()
        self.config = reference.config
        self.scaler = reference.scaler
        self.weights = nn.ParameterDict({
            name: nn.Parameter(torch.from_numpy(array.copy()))
            for name, array in reference.params.items()
        })
        squares = torch.arange(64)
        files, ranks = squares % 8, squares // 8
        self.register_buffer("file_delta", files[:, None] - files[None, :] + 7, persistent=False)
        self.register_buffer("rank_delta", ranks[:, None] - ranks[None, :] + 7, persistent=False)

    def _tensor(self, array: np.ndarray) -> Tensor:
        return torch.as_tensor(array, device=self.file_delta.device)

    def _affine(self, x: Tensor, name: str, suffix: str = "") -> Tensor:
        return x @ self.weights[f"{name}_w{suffix}"] + self.weights[f"{name}_b{suffix}"]

    def _norm(self, x: Tensor, name: str) -> Tensor:
        return F.layer_norm(x, (self.config.d_model,), self.weights[f"{name}_g"], self.weights[f"{name}_b"])

    def encode(self, squares: Tensor, context: Tensor) -> Tensor:
        cfg = self.config
        piece, file, rank, previous_source, previous_destination = squares.unbind(dim=-1)
        p = self.weights
        state = (
            p["emb_piece"][piece] + p["emb_file"][file] + p["emb_rank"][rank]
            + p["emb_prev_src"][previous_source] + p["emb_prev_dst"][previous_destination]
        )
        context_state = self._affine(F.gelu(self._affine(context, "ctx", "1"), approximate="tanh"), "ctx", "2")
        state = state + context_state[:, None, :]
        head_width = cfg.d_model // cfg.n_heads
        for layer in range(cfg.n_layers):
            name = f"b{layer}"
            normalized = self._norm(state, f"{name}_ln1")
            qkv = self._affine(normalized, f"{name}_qkv")
            q, k, v = qkv.reshape(-1, 64, 3, cfg.n_heads, head_width).permute(2, 0, 3, 1, 4).unbind()
            bias = p[f"{name}_rel_file"][:, self.file_delta] + p[f"{name}_rel_rank"][:, self.rank_delta]
            scores = (q @ k.transpose(-1, -2)).to(state.dtype) * head_width**-0.5 + bias
            attention = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(-1, 64, cfg.d_model)
            state = state + self._affine(attention, f"{name}_out")
            ff = self._affine(self._norm(state, f"{name}_ln2"), f"{name}_ff1")
            state = state + self._affine(F.gelu(ff, approximate="tanh"), f"{name}_ff2")
        return self._norm(state, "final_ln")

    def _policy(
        self, state: Tensor, actions: Tensor, mask: Tensor, player_vectors: Tensor | None,
    ) -> Tensor:
        if actions.size(1) == 0:
            return state[:, :0, 0]
        p = self.weights
        source, destination, promotion = actions.unbind(dim=-1)
        rows = torch.arange(state.size(0), device=state.device)[:, None]
        s = self._affine(state, "pol_src")[rows, source]
        d = self._affine(state, "pol_dst")[rows, destination]
        is_promotion = promotion > 0
        promo_index = (promotion - 1).clamp_min(0)
        promo_uv = s * p["pol_promo_src"][promo_index] + d * p["pol_promo_dst"][promo_index]
        scale = self.config.d_policy**-0.5
        logits = (s * d).sum(dim=-1) * scale
        logits = logits + (promo_uv.sum(dim=-1) * scale + p["pol_promo_b"][promo_index]) * is_promotion
        if self.config.include_profile_descriptor and player_vectors is not None:
            descriptor = s @ p["prof_src_w"] + d @ p["prof_dst_w"] + p["prof_promo_w"][promotion] + p["prof_b"]
            logits = logits + (descriptor.tanh() * player_vectors[:, None, :]).sum(dim=-1)
        logits = logits.to(state.dtype).masked_fill(~mask, -torch.inf)
        logits = torch.where(mask.any(dim=-1, keepdim=True), logits, 0.0)
        return logits.log_softmax(dim=-1).masked_fill(~mask, -torch.inf)

    def _duration_logits(self, state: Tensor, actions: Tensor) -> Tensor:
        source, destination, promotion = actions.unbind(dim=-1)
        rows = torch.arange(state.size(0), device=state.device)[:, None]
        pooled = state.mean(dim=1, keepdim=True).expand(-1, actions.size(1), -1)
        features = torch.cat((
            pooled, state[rows, source], state[rows, destination], self.weights["time_promo_emb"][promotion],
        ), dim=-1)
        hidden = F.gelu(self._affine(features, "time", "1"), approximate="tanh")
        return self._affine(hidden, "time", "2").to(state.dtype)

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
        if batch.target_action_idx is None or batch.target_duration_bin is None or batch.duration_mask is None:
            raise ValueError("Training requires collated move and duration labels")
        state = self.encode(self._tensor(batch.squares), self._tensor(batch.context))
        actions, mask = self._tensor(batch.actions), self._tensor(batch.action_mask)
        profiles = None if batch.player_vectors is None else self._tensor(batch.player_vectors)
        targets = self._tensor(batch.target_action_idx)
        move_valid = targets >= 0
        time_valid = self._tensor(batch.duration_mask) & move_valid
        if actions.size(1) == 0:
            zero = state.sum() * 0
            return zero, zero, move_valid.sum(), time_valid.sum()
        rows = torch.arange(state.size(0), device=state.device)
        legal_targets = targets.clamp_min(0)
        policy = self._policy(state, actions, mask, profiles)
        move_loss = -policy[rows, legal_targets].masked_fill(~move_valid, 0.0).sum()
        played = actions[rows, legal_targets].unsqueeze(1)
        conditional = self._duration_logits(state, played).squeeze(1)
        time_loss = F.cross_entropy(conditional, self._tensor(batch.target_duration_bin), reduction="none")
        return move_loss, time_loss.masked_fill(~time_valid, 0.0).sum(), move_valid.sum(), time_valid.sum()
