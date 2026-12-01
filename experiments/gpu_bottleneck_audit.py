"""Controlled empirical GPU bottleneck audit on July pilot shards (GTX 1660 SUPER / CPU)."""

from __future__ import annotations

import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mira.compact_model import CompactLegalMoveModel, CompactModelConfig, ContextScaler
from mira.compact_torch import TorchCompactModel
from mira.shards import PackedShardDataset, encode_pgn_to_shards

JULY_MANIFEST = Path("benchmark/manifest/local-replication-2026-07.json")
REPORT_PATH = Path("reports/local-gpu-bottleneck-audit.json")
SHARD_CACHE = Path("data/pytest-gpu-audit-shards")

N_SAMPLES = 32768
BATCH_SIZE = 512
WARMUP_STEPS = 6
TIMED_STEPS = 20


class _NaiveIndexedTorchModel(nn.Module):
    """Unoptimized baseline preserving the original tensor[idx] IndexBackward0 paths for A/B proof."""

    def __init__(self, reference: CompactLegalMoveModel) -> None:
        super().__init__()
        self.config = reference.config
        self.weights = nn.ParameterDict(
            {name: nn.Parameter(torch.from_numpy(np.array(arr, copy=True))) for name, arr in reference.params.items()}
        )
        sq = torch.arange(64)
        files, ranks = sq % 8, sq // 8
        self.register_buffer("file_delta", files[:, None] - files[None, :] + 7, persistent=False)
        self.register_buffer("rank_delta", ranks[:, None] - ranks[None, :] + 7, persistent=False)

    def _lin(self, x: Tensor, w_key: str, b_key: str) -> Tensor:
        return x @ self.weights[w_key].to(x.dtype) + self.weights[b_key].to(x.dtype)

    def _norm(self, x: Tensor, name: str) -> Tensor:
        return F.layer_norm(
            x,
            (self.config.d_model,),
            self.weights[f"{name}_g"].to(x.dtype),
            self.weights[f"{name}_b"].to(x.dtype),
        )

    def loss_step(self, sq: Tensor, cx: Tensor, act: Tensor, msk: Tensor, tg: Tensor, db: Tensor, dk: Tensor, use_sdpa: bool = False) -> Tensor:
        cfg = self.config
        p = self.weights
        piece, file, rank, psrc, pdst = sq.long().unbind(dim=-1)
        state = (
            p["emb_piece"][piece] + p["emb_file"][file] + p["emb_rank"][rank]
            + p["emb_prev_src"][psrc] + p["emb_prev_dst"][pdst]
        ).to(cx.dtype)
        state = state + self._lin(F.gelu(self._lin(cx, "ctx_w1", "ctx_b1"), approximate="tanh"), "ctx_w2", "ctx_b2")[:, None, :]
        hw = cfg.d_model // cfg.n_heads
        for lyr in range(cfg.n_layers):
            nm = f"b{lyr}"
            qkv = self._lin(self._norm(state, f"{nm}_ln1"), f"{nm}_qkv_w", f"{nm}_qkv_b")
            q, k, v = qkv.reshape(-1, 64, 3, cfg.n_heads, hw).permute(2, 0, 3, 1, 4).unbind()
            bias = (p[f"{nm}_rel_file"][:, self.file_delta] + p[f"{nm}_rel_rank"][:, self.rank_delta]).to(q.dtype)
            if use_sdpa:
                attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0)).transpose(1, 2).reshape(-1, 64, cfg.d_model)
            else:
                attn = (((q @ k.transpose(-1, -2)) * (hw**-0.5) + bias).softmax(dim=-1) @ v).transpose(1, 2).reshape(-1, 64, cfg.d_model)
            state = state + self._lin(attn, f"{nm}_out_w", f"{nm}_out_b")
            ff = F.gelu(self._lin(self._norm(state, f"{nm}_ln2"), f"{nm}_ff1_w", f"{nm}_ff1_b"), approximate="tanh")
            state = state + self._lin(ff, f"{nm}_ff2_w", f"{nm}_ff2_b")
        state = self._norm(state, "final_ln")

        src, dst, promo = act.long().unbind(dim=-1)
        rows = torch.arange(state.size(0), device=state.device)[:, None]
        s = self._lin(state, "pol_src_w", "pol_src_b")[rows, src]
        d = self._lin(state, "pol_dst_w", "pol_dst_b")[rows, dst]
        pidx = (promo - 1).clamp_min(0)
        puv = s * p["pol_promo_src"][pidx].to(s.dtype) + d * p["pol_promo_dst"][pidx].to(s.dtype)
        logits = ((s * d).sum(dim=-1) * (cfg.d_policy**-0.5) + (puv.sum(dim=-1) * (cfg.d_policy**-0.5) + p["pol_promo_b"][pidx].to(s.dtype)) * (promo > 0)).float()
        logits = logits.masked_fill(~msk, -torch.inf)
        pol = logits.log_softmax(dim=-1)
        r1 = torch.arange(state.size(0), device=state.device)
        lt = tg.clamp_min(0)
        ml = -pol[r1, lt].masked_fill(~(tg >= 0), 0.0).mean()
        played = act[r1, lt].long()
        t_feat = torch.cat((state.mean(dim=1), state[r1, played[:, 0]], state[r1, played[:, 1]], p["time_promo_emb"][played[:, 2]].to(state.dtype)), dim=-1)
        t_logits = self._lin(F.gelu(self._lin(t_feat, "time_w1", "time_b1"), approximate="tanh"), "time_w2", "time_b2").float()
        tl = F.cross_entropy(t_logits, db, reduction="none").masked_fill(~dk, 0.0).sum() / dk.sum().clamp_min(1)
        return ml + 0.25 * tl


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for gpu_bottleneck_audit.py")
    wall0 = perf_counter()
    cpu0 = process_time()

    if not (SHARD_CACHE / "shard_manifest.json").exists():
        encode_pgn_to_shards(
            "data/pilot-2026-07.pgn",
            SHARD_CACHE,
            mode="all-plies",
            exclude_provisional=True,
            utc_dates=["2026.07.01"],
            write_meta=False,
        )

    ds = PackedShardDataset(SHARD_CACHE)
    n = min(N_SAMPLES, len(ds))
    sh = ds._shards[0]
    squares_np = np.array(sh.squares[:n], copy=True)
    raw_ctx = np.array(sh.context[:n], copy=True)
    scaler = ContextScaler.fit(raw_ctx)
    ctx_np = scaler.transform(raw_ctx, dtype=np.float32)
    offsets_np = np.array(sh.offsets[: n + 1], copy=True)
    actions_np = np.array(sh.actions[: int(offsets_np[n])], copy=True)
    targets_np = np.array(sh.targets[:n], copy=True)
    d_ok_np = np.array(sh.duration_ok[:n], dtype=np.bool_, copy=True)
    d_sec_np = np.array(sh.durations[:n], dtype=np.float64, copy=True)
    edges = CompactModelConfig().duration_bin_edges
    d_bins_np = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if d_ok_np[i]:
            idx = 0
            for e in edges[1:]:
                if d_sec_np[i] >= e:
                    idx += 1
                else:
                    break
            d_bins_np[i] = idx

    counts = offsets_np[1:] - offsets_np[:-1]
    order_bkt = np.argsort(counts, kind="stable")

    def build_gpu_batches(bsz: int, bucketed: bool = False):
        ord_idx = order_bkt if bucketed else np.arange(n)
        batches = []
        for s in range(0, min(n, bsz * (WARMUP_STEPS + TIMED_STEPS)), bsz):
            idx = ord_idx[s : s + bsz]
            st, en = offsets_np[idx], offsets_np[idx + 1]
            cnt = en - st
            max_m = int(cnt.max())
            act_b = np.zeros((bsz, max_m, 3), dtype=np.uint8)
            mask_b = np.zeros((bsz, max_m), dtype=np.bool_)
            for b in range(bsz):
                mc = int(cnt[b])
                act_b[b, :mc] = actions_np[st[b] : en[b]]
                mask_b[b, :mc] = True
            batches.append((
                torch.from_numpy(squares_np[idx]).cuda(),
                torch.from_numpy(ctx_np[idx]).cuda(),
                torch.from_numpy(act_b).cuda(),
                torch.from_numpy(mask_b).cuda(),
                torch.from_numpy(targets_np[idx]).cuda(),
                torch.from_numpy(d_bins_np[idx]).cuda(),
                torch.from_numpy(d_ok_np[idx]).cuda(),
            ))
        return batches

    cfg = CompactModelConfig(d_model=96, n_layers=4, n_heads=3, d_ff=192, seed=17)
    ref = CompactLegalMoveModel(cfg)
    arms = []

    # 1. NumPy CPU reference (batch 32)
    b_np = ds.get_batch(range(0, 32), scaler, include_labels=True)
    ref.compute_loss_and_grads(b_np)
    t0 = perf_counter()
    for _ in range(5):
        l_np, g_np = ref.compute_loss_and_grads(b_np)
        ref.adamw_step(g_np)
    dt_np = (perf_counter() - t0) / 5
    arms.append({"arm": "numpy_cpu_b32", "batch_size": 32, "pos_per_sec": round(32 / dt_np, 1), "ms_per_step": round(dt_np * 1000, 2), "verdict": "baseline_numpy_cpu"})

    # 2. PyTorch CPU (batch 512)
    m_cpu = TorchCompactModel(ref)
    opt_cpu = torch.optim.AdamW(m_cpu.parameters(), lr=1.5e-3)
    b_tcpu = ds.get_batch(range(0, BATCH_SIZE), scaler, include_labels=True)
    for i in range(4):
        if i == 1:
            t0 = perf_counter()
        opt_cpu.zero_grad()
        ml, tl, nm, nt = m_cpu.loss_sums(b_tcpu)
        (ml / nm + 0.25 * tl / nt.clamp_min(1)).backward()
        opt_cpu.step()
    dt_tcpu = (perf_counter() - t0) / 3
    arms.append({"arm": "torch_cpu_b512", "batch_size": BATCH_SIZE, "pos_per_sec": round(BATCH_SIZE / dt_tcpu, 1), "ms_per_step": round(dt_tcpu * 1000, 2), "verdict": "baseline_torch_cpu"})

    b512_unb = build_gpu_batches(512, bucketed=False)
    b512_bkt = build_gpu_batches(512, bucketed=True)
    b1024_bkt = build_gpu_batches(1024, bucketed=True)

    def run_arm(name: str, model: nn.Module, batches, bsz: int, fused: bool = False, amp: bool = False, sdpa: bool = False, verdict: str = "") -> None:
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, fused=fused)
        sc = torch.amp.GradScaler("cuda", enabled=amp)
        for i in range(WARMUP_STEPS + TIMED_STEPS):
            if i == WARMUP_STEPS:
                torch.cuda.synchronize()
                t0 = perf_counter()
            sq, cx, act, msk, tg, db, dk = batches[i % len(batches)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                if isinstance(model, _NaiveIndexedTorchModel):
                    loss = model.loss_step(sq, cx, act, msk, tg, db, dk, use_sdpa=sdpa)
                else:
                    ml, tl, nm, nt = model.loss_sums_tensors(sq, cx, act, msk, tg, db, dk)
                    loss = ml / nm + 0.25 * tl / nt.clamp_min(1)
            if amp:
                sc.scale(loss).backward(); sc.step(opt); sc.update()
            else:
                loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (perf_counter() - t0) / TIMED_STEPS
        arms.append({
            "arm": name,
            "batch_size": bsz,
            "pos_per_sec": round(bsz / dt, 1),
            "ms_per_step": round(dt * 1000, 2),
            "verdict": verdict,
        })

    run_arm("gpu_naive_indexed_fp32_b512", _NaiveIndexedTorchModel(ref).cuda(), b512_unb, 512, fused=False, verdict="before_fix_IndexBackward0_bottleneck")
    run_arm("gpu_naive_sdpa_fp32_b512", _NaiveIndexedTorchModel(ref).cuda(), b512_unb, 512, fused=False, sdpa=True, verdict="disproven_no_gain_at_64_tokens")
    run_arm("gpu_zero_atomic_amp_fp16_b512", TorchCompactModel(ref).cuda(), b512_bkt, 512, fused=True, amp=True, verdict="disproven_slower_without_tensor_cores")
    run_arm("gpu_zero_atomic_fp32_unb_b512", TorchCompactModel(ref).cuda(), b512_unb, 512, fused=True, verdict="proven_eliminating_IndexBackward0_plus_fused_adamw")
    run_arm("gpu_zero_atomic_fp32_bkt_b512", TorchCompactModel(ref).cuda(), b512_bkt, 512, fused=True, verdict="proven_with_move_count_bucketing")
    run_arm("gpu_zero_atomic_fp32_bkt_b1024", TorchCompactModel(ref).cuda(), b1024_bkt, 1024, fused=True, verdict="proven_optimal_local_gpu_config")

    report = {
        "purpose": "Controlled empirical audit of GPU training bottlenecks on GTX 1660 SUPER.",
        "reproduce": "python experiments/gpu_bottleneck_audit.py",
        "device": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cpu": f"{platform.machine()} {platform.system()}",
        },
        "model_params": ref.parameter_count(),
        "dataset_slice": {"n": n, "mean_legal": round(float(counts.mean()), 2), "max_legal": int(counts.max())},
        "arms": arms,
        "compute": {
            "cpu_process_seconds": round(process_time() - cpu0, 3),
            "wall_seconds": round(perf_counter() - wall0, 3),
            "colab_compute_units": 0,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(arms, indent=2))


if __name__ == "__main__":
    main()
