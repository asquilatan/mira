"""Scaled GTX 1660 SUPER training (8x192, ~2.50M params) on full July pilot shards."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
from time import perf_counter, process_time
from typing import Any

import numpy as np
import torch

from mira.compact_model import CompactLegalMoveModel, CompactModelConfig, ContextScaler
from mira.compact_torch import (
    TorchCompactModel,
    _bucketed_batches,
    _prepare_gpu_shard_tensors,
    predict_torch_on_shards,
)
from mira.schema import PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS
from mira.scorer import aggregate_slice, build_scorecard_summary, evaluate_per_decision, validate_predictions
from mira.shards import PackedShardDataset

TRAIN_SHARDS = Path("D:/mira_data/shards/pilot-2026-07-all")
EVAL_SHARDS = Path("D:/mira_data/shards/pilot-2026-08-eval")
CKPT_DIR = Path("D:/mira_data/checkpoints/compact_2500k_july_pilot")
REPORT_PATH = Path("reports/local-scale-brain-gpu-run.json")

SEED = 17
EPOCHS = 3
BATCH_SIZE = 512
LR_PEAK = 1.2e-3
LR_END = 1.5e-4
WARMUP_STEPS = 50
WEIGHT_DECAY = 1.0e-4
TIME_LOSS_WEIGHT = 0.25


def _summarize_slice(slice_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_decisions": slice_dict["n_decisions"],
        "n_games": slice_dict["n_games"],
        "n_movers": slice_dict["n_movers"],
        "top1": round(slice_dict["top1"], 6),
        "top3": round(slice_dict["top3"], 6),
        "mean_nll": round(slice_dict["mean_nll"], 6),
        "ece": round(slice_dict["ece"], 6),
        "timing_n": slice_dict["timing_n"],
        "timing_status": slice_dict["timing_status"],
        "timing_mae_sec": (
            round(slice_dict["timing_mae_sec"], 4) if slice_dict["timing_mae_sec"] is not None else None
        ),
        "timing_median_ae_sec": (
            round(slice_dict["timing_median_ae_sec"], 4)
            if slice_dict["timing_median_ae_sec"] is not None
            else None
        ),
    }


def _pack_scores(scores: list[Any], eval_inputs: list[dict[str, Any]]) -> dict[str, Any]:
    s_map = build_scorecard_summary(scores)
    pri = asdict(
        aggregate_slice(
            "primary",
            "all",
            "2000-3000",
            [s for s in scores if s.rating_band in PRIMARY_BAND_NAMES],
        )
    )
    sec = asdict(
        aggregate_slice(
            "secondary",
            "all",
            "<2000",
            [s for s in scores if s.rating_band in SECONDARY_BAND_NAMES],
        )
    )
    by_speed = {
        sp: _summarize_slice(asdict(aggregate_slice(f"speed_{sp}", sp, "all", [s for s in scores if s.speed == sp])))
        for sp in TARGET_SPEEDS
    }
    ply_by_id = {inp["decision_id"]: int(inp["ply"]) for inp in eval_inputs}
    by_stage = {
        "opening_ply_lt_10": _summarize_slice(
            asdict(aggregate_slice("ply_lt_10", "all", "all", [s for s in scores if ply_by_id[s.decision_id] < 10]))
        ),
        "middlegame_ply_10_29": _summarize_slice(
            asdict(
                aggregate_slice(
                    "ply_10_29",
                    "all",
                    "all",
                    [s for s in scores if 10 <= ply_by_id[s.decision_id] < 30],
                )
            )
        ),
        "endgame_ply_ge_30": _summarize_slice(
            asdict(aggregate_slice("ply_ge_30", "all", "all", [s for s in scores if ply_by_id[s.decision_id] >= 30]))
        ),
    }
    return {
        "overall": _summarize_slice(s_map["overall"]),
        "primary": _summarize_slice(pri),
        "secondary": _summarize_slice(sec),
        "by_speed": by_speed,
        "by_stage": by_stage,
    }


def _lr_factor(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    min_ratio = LR_END / LR_PEAK
    return min_ratio + (1.0 - min_ratio) * cosine


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    wall0 = perf_counter()
    cpu0 = process_time()

    train_ds = PackedShardDataset(TRAIN_SHARDS)
    eval_ds = PackedShardDataset(EVAL_SHARDS)
    eval_inputs, eval_labels = eval_ds.load_scorer_inputs_and_labels()
    decision_ids = [r["decision_id"] for r in eval_inputs]

    scaler = ContextScaler.fit(train_ds.raw_contexts())
    cfg = CompactModelConfig(
        d_model=192,
        n_layers=8,
        n_heads=6,
        d_ff=384,
        d_policy=64,
        seed=SEED,
        model_id="mira_compact_8x192",
        model_revision="v1",
    )

    dev = torch.device("cuda")
    ref = CompactLegalMoveModel(cfg, scaler=scaler)
    model = TorchCompactModel(ref).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_PEAK, weight_decay=WEIGHT_DECAY, fused=True)
    arrays = _prepare_gpu_shard_tensors(train_ds, scaler, cfg.duration_bin_edges, dev)
    n = arrays["n"]
    total_steps = EPOCHS * math.ceil(n / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda st: _lr_factor(st, total_steps))
    rng = np.random.default_rng(SEED)

    epoch_history: list[dict[str, Any]] = []
    best_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_scores: list[Any] = []
    best_preds: list[dict[str, Any]] = []

    torch.cuda.reset_peak_memory_stats(dev)
    fit_wall0 = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = _bucketed_batches(arrays["counts"], BATCH_SIZE, rng)
        ep0 = perf_counter()
        ep_move = 0.0
        ep_time = 0.0
        n_move = 0
        n_time = 0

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
            ml_sum, tl_sum, nm, nt = model.loss_sums_tensors(sq_t, cx_t, act_t, msk_t, tg_t, db_t, dk_t)
            loss = ml_sum / nm.clamp_min(1) + TIME_LOSS_WEIGHT * tl_sum / nt.clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_move += float(ml_sum.detach())
            ep_time += float(tl_sum.detach())
            n_move += int(nm.detach())
            n_time += int(nt.detach())

        torch.cuda.synchronize()
        ep_wall = perf_counter() - ep0
        preds = predict_torch_on_shards(model, eval_ds, decision_ids, batch_size=512)
        validate_predictions(eval_inputs, preds)
        scores = evaluate_per_decision(eval_inputs, eval_labels, preds)
        summary = build_scorecard_summary(scores)["overall"]
        pri_slice = aggregate_slice("primary", "all", "2000-3000", [s for s in scores if s.rating_band in PRIMARY_BAND_NAMES])

        rec = {
            "epoch": epoch,
            "train_move_nll": round(ep_move / max(1, n_move), 6),
            "train_time_ce": round(ep_time / max(1, n_time), 6),
            "epoch_wall_seconds": round(ep_wall, 3),
            "train_pos_per_sec": round(n / ep_wall, 1),
            "eval_top1": round(summary["top1"], 6),
            "eval_top3": round(summary["top3"], 6),
            "eval_nll": round(summary["mean_nll"], 6),
            "eval_timing_mae_sec": round(summary["timing_mae_sec"], 4) if summary["timing_mae_sec"] is not None else None,
            "eval_timing_median_ae_sec": (
                round(summary["timing_median_ae_sec"], 4) if summary["timing_median_ae_sec"] is not None else None
            ),
            "eval_primary_top1": round(pri_slice.top1, 6),
            "eval_primary_nll": round(pri_slice.mean_nll, 6),
        }
        epoch_history.append(rec)
        print(json.dumps(rec), flush=True)

        if summary["mean_nll"] < best_nll:
            best_nll = summary["mean_nll"]
            best_epoch = epoch
            best_scores = scores
            best_preds = preds
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    fit_wall = perf_counter() - fit_wall0
    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.to_reference().save(CKPT_DIR)

    report = {
        "purpose": "Scaled 8x192 (~2.50M params) GTX 1660 SUPER run on full July pilot shards.",
        "reproduce": "python experiments/scale_brain_local_gpu.py",
        "device": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cpu": f"{platform.machine()} {platform.system()}",
            "peak_vram_mb": peak_vram_mb,
        },
        "model": {**asdict(cfg), "parameter_count": ref.parameter_count(), "checkpoint_dir": str(CKPT_DIR)},
        "data": {
            "train_decisions": len(train_ds),
            "train_games": train_ds.manifest["games_emitted"],
            "eval_decisions": len(eval_ds),
            "eval_games": eval_ds.manifest["games_emitted"],
        },
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr_peak": LR_PEAK,
            "lr_end": LR_END,
            "warmup_steps": WARMUP_STEPS,
            "best_epoch": best_epoch,
            "fit_wall_seconds": round(fit_wall, 3),
            "history": epoch_history,
        },
        "scores": {"mira_2500k_full_july": _pack_scores(best_scores, eval_inputs)},
        "compute": {
            "cpu_process_seconds": round(process_time() - cpu0, 3),
            "wall_seconds": round(perf_counter() - wall0, 3),
            "colab_compute_units": 0,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE best_epoch={best_epoch} params={ref.parameter_count()} wall={report['compute']['wall_seconds']}s")


if __name__ == "__main__":
    main()
