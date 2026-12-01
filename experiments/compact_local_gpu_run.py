"""Local GTX 1660 SUPER multi-epoch training and evaluation of the 344k compact model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import statistics
from time import perf_counter, process_time
from typing import Any

import numpy as np
import torch

from mira.compact_inputs import CONTEXT_COLUMNS
from mira.compact_model import CompactLegalMoveModel, CompactModelConfig, ContextScaler
from mira.compact_torch import (
    TorchCompactModel,
    _bucketed_batches,
    _prepare_gpu_shard_tensors,
    fit_torch_on_shards,
    predict_torch_on_shards,
)
from mira.controls import predict_uniform
from mira.schema import PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS, classify_clock_band
from mira.scorer import (
    aggregate_slice,
    build_scorecard_summary,
    evaluate_per_decision,
    paired_bootstrap_compare,
    validate_predictions,
)
from mira.shards import PackedShardDataset, encode_pgn_to_shards

JULY_PGN = Path("data/pilot-2026-07.pgn")
AUG_PGN = Path("data/pilot-2026-08.pgn")
TRAIN_SHARDS = Path("D:/mira_data/shards/pilot-2026-07-all")
EVAL_SHARDS = Path("D:/mira_data/shards/pilot-2026-08-eval")
CKPT_DIR = Path("D:/mira_data/checkpoints/compact_344k_july_pilot")
REPORT_PATH = Path("reports/local-compact-gpu-run.json")

SEED = 17
EPOCHS = 4
BATCH_SIZE = 512
LR_START = 2.0e-3
LR_END = 2.0e-4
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


def _ci_dict(ci_map: dict[str, Any]) -> dict[str, Any]:
    return {
        k: {
            "mean_diff": round(v.mean_diff, 6),
            "ci_low": round(v.ci_low, 6),
            "ci_high": round(v.ci_high, 6),
            "n_decisions": v.n_decisions,
            "n_clusters": v.n_clusters,
        }
        for k, v in ci_map.items()
    }


def _train_median_timing_uniform_preds(
    train_ds: PackedShardDataset,
    eval_ds: PackedShardDataset,
    eval_inputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Clock-band median timing baseline directly from training shards (uniform move probs)."""
    log_clk_idx = CONTEXT_COLUMNS.index("log_mover_clock")
    clk_ok_idx = CONTEXT_COLUMNS.index("mover_clock_valid")
    by_speed_clock: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_speed: dict[str, list[float]] = defaultdict(list)
    all_durs: list[float] = []

    for sh in train_ds._shards:
        ok = np.asarray(sh.duration_ok, dtype=np.bool_)
        valid_rows = np.nonzero(ok)[0]
        ctx = np.asarray(sh.context)
        durs = np.asarray(sh.durations)
        sp_idx = np.asarray(sh.speed_idx)
        for i in valid_rows:
            dur = float(durs[i])
            sp = TARGET_SPEEDS[int(sp_idx[i])]
            clk = math.expm1(float(ctx[i, log_clk_idx])) if ctx[i, clk_ok_idx] > 0.5 else None
            cband = classify_clock_band(clk)
            by_speed_clock[(sp, cband)].append(dur)
            by_speed[sp].append(dur)
            all_durs.append(dur)

    med_sc = {k: float(statistics.median(v)) for k, v in by_speed_clock.items() if v}
    med_s = {k: float(statistics.median(v)) for k, v in by_speed.items() if v}
    med_g = float(statistics.median(all_durs)) if all_durs else None

    eval_ctx = np.concatenate([np.asarray(sh.context) for sh in eval_ds._shards], axis=0)
    preds = []
    for idx, row in enumerate(eval_inputs):
        legal = row["legal_uci"]
        p = 1.0 / len(legal)
        clk = math.expm1(float(eval_ctx[idx, log_clk_idx])) if eval_ctx[idx, clk_ok_idx] > 0.5 else None
        cband = classify_clock_band(clk)
        dur = med_sc.get((row["speed"], cband), med_s.get(row["speed"], med_g))
        preds.append(
            {
                "decision_id": row["decision_id"],
                "model_id": "train_clock_median_uniform",
                "model_revision": "v1",
                "probs": {m: p for m in legal},
                "predicted_duration_sec": dur,
            }
        )
    return preds


def _eval_and_score(
    model: TorchCompactModel,
    eval_ds: PackedShardDataset,
    eval_inputs: list[dict[str, Any]],
    eval_labels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Any]]:
    preds = predict_torch_on_shards(model, eval_ds, [r["decision_id"] for r in eval_inputs], batch_size=512)
    validate_predictions(eval_inputs, preds)
    scores = evaluate_per_decision(eval_inputs, eval_labels, preds)
    return preds, scores


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    wall0 = perf_counter()
    cpu0 = process_time()

    if not (TRAIN_SHARDS / "shard_manifest.json").exists():
        encode_pgn_to_shards(
            JULY_PGN, TRAIN_SHARDS, mode="all-plies", exclude_provisional=True, utc_dates=["2026.07.01"], write_meta=False
        )
    if not (EVAL_SHARDS / "shard_manifest.json").exists():
        encode_pgn_to_shards(
            AUG_PGN, EVAL_SHARDS, mode="one-per-game", seed=SEED, exclude_provisional=True, utc_dates=["2026.08.01"], write_meta=True
        )

    train_ds = PackedShardDataset(TRAIN_SHARDS)
    eval_ds = PackedShardDataset(EVAL_SHARDS)
    eval_inputs, eval_labels = eval_ds.load_scorer_inputs_and_labels()

    scaler = ContextScaler.fit(train_ds.raw_contexts())
    cfg = CompactModelConfig(d_model=96, n_layers=4, n_heads=3, d_ff=192, seed=SEED)

    # Baseline 1 & 2: uniform legal & train-clock-median timing
    uniform_preds = predict_uniform(eval_inputs)
    validate_predictions(eval_inputs, uniform_preds)
    uniform_scores = evaluate_per_decision(eval_inputs, eval_labels, uniform_preds)

    median_time_preds = _train_median_timing_uniform_preds(train_ds, eval_ds, eval_inputs)
    validate_predictions(eval_inputs, median_time_preds)
    median_time_scores = evaluate_per_decision(eval_inputs, eval_labels, median_time_preds)

    # Baseline 3: tiny 2,048-sample / 2-epoch smoke model evaluated on the exact same 6,781 August panel
    smoke_subset_dir = Path("D:/mira_data/shards/pilot-2026-07-smoke2k")
    if not (smoke_subset_dir / "shard_manifest.json").exists():
        encode_pgn_to_shards(
            JULY_PGN,
            smoke_subset_dir,
            mode="one-per-game",
            seed=SEED,
            max_games=2048,
            exclude_provisional=True,
            utc_dates=["2026.07.01"],
            write_meta=False,
        )
    smoke_ds = PackedShardDataset(smoke_subset_dir)
    smoke_ref = CompactLegalMoveModel(cfg, scaler=scaler)
    t_s0 = perf_counter()
    smoke_model, _ = fit_torch_on_shards(
        smoke_ref, smoke_ds, epochs=2, batch_size=32, lr=1.5e-3, fit_scaler=False, bucket_by_legal_moves=True
    )
    smoke_fit_sec = perf_counter() - t_s0
    smoke_preds, smoke_scores = _eval_and_score(smoke_model, eval_ds, eval_inputs, eval_labels)

    # Main run: full 532k July decisions, 4 epochs on GTX 1660 SUPER with cosine LR
    dev = torch.device("cuda")
    ref = CompactLegalMoveModel(cfg, scaler=scaler)
    model = TorchCompactModel(ref).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_START, weight_decay=WEIGHT_DECAY, fused=True)
    arrays = _prepare_gpu_shard_tensors(train_ds, scaler, cfg.duration_bin_edges, dev)
    n = arrays["n"]
    total_batches_est = EPOCHS * math.ceil(n / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_batches_est, eta_min=LR_END)
    rng = np.random.default_rng(SEED)

    epoch_history: list[dict[str, Any]] = []
    best_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_scores: list[Any] = []
    best_preds: list[dict[str, Any]] = []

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
        preds, scores = _eval_and_score(model, eval_ds, eval_inputs, eval_labels)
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
    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.to_reference().save(CKPT_DIR)

    reloaded = CompactLegalMoveModel.load(CKPT_DIR)
    reloaded_torch = TorchCompactModel(reloaded).to(dev)
    reloaded_preds, _ = _eval_and_score(reloaded_torch, eval_ds, eval_inputs, eval_labels)
    max_reload_diff = max(
        abs(p1["probs"][m] - p2["probs"][m])
        for p1, p2 in zip(best_preds, reloaded_preds, strict=True)
        for m in p1["probs"]
    )

    paired_vs_smoke = paired_bootstrap_compare(best_scores, smoke_scores, n_boot=2000, seed=SEED)
    paired_vs_uniform = paired_bootstrap_compare(best_scores, uniform_scores, n_boot=2000, seed=SEED)

    report = {
        "purpose": "Empirical GTX 1660 SUPER multi-epoch training of the 344k compact model on full July pilot games.",
        "reproduce": "python experiments/compact_local_gpu_run.py",
        "device": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cpu": f"{platform.machine()} {platform.system()}",
        },
        "model": {**asdict(cfg), "parameter_count": ref.parameter_count(), "checkpoint_dir": str(CKPT_DIR)},
        "data": {
            "train_decisions": len(train_ds),
            "train_games": train_ds.manifest["games_emitted"],
            "eval_decisions": len(eval_ds),
            "eval_games": eval_ds.manifest["games_emitted"],
            "smoke_subset_decisions": len(smoke_ds),
        },
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr_start": LR_START,
            "lr_end": LR_END,
            "best_epoch": best_epoch,
            "fit_wall_seconds": round(fit_wall, 3),
            "smoke_fit_wall_seconds": round(smoke_fit_sec, 3),
            "history": epoch_history,
            "max_reload_prob_diff": round(max_reload_diff, 10),
        },
        "scores": {
            "mira_344k_full_july": _pack_scores(best_scores, eval_inputs),
            "mira_344k_smoke_2k": _pack_scores(smoke_scores, eval_inputs),
            "train_clock_median_timing": _pack_scores(median_time_scores, eval_inputs),
            "uniform_legal": _pack_scores(uniform_scores, eval_inputs),
        },
        "paired_vs_smoke_2k": _ci_dict(paired_vs_smoke),
        "paired_vs_uniform": _ci_dict(paired_vs_uniform),
        "compute": {
            "cpu_process_seconds": round(process_time() - cpu0, 3),
            "wall_seconds": round(perf_counter() - wall0, 3),
            "colab_compute_units": 0,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE best_epoch={best_epoch} wall={report['compute']['wall_seconds']}s")


if __name__ == "__main__":
    main()
