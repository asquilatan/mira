"""Prediction verification, calibration/NLL scoring, and clustered paired intervals (TASK-107, TASK-108)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import statistics
from typing import Any, Optional

import numpy as np

from mira.schema import ALL_BAND_NAMES, PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES, TARGET_SPEEDS


@dataclass(frozen=True)
class PerDecisionScore:
    decision_id: str
    game_id: str
    mover: str
    speed: str
    rating_band: str
    top1: float
    top3: float
    nll: float
    zero_prob: bool
    confidence: float
    target_duration_sec: Optional[float]
    predicted_duration_sec: Optional[float]
    duration_status: str
    abs_timing_err: Optional[float]


@dataclass(frozen=True)
class CalibrationBin:
    bin_index: int
    lower: float
    upper: float
    count: int
    mean_confidence: float
    empirical_top1: float


@dataclass(frozen=True)
class SliceMetrics:
    slice_name: str
    speed: str
    rating_band: str
    n_decisions: int
    n_games: int
    n_movers: int
    sparse: bool
    top1: float
    top3: float
    mean_nll: float
    zero_prob_count: int
    ece: float
    timing_n: int
    timing_status: str
    timing_mae_sec: Optional[float]
    timing_median_ae_sec: Optional[float]


@dataclass(frozen=True)
class PairedBootstrapCI:
    metric: str
    mean_diff: float
    ci_low: float
    ci_high: float
    n_decisions: int
    n_clusters: int
    cluster_by: str
    n_boot: int


def validate_predictions(
    inputs: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    prob_sum_tol: float = 1e-5,
) -> dict[str, dict[str, Any]]:
    """Verify 1:1 decision_id alignment, exact legal UCI support, and probability normalization."""
    input_by_id = {row["decision_id"]: row for row in inputs}
    if len(input_by_id) != len(inputs):
        raise ValueError("Duplicate decision_id found in manifest inputs")

    pred_by_id: dict[str, dict[str, Any]] = {}
    for pred in predictions:
        did = pred.get("decision_id")
        if not did:
            raise ValueError("Prediction record missing decision_id")
        if did in pred_by_id:
            raise ValueError(f"Duplicate prediction for decision_id={did}")
        if did not in input_by_id:
            raise ValueError(f"Unexpected decision_id={did} not in manifest split")

        legal = input_by_id[did]["legal_uci"]
        legal_set = set(legal)
        probs = pred.get("probs")
        if not isinstance(probs, dict):
            raise ValueError(f"Missing probs mapping for decision_id={did}")
        if set(probs.keys()) != legal_set:
            missing_m = legal_set - set(probs.keys())
            extra_m = set(probs.keys()) - legal_set
            raise ValueError(
                f"Legal move support mismatch for {did}: missing={sorted(missing_m)[:5]}, extra={sorted(extra_m)[:5]}"
            )

        total_p = 0.0
        for mv, val in probs.items():
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid probability {val!r} for move {mv} at {did}")
            total_p += float(val)
        if abs(total_p - 1.0) > prob_sum_tol:
            raise ValueError(
                f"Probabilities for {did} sum to {total_p:.8f}, outside 1.0 +/- {prob_sum_tol}"
            )

        dur = pred.get("predicted_duration_sec")
        if dur is not None:
            if not isinstance(dur, (int, float)) or not math.isfinite(dur) or dur < 0.0:
                raise ValueError(f"Invalid predicted_duration_sec {dur!r} at {did}")

        pred_by_id[did] = pred

    missing_ids = set(input_by_id.keys()) - set(pred_by_id.keys())
    if missing_ids:
        sample = sorted(missing_ids)[:5]
        raise ValueError(f"Missing {len(missing_ids)} predictions from manifest (e.g. {sample})")

    return pred_by_id


def evaluate_per_decision(
    inputs: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> list[PerDecisionScore]:
    """Validate and compute exact per-decision metrics with deterministic UCI tie-breaking."""
    pred_by_id = validate_predictions(inputs, predictions)
    lbl_by_id = {r["decision_id"]: r for r in labels}
    if len(lbl_by_id) != len(inputs):
        raise ValueError("Labels do not match manifest inputs 1:1")

    scores: list[PerDecisionScore] = []
    for inp in inputs:
        did = inp["decision_id"]
        lbl = lbl_by_id.get(did)
        if lbl is None:
            raise ValueError(f"Missing label for decision_id={did}")
        pred = pred_by_id[did]
        probs: dict[str, float] = pred["probs"]

        # TASK-007: Resolve exact ties lexicographically by UCI
        ranked = sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))
        top1_mv = ranked[0][0]
        top3_mvs = {mv for mv, _p in ranked[:3]}
        human_uci = lbl["human_uci"]
        p_human = float(probs[human_uci])
        if p_human <= 0.0:
            nll = math.inf
            zero_prob = True
        else:
            nll = -math.log(p_human)
            zero_prob = False

        pred_dur = pred.get("predicted_duration_sec")
        target_dur = lbl.get("target_duration_sec")
        dur_status = lbl.get("duration_status", "missing")
        abs_err: Optional[float] = None
        if pred_dur is not None and dur_status == "ok" and target_dur is not None:
            abs_err = abs(float(pred_dur) - float(target_dur))

        scores.append(
            PerDecisionScore(
                decision_id=did,
                game_id=inp["game_id"],
                mover=lbl["mover"],
                speed=inp["speed"],
                rating_band=inp["rating_band"],
                top1=1.0 if top1_mv == human_uci else 0.0,
                top3=1.0 if human_uci in top3_mvs else 0.0,
                nll=nll,
                zero_prob=zero_prob,
                confidence=float(ranked[0][1]),
                target_duration_sec=float(target_dur) if target_dur is not None else None,
                predicted_duration_sec=float(pred_dur) if pred_dur is not None else None,
                duration_status=dur_status,
                abs_timing_err=abs_err,
            )
        )
    return scores


def compute_calibration_bins(scores: list[PerDecisionScore], n_bins: int = 10) -> tuple[list[CalibrationBin], float]:
    """Compute confidence decile calibration bins and Expected Calibration Error (ECE)."""
    buckets: list[list[PerDecisionScore]] = [[] for _ in range(n_bins)]
    for s in scores:
        idx = min(n_bins - 1, max(0, int(s.confidence * n_bins)))
        buckets[idx].append(s)

    bins: list[CalibrationBin] = []
    total_n = len(scores)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        items = buckets[b]
        if items:
            mean_conf = sum(x.confidence for x in items) / len(items)
            emp_acc = sum(x.top1 for x in items) / len(items)
            ece += (len(items) / total_n) * abs(emp_acc - mean_conf)
            bins.append(CalibrationBin(b, lo, hi, len(items), mean_conf, emp_acc))
        else:
            bins.append(CalibrationBin(b, lo, hi, 0, 0.0, 0.0))
    return bins, ece


def aggregate_slice(
    slice_name: str,
    speed: str,
    rating_band: str,
    scores: list[PerDecisionScore],
) -> SliceMetrics:
    """Summarize move and timing accuracy for a slice of scored decisions."""
    n = len(scores)
    games = {s.game_id for s in scores}
    movers = {s.mover for s in scores}
    sparse = len(games) < 500 or len(movers) < 50

    if n == 0:
        return SliceMetrics(
            slice_name=slice_name,
            speed=speed,
            rating_band=rating_band,
            n_decisions=0,
            n_games=0,
            n_movers=0,
            sparse=True,
            top1=0.0,
            top3=0.0,
            mean_nll=math.nan,
            zero_prob_count=0,
            ece=0.0,
            timing_n=0,
            timing_status="unavailable",
            timing_mae_sec=None,
            timing_median_ae_sec=None,
        )

    top1 = sum(s.top1 for s in scores) / n
    top3 = sum(s.top3 for s in scores) / n
    zero_cnt = sum(1 for s in scores if s.zero_prob)
    mean_nll = math.inf if zero_cnt > 0 else (sum(s.nll for s in scores) / n)
    _bins, ece = compute_calibration_bins(scores)

    timing_errs = [s.abs_timing_err for s in scores if s.abs_timing_err is not None]
    if timing_errs:
        t_status = "ok"
        t_mae = sum(timing_errs) / len(timing_errs)
        t_med = float(statistics.median(timing_errs))
    else:
        has_any_model_timing = any(s.predicted_duration_sec is not None for s in scores)
        t_status = "no_usable_labels" if has_any_model_timing else "unavailable"
        t_mae = None
        t_med = None

    return SliceMetrics(
        slice_name=slice_name,
        speed=speed,
        rating_band=rating_band,
        n_decisions=n,
        n_games=len(games),
        n_movers=len(movers),
        sparse=sparse,
        top1=top1,
        top3=top3,
        mean_nll=mean_nll,
        zero_prob_count=zero_cnt,
        ece=ece,
        timing_n=len(timing_errs),
        timing_status=t_status,
        timing_mae_sec=t_mae,
        timing_median_ae_sec=t_med,
    )


def build_scorecard_summary(scores: list[PerDecisionScore]) -> dict[str, Any]:
    """Compute per-cell, per-speed (equal-band & move-weighted), and overall scorecard."""
    by_cell: dict[tuple[str, str], list[PerDecisionScore]] = defaultdict(list)
    by_speed_primary: dict[str, list[PerDecisionScore]] = defaultdict(list)
    by_speed_secondary: dict[str, list[PerDecisionScore]] = defaultdict(list)

    for s in scores:
        by_cell[(s.speed, s.rating_band)].append(s)
        if s.rating_band in PRIMARY_BAND_NAMES:
            by_speed_primary[s.speed].append(s)
        elif s.rating_band in SECONDARY_BAND_NAMES:
            by_speed_secondary[s.speed].append(s)

    speed_order = {sp: idx for idx, sp in enumerate(TARGET_SPEEDS)}
    band_order = {b: idx for idx, b in enumerate(ALL_BAND_NAMES)}

    cell_metrics = [
        aggregate_slice(f"{spd}:{band}", spd, band, items)
        for (spd, band), items in sorted(
            by_cell.items(),
            key=lambda kv: (speed_order.get(kv[0][0], 99), band_order.get(kv[0][1], 99)),
        )
    ]

    speed_summaries: list[dict[str, Any]] = []
    for spd in TARGET_SPEEDS:
        primary_items = by_speed_primary.get(spd, [])
        if not primary_items:
            continue
        mw = aggregate_slice(f"{spd}:primary_move_weighted", spd, "2000-3000(weighted)", primary_items)
        band_slices = [
            m for m in cell_metrics if m.speed == spd and m.rating_band in PRIMARY_BAND_NAMES and m.n_decisions > 0
        ]
        eligible_slices = [m for m in band_slices if not m.sparse]
        # Use eligible primary bands when present, otherwise fall back to populated primary bands clearly labeled
        eq_pool = eligible_slices if eligible_slices else band_slices
        eq_top1 = sum(m.top1 for m in eq_pool) / len(eq_pool)
        eq_nll = (
            math.inf
            if any(math.isinf(m.mean_nll) for m in eq_pool)
            else sum(m.mean_nll for m in eq_pool) / len(eq_pool)
        )
        speed_summaries.append(
            {
                "speed": spd,
                "eligible_primary_bands": [m.rating_band for m in eligible_slices],
                "populated_primary_bands": [m.rating_band for m in band_slices],
                "equal_band_top1": eq_top1,
                "equal_band_nll": eq_nll,
                "equal_band_used_sparse_fallback": not bool(eligible_slices),
                "move_weighted": asdict(mw),
            }
        )

    overall_bins, overall_ece = compute_calibration_bins(scores)
    overall = aggregate_slice("overall", "all", "all", scores)
    return {
        "overall": asdict(overall),
        "overall_ece": overall_ece,
        "calibration_bins": [asdict(b) for b in overall_bins],
        "speed_summaries": speed_summaries,
        "cells": [asdict(c) for c in cell_metrics],
    }


def paired_bootstrap_compare(
    scores_a: list[PerDecisionScore],
    scores_b: list[PerDecisionScore],
    n_boot: int = 10000,
    seed: int = 17,
    cluster_by: str = "game_id",
) -> dict[str, PairedBootstrapCI]:
    """Compute paired differences (model_a minus model_b) with stratified cluster bootstrap CIs.

    Resamples clusters (`game_id` or `mover`) within each (speed, rating_band) cell.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("Model score lists have different lengths")
    b_map = {s.decision_id: s for s in scores_b}
    if len(b_map) != len(scores_b):
        raise ValueError("Duplicate decision_id in model_b scores")

    # Align and group by (speed, rating_band) -> cluster_id -> list of (d_top1, d_nll)
    cells: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    all_d_top1: list[float] = []
    all_d_nll: list[float] = []

    for sa in scores_a:
        sb = b_map.get(sa.decision_id)
        if sb is None:
            raise ValueError(f"Decision {sa.decision_id} missing from model_b")
        d_top1 = sa.top1 - sb.top1
        d_nll = 0.0 if (sa.nll == sb.nll) else (sa.nll - sb.nll)
        all_d_top1.append(d_top1)
        all_d_nll.append(d_nll)
        cid = sa.game_id if cluster_by == "game_id" else sa.mover
        cells[(sa.speed, sa.rating_band)][cid].append((d_top1, d_nll))

    n_total = len(all_d_top1)
    if n_total == 0:
        raise ValueError("Cannot compare empty score lists")

    obs_top1 = sum(all_d_top1) / n_total
    obs_nll = sum(all_d_nll) / n_total

    # Short-circuit exact identical paired predictions for deterministic zero CI (TEST-103)
    if all(x == 0.0 for x in all_d_top1) and all(y == 0.0 for y in all_d_nll):
        n_clust = sum(len(cmap) for cmap in cells.values())
        return {
            "top1_diff": PairedBootstrapCI("top1_diff", 0.0, 0.0, 0.0, n_total, n_clust, cluster_by, n_boot),
            "nll_diff": PairedBootstrapCI("nll_diff", 0.0, 0.0, 0.0, n_total, n_clust, cluster_by, n_boot),
        }

    # Pre-aggregate per-cluster sums and counts inside each stratum for fast vectorized bootstrap
    strata_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    total_clusters = 0
    for _cell_key, cmap in sorted(cells.items()):
        c_vals = list(cmap.values())
        total_clusters += len(c_vals)
        c_cnt = np.array([len(v) for v in c_vals], dtype=np.float64)
        c_t1 = np.array([sum(p[0] for p in v) for v in c_vals], dtype=np.float64)
        c_nl = np.array([sum(p[1] for p in v) for v in c_vals], dtype=np.float64)
        strata_arrays.append((c_cnt, c_t1, c_nl))

    rng = np.random.default_rng(seed)
    boot_t1 = np.zeros(n_boot, dtype=np.float64)
    boot_nl = np.zeros(n_boot, dtype=np.float64)
    boot_n = np.zeros(n_boot, dtype=np.float64)

    for c_cnt, c_t1, c_nl in strata_arrays:
        k = len(c_cnt)
        # Draw (n_boot, k) integer indices when reasonable, or chunked for memory safety
        chunk_size = min(n_boot, 1000)
        for start in range(0, n_boot, chunk_size):
            end = min(n_boot, start + chunk_size)
            idx = rng.integers(0, k, size=(end - start, k))
            boot_n[start:end] += c_cnt[idx].sum(axis=1)
            boot_t1[start:end] += c_t1[idx].sum(axis=1)
            boot_nl[start:end] += c_nl[idx].sum(axis=1)

    boot_t1_mean = boot_t1 / boot_n
    boot_nl_mean = boot_nl / boot_n

    t1_lo, t1_hi = np.quantile(boot_t1_mean, [0.025, 0.975]).tolist()
    if np.isnan(boot_nl_mean).any():
        nl_lo, nl_hi = math.nan, math.nan
    else:
        nl_lo, nl_hi = np.quantile(boot_nl_mean, [0.025, 0.975]).tolist()

    return {
        "top1_diff": PairedBootstrapCI(
            "top1_diff", float(obs_top1), float(t1_lo), float(t1_hi), n_total, total_clusters, cluster_by, n_boot
        ),
        "nll_diff": PairedBootstrapCI(
            "nll_diff", float(obs_nll), float(nl_lo), float(nl_hi), n_total, total_clusters, cluster_by, n_boot
        ),
    }


def render_benchmark_markdown(
    model_results: list[tuple[str, dict[str, Any]]],
    paired_comparisons: list[tuple[str, str, dict[str, PairedBootstrapCI], dict[str, PairedBootstrapCI]]],
    split_name: str = "validation",
) -> str:
    """Render TASK-108 validation scorecard Markdown report."""
    lines: list[str] = []
    lines.append(f"# MIRA Benchmark Scorecard ({split_name})")
    lines.append("")
    lines.append(
        "> Reference control scorecard on frozen split decisions. Final test labels remain sealed until phase 6 (`TASK-108`)."
    )
    lines.append("")

    lines.append("## Overall Model Summary")
    lines.append("")
    lines.append("| Model | Decisions | Games | Movers | Top-1 | Top-3 | Mean NLL | Zero-Prob | ECE | Timing N | Timing MAE (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, summary in model_results:
        ov = summary["overall"]
        t_mae = f"{ov['timing_mae_sec']:.2f}" if ov["timing_mae_sec"] is not None else ov["timing_status"]
        nll_str = "inf" if math.isinf(ov["mean_nll"]) else f"{ov['mean_nll']:.4f}"
        lines.append(
            f"| `{name}` | {ov['n_decisions']:,} | {ov['n_games']:,} | {ov['n_movers']:,} | "
            f"{100.0 * ov['top1']:.2f}% | {100.0 * ov['top3']:.2f}% | {nll_str} | "
            f"{ov['zero_prob_count']:,} | {ov['ece']:.4f} | {ov['timing_n']:,} | {t_mae} |"
        )
    lines.append("")

    lines.append("## Speed and Rating Band Breakdown")
    lines.append("")
    lines.append("| Model | Speed | Band | Decisions | Games | Movers | Sparse | Top-1 | Top-3 | Mean NLL | Timing N | Timing MAE (s) |")
    lines.append("|---|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|")
    for name, summary in model_results:
        for c in summary["cells"]:
            t_mae = f"{c['timing_mae_sec']:.2f}" if c["timing_mae_sec"] is not None else c["timing_status"]
            nll_str = "inf" if math.isinf(c["mean_nll"]) else f"{c['mean_nll']:.4f}"
            sp_flag = "YES" if c["sparse"] else "no"
            lines.append(
                f"| `{name}` | {c['speed']} | {c['rating_band']} | {c['n_decisions']:,} | "
                f"{c['n_games']:,} | {c['n_movers']:,} | {sp_flag} | {100.0 * c['top1']:.2f}% | "
                f"{100.0 * c['top3']:.2f}% | {nll_str} | {c['timing_n']:,} | {t_mae} |"
            )
    lines.append("")

    if paired_comparisons:
        lines.append("## Paired Comparisons (95% Clustered Bootstrap)")
        lines.append("")
        lines.append("| Comparison (A - B) | Cluster | Decisions | Clusters | Top-1 Delta (95% CI) | NLL Delta (95% CI) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for name_a, name_b, game_ci, mover_ci in paired_comparisons:
            for label, ci in [("game_id", game_ci), ("mover", mover_ci)]:
                t1 = ci["top1_diff"]
                nl = ci["nll_diff"]
                t1_s = f"{100*t1.mean_diff:+.2f} pp [{100*t1.ci_low:+.2f}, {100*t1.ci_high:+.2f}]"
                nl_s = (
                    "nan"
                    if math.isnan(nl.mean_diff) or math.isnan(nl.ci_low)
                    else f"{nl.mean_diff:+.4f} [{nl.ci_low:+.4f}, {nl.ci_high:+.4f}]"
                )
                lines.append(
                    f"| `{name_a}` vs `{name_b}` | `{label}` | {t1.n_decisions:,} | {t1.n_clusters:,} | {t1_s} | {nl_s} |"
                )
        lines.append("")

    lines.append("## Confidence Calibration (Overall Deciles)")
    lines.append("")
    lines.append("| Model | Decile | Count | Mean Confidence | Empirical Top-1 |")
    lines.append("|---|---|---:|---:|---:|")
    for name, summary in model_results:
        for b in summary["calibration_bins"]:
            if b["count"] == 0:
                continue
            lines.append(
                f"| `{name}` | [{b['lower']:.1f}, {b['upper']:.1f}] | {b['count']:,} | "
                f"{100.0 * b['mean_confidence']:.2f}% | {100.0 * b['empirical_top1']:.2f}% |"
            )
    lines.append("")
    return "\n".join(lines)
