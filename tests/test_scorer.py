"""Tests for prediction validation, uniform NLL=ln(K), zero-prob inf NLL, and paired intervals (TEST-103)."""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from mira.controls import TrainOnlyOpeningFreqAndTimingControl, predict_uniform
from mira.manifest import SplitConfig, build_benchmark_manifest, load_jsonl
from mira.scorer import (
    build_scorecard_summary,
    evaluate_per_decision,
    paired_bootstrap_compare,
    render_benchmark_markdown,
    validate_predictions,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


def _build_fixture_splits(tmp_path: Path):
    mdir = tmp_path / "manifest"
    build_benchmark_manifest(
        [FIXTURE],
        mdir,
        cfg=SplitConfig(seed=17, train_frac=0.5, val_frac=0.25, test_frac=0.25),
    )
    return {
        "train_in": load_jsonl(mdir / "inputs_train.jsonl"),
        "train_lb": load_jsonl(mdir / "labels_train.jsonl"),
        "val_in": load_jsonl(mdir / "inputs_validation.jsonl"),
        "val_lb": load_jsonl(mdir / "labels_validation.jsonl"),
    }


def test_uniform_nll_equals_ln_k_and_identical_zero_delta(tmp_path: Path):
    """TEST-103: Uniform NLL equals ln(K); identical prediction files give zero paired delta."""
    data = _build_fixture_splits(tmp_path)
    val_in = data["val_in"]
    val_lb = data["val_lb"]
    preds = predict_uniform(val_in)

    scores = evaluate_per_decision(val_in, val_lb, preds)
    for inp, sc in zip(val_in, scores):
        k = len(inp["legal_uci"])
        assert math.isclose(sc.nll, math.log(k), rel_tol=1e-12, abs_tol=1e-12)
        assert sc.abs_timing_err is None  # missing timing output stays unavailable

    summary = build_scorecard_summary(scores)
    assert summary["overall"]["timing_status"] == "unavailable"
    assert summary["overall"]["timing_n"] == 0

    ci = paired_bootstrap_compare(scores, scores, n_boot=200, seed=17, cluster_by="game_id")
    assert ci["top1_diff"].mean_diff == 0.0
    assert ci["top1_diff"].ci_low == 0.0
    assert ci["top1_diff"].ci_high == 0.0
    assert ci["nll_diff"].mean_diff == 0.0
    assert ci["nll_diff"].ci_low == 0.0
    assert ci["nll_diff"].ci_high == 0.0


def test_missing_illegal_and_unnormalized_predictions_raise(tmp_path: Path):
    """TEST-103: Missing prediction, illegal move, or bad sum must raise ValueError before scoring."""
    data = _build_fixture_splits(tmp_path)
    val_in = data["val_in"]
    preds = predict_uniform(val_in)

    # 1. Deliberately missing one prediction
    with pytest.raises(ValueError, match="Missing 1 predictions"):
        validate_predictions(val_in, preds[:-1])

    # 2. Illegal move in probs
    bad_legal = [dict(p) for p in preds]
    bad_legal[0] = {**bad_legal[0], "probs": {**bad_legal[0]["probs"], "a1h8": 0.0}}
    with pytest.raises(ValueError, match="Legal move support mismatch"):
        validate_predictions(val_in, bad_legal)

    # 3. Sum not close to 1.0
    bad_sum = [dict(p) for p in preds]
    first_mv = next(iter(bad_sum[0]["probs"]))
    bad_sum[0] = {**bad_sum[0], "probs": {**bad_sum[0]["probs"], first_mv: 0.99}}
    with pytest.raises(ValueError, match="outside 1.0"):
        validate_predictions(val_in, bad_sum)


def test_zero_probability_reports_infinite_nll_and_lexicographic_tie_break(tmp_path: Path):
    """TEST-103 & TASK-007: Zero probability -> inf NLL; ties break lexicographically by UCI."""
    data = _build_fixture_splits(tmp_path)
    val_in = data["val_in"]
    val_lb = data["val_lb"]

    # Put 1.0 on a wrong legal move -> 0.0 on human_uci -> inf NLL
    preds = []
    for inp, lbl in zip(val_in, val_lb):
        legal = sorted(inp["legal_uci"])
        wrong_mv = next(m for m in legal if m != lbl["human_uci"])
        probs = {m: (1.0 if m == wrong_mv else 0.0) for m in legal}
        preds.append(
            {
                "decision_id": inp["decision_id"],
                "model_id": "zero_test",
                "model_revision": "v1",
                "probs": probs,
                "predicted_duration_sec": None,
            }
        )

    scores = evaluate_per_decision(val_in, val_lb, preds)
    assert all(sc.zero_prob and math.isinf(sc.nll) for sc in scores)
    summary = build_scorecard_summary(scores)
    assert math.isinf(summary["overall"]["mean_nll"])
    assert summary["overall"]["zero_prob_count"] == len(val_in)

    # Verify lexicographic tie-breaking: on uniform probs, ranked[0] must be min(legal_uci)
    u_preds = predict_uniform(val_in)
    for inp, lbl, p in zip(val_in, val_lb, u_preds):
        first_lex = min(inp["legal_uci"])
        sc = evaluate_per_decision([inp], [lbl], [p])[0]
        assert sc.top1 == (1.0 if first_lex == lbl["human_uci"] else 0.0)


def test_opening_freq_and_timing_control_end_to_end(tmp_path: Path):
    """Verify train-only opening-freq + clock-band median timing control and scorecard rendering."""
    data = _build_fixture_splits(tmp_path)
    ctrl = TrainOnlyOpeningFreqAndTimingControl(smoothing_alpha=0.5)
    ctrl.fit(data["train_in"], data["train_lb"])
    preds = ctrl.predict(data["val_in"])

    u_preds = predict_uniform(data["val_in"])
    u_scores = evaluate_per_decision(data["val_in"], data["val_lb"], u_preds)
    c_scores = evaluate_per_decision(data["val_in"], data["val_lb"], preds)

    u_sum = build_scorecard_summary(u_scores)
    c_sum = build_scorecard_summary(c_scores)

    # Timing denominator counts only validation decisions with verified duration_status == "ok"
    expected_timing_n = sum(1 for lbl in data["val_lb"] if lbl["duration_status"] == "ok")
    assert c_sum["overall"]["timing_n"] == expected_timing_n

    g_ci = paired_bootstrap_compare(c_scores, u_scores, n_boot=200, seed=17, cluster_by="game_id")
    m_ci = paired_bootstrap_compare(c_scores, u_scores, n_boot=200, seed=17, cluster_by="mover")
    md = render_benchmark_markdown(
        [("uniform_legal", u_sum), ("train_opening_freq_timing", c_sum)],
        [("train_opening_freq_timing", "uniform_legal", g_ci, m_ci)],
        split_name="validation",
    )
    assert "MIRA Benchmark Scorecard (validation)" in md
    assert "Paired Comparisons" in md
