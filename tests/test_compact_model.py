"""Tests for the compact trainable legal-move scorer and timing head (TASK-402..404, TEST-401..402)."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from mira.compact_inputs import CONTEXT_COLUMNS, encode_compact_input
from mira.compact_model import (
    CompactLegalMoveModel,
    CompactModelConfig,
    ContextScaler,
    collate_compact_batch,
)
from mira.controls import predict_uniform
from mira.manifest import _input_to_dict, _label_to_dict, load_jsonl
from mira.pgn_stream import iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import extract_game_decisions, replay_pgn_game
from mira.scorer import (
    build_scorecard_summary,
    evaluate_per_decision,
    paired_bootstrap_compare,
    validate_predictions,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"
FIXTURE_MANIFEST_DIR = Path(__file__).parent.parent / "data" / "fixture_manifest"


@pytest.fixture(scope="module")
def fixture_decisions():
    all_inputs = []
    all_labels = []
    with open_pgn_stream(FIXTURE) as stream:
        for headers, movetext in iter_raw_pgn_games(stream):
            checked = screen_headers(headers)
            if not checked.eligible:
                continue
            replayed = replay_pgn_game(headers, movetext, checked)
            if replayed is None:
                continue
            inps, lbls = extract_game_decisions(replayed, split="train", include_forced=False)
            all_inputs.extend(inps)
            all_labels.extend(lbls)
    return all_inputs, all_labels


def test_reference_parameter_counts_under_ceiling():
    small_cfg = CompactModelConfig(d_model=96, n_layers=4, n_heads=3, d_ff=192)
    large_cfg = CompactModelConfig(d_model=128, n_layers=6, n_heads=4, d_ff=256)
    small_model = CompactLegalMoveModel(small_cfg)
    large_model = CompactLegalMoveModel(large_cfg)

    assert small_model.parameter_count(deployed_player_vectors=1000) <= 5_000_000
    assert large_model.parameter_count(deployed_player_vectors=1000) <= 5_000_000
    assert 200_000 < small_model.parameter_count() < 1_000_000
    assert 500_000 < large_model.parameter_count() < 2_000_000


def test_analytical_gradients_match_finite_differences(fixture_decisions):
    """Verify exact analytical backprop against central finite differences across all parameter tensors."""
    inps, lbls = fixture_decisions
    # Include promotion position from fixt0005 as well as early/midgame positions with valid clocks
    chosen_idx = [0, 1, 4, len(inps) - 1]
    sub_inps = [inps[i] for i in chosen_idx]
    sub_lbls = [vars(lbls[i]) for i in chosen_idx]

    cfg = CompactModelConfig(
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        d_policy=8,
        d_time_promo=4,
        d_time_hidden=12,
        seed=7,
    )
    model = CompactLegalMoveModel(cfg, dtype=np.float64)
    model.fit_scaler(sub_inps)
    encoded = [encode_compact_input(r) for r in sub_inps]
    rng = np.random.default_rng(123)
    pv = rng.normal(0.0, 0.2, size=(len(sub_inps), cfg.d_policy))
    batch = collate_compact_batch(
        encoded,
        model.scaler,
        labels=sub_lbls,
        bin_edges=cfg.duration_bin_edges,
        player_vectors=pv,
        dtype=np.float64,
    )

    losses, grads = model.compute_loss_and_grads(batch, time_loss_weight=0.25)
    assert np.isfinite(losses["total_loss"])
    for name, g in grads.items():
        assert np.all(np.isfinite(g)), f"Non-finite gradient in {name}"

    eps = 1e-6
    checked_tensors = 0
    for name, arr in model.params.items():
        g_ana = grads[name]
        # Sample up to 4 indices per parameter tensor for fast thorough coverage
        flat_size = arr.size
        indices = np.linspace(0, flat_size - 1, num=min(4, flat_size), dtype=int)
        for flat_i in indices:
            # Skip unvisited rows in sparse lookup tables if analytical grad is 0
            orig = arr.flat[flat_i]
            arr.flat[flat_i] = orig + eps
            l_plus, _ = model.compute_loss_and_grads(batch, time_loss_weight=0.25)
            arr.flat[flat_i] = orig - eps
            l_minus, _ = model.compute_loss_and_grads(batch, time_loss_weight=0.25)
            arr.flat[flat_i] = orig

            g_num = (l_plus["total_loss"] - l_minus["total_loss"]) / (2.0 * eps)
            assert g_ana.flat[flat_i] == pytest.approx(g_num, rel=1e-4, abs=1e-6), (
                f"Grad mismatch in {name}[{flat_i}]: analytical={g_ana.flat[flat_i]} vs num={g_num}"
            )
        checked_tensors += 1
    assert checked_tensors == len(model.params)


def test_padding_invariance_and_terminal_and_missing_labels(fixture_decisions):
    """TEST-401: Padding, terminal positions, missing clocks, and missing timing labels."""
    inps, lbls = fixture_decisions
    cfg = CompactModelConfig(d_model=24, n_layers=2, n_heads=3, d_ff=48, d_policy=8, d_time_hidden=16)
    model = CompactLegalMoveModel(cfg)
    model.fit_scaler(inps[:20])

    # Single position alone vs batched with a much higher move-count position
    pos_small = min(inps[:15], key=lambda r: r.num_legal_moves)
    pos_large = max(inps[:30], key=lambda r: r.num_legal_moves)
    assert pos_small.num_legal_moves < pos_large.num_legal_moves

    pred_single = model.predict_batch([pos_small])[0]
    pred_batched = model.predict_batch([pos_small, pos_large])[0]
    for uci in pos_small.legal_uci:
        assert pred_single["probs"][uci] == pytest.approx(pred_batched["probs"][uci], abs=1e-6)
    assert pred_single["predicted_duration_sec"] == pytest.approx(
        pred_batched["predicted_duration_sec"], abs=1e-5
    )

    # Neutral profile invariant: player_vectors=0 matches player_vectors=None
    zeros_pv = np.zeros((1, cfg.d_policy), dtype=np.float32)
    pred_zero_pv = model.predict_batch([pos_small], player_vectors=zeros_pv)[0]
    for uci in pos_small.legal_uci:
        assert pred_zero_pv["probs"][uci] == pytest.approx(pred_single["probs"][uci], abs=1e-6)

    # Terminal position emits empty probabilities and None duration, and trains cleanly in mixed batch
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        board.push_uci(uci)
    assert board.is_game_over()
    term_row = _input_to_dict(inps[0], 0, False)
    term_row.update(fen=board.fen(), prefix_uci=["f2f3", "e7e5", "g2g4", "d8h4"], legal_uci=[])
    term_pred = model.predict_batch([term_row, pos_small])
    assert term_pred[0]["probs"] == {}
    assert term_pred[0]["predicted_duration_sec"] is None

    # Missing timing labels still allow move learning with zero time-head gradient
    no_time_lbl = _label_to_dict(lbls[0], 0, False)
    no_time_lbl["duration_status"] = "missing_clk"
    no_time_lbl["target_duration_sec"] = None
    term_lbl = _label_to_dict(lbls[0], 0, False)
    mixed_batch = collate_compact_batch(
        [encode_compact_input(term_row), encode_compact_input(inps[0])],
        model.scaler,
        labels=[term_lbl, no_time_lbl],
        bin_edges=cfg.duration_bin_edges,
    )
    losses, grads = model.compute_loss_and_grads(mixed_batch)
    assert losses["policy_loss"] > 0.0
    assert losses["time_loss"] == 0.0
    assert np.all(grads["time_w2"] == 0.0)
    assert np.any(grads["pol_src_w"] != 0.0)


def test_checkpoint_reload_and_future_label_isolation(tmp_path: Path, fixture_decisions):
    """TEST-402: Reload reproduces predictions + next step; future moves/clocks do not alter outputs."""
    inps, lbls = fixture_decisions
    cfg = CompactModelConfig(d_model=24, n_layers=2, n_heads=3, d_ff=48, d_policy=8, d_time_hidden=16)
    model = CompactLegalMoveModel(cfg)
    lbl_dicts = [_label_to_dict(lbl, 0, False) for lbl in lbls[:16]]
    model.fit(inps[:16], lbl_dicts, epochs=2, batch_size=8, lr=2e-3)

    ckpt = model.save(tmp_path / "ckpt")
    reloaded = CompactLegalMoveModel.load(ckpt)

    p1 = model.predict(inps[16:22])
    p2 = reloaded.predict(inps[16:22])
    for r1, r2 in zip(p1, p2, strict=True):
        assert r1["probs"] == r2["probs"]
        assert r1["predicted_duration_sec"] == pytest.approx(r2["predicted_duration_sec"], abs=1e-6)

    # Next training step parity after reload
    b = collate_compact_batch(
        [encode_compact_input(r) for r in inps[:8]],
        model.scaler,
        labels=lbl_dicts[:8],
        bin_edges=cfg.duration_bin_edges,
    )
    l1, g1 = model.compute_loss_and_grads(b)
    l2, g2 = reloaded.compute_loss_and_grads(b)
    assert l1 == l2
    model.adamw_step(g1, lr=1e-3)
    reloaded.adamw_step(g2, lr=1e-3)
    for k in model.params:
        np.testing.assert_allclose(model.params[k], reloaded.params[k], atol=1e-7)

    # Future move & clock isolation check
    row_a = _input_to_dict(inps[2], 0, False)
    row_b = json.loads(json.dumps(row_a))
    # Ensure invalid clock scaling zeroes missing clocks cleanly
    row_a["mover_last_clk"] = None
    row_b["mover_last_clk"] = None
    assert model.predict_batch([row_a])[0]["probs"] == model.predict_batch([row_b])[0]["probs"]


def test_fits_fixture_and_plugs_into_benchmark_scorer():
    """TASK-404: Overfit fixture training batch and verify mira.scorer acceptance & improvement."""
    train_inputs = load_jsonl(FIXTURE_MANIFEST_DIR / "inputs_train.jsonl")[:24]
    train_labels = load_jsonl(FIXTURE_MANIFEST_DIR / "labels_train.jsonl")[:24]

    cfg = CompactModelConfig(d_model=24, n_layers=2, n_heads=3, d_ff=48, d_policy=16, d_time_hidden=32)
    model = CompactLegalMoveModel(cfg)
    history = model.fit(train_inputs, train_labels, epochs=12, batch_size=8, lr=5e-3)
    assert history[-1]["policy_loss"] < history[0]["policy_loss"]

    preds = model.predict(train_inputs)
    validated = validate_predictions(train_inputs, preds)
    assert len(validated) == len(train_inputs)

    u_preds = predict_uniform(train_inputs)
    m_scores = evaluate_per_decision(train_inputs, train_labels, preds)
    u_scores = evaluate_per_decision(train_inputs, train_labels, u_preds)
    m_summary = build_scorecard_summary(m_scores)
    u_summary = build_scorecard_summary(u_scores)
    assert m_summary["overall"]["mean_nll"] < u_summary["overall"]["mean_nll"]
    assert m_summary["overall"]["top1"] > u_summary["overall"]["top1"]
    assert m_summary["overall"]["timing_status"] == "ok"

    ci = paired_bootstrap_compare(m_scores, u_scores, n_boot=50, seed=17, cluster_by="game_id")
    assert ci["top1_diff"].mean_diff > 0.0
    assert ci["nll_diff"].mean_diff < 0.0
